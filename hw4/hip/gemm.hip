#include "hip/hip_runtime.h"
#include "gemm_device.hiph"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

constexpr size_t kWorkspaceBytes = 900ull << 20;
void *g_workspace = nullptr;

using ppg::swizzle_block_coords;

// Find maximum absolute value of A and B.
__global__ void find_max_abs_ab_kernel(
    pp_gemm_desc d,
    const void * __restrict__ A,
    const void * __restrict__ B,
    uint32_t * __restrict__ d_max_ab) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int is_b = blockIdx.y; // 0: A, 1: B
    const int stride_threads = gridDim.x * 256;
    const int global_tid = bid * 256 + tid;

    const void *mat = is_b ? B : A;
    const int rows = is_b ? ((d.opB == PP_OP_N) ? d.K : d.N) : ((d.opA == PP_OP_N) ? d.M : d.K);
    const int cols = is_b ? ((d.opB == PP_OP_N) ? d.N : d.K) : ((d.opA == PP_OP_N) ? d.K : d.M);
    const int ld = is_b ? d.ldb : d.lda;
    const int64_t batch_stride = is_b ? d.strideB : d.strideA;

    float local_max = 0.0f;

    if (d.typeAB == PP_FP32 && (((uintptr_t)mat & 15) == 0) && ((ld & 3) == 0) && ((cols & 3) == 0)) {
        const float *fmat = static_cast<const float *>(mat);
        const int cols4 = cols >> 2;
        const int64_t total_vec4 = (int64_t)d.batch * rows * cols4;
        for (int64_t idx = global_tid; idx < total_vec4; idx += stride_threads) {
            int c4 = (int)(idx % cols4);
            int64_t rem = idx / cols4;
            int r = (int)(rem % rows);
            int b = (int)(rem / rows);
            float4 v = *reinterpret_cast<const float4 *>(fmat + (int64_t)b * batch_stride + (int64_t)r * ld + (c4 << 2));
            local_max = fmaxf(local_max, fabsf(v.x));
            local_max = fmaxf(local_max, fabsf(v.y));
            local_max = fmaxf(local_max, fabsf(v.z));
            local_max = fmaxf(local_max, fabsf(v.w));
        }
    } else {
        const int64_t total_elems = (int64_t)d.batch * rows * cols;
        for (int64_t idx = global_tid; idx < total_elems; idx += stride_threads) {
            int c = (int)(idx % cols);
            int64_t rem = idx / cols;
            int r = (int)(rem % rows);
            int b = (int)(rem / rows);
            float v = ppg::load_as_float(mat, d.typeAB, (int64_t)b * batch_stride + (int64_t)r * ld + c);
            local_max = fmaxf(local_max, fabsf(v));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down(local_max, offset, 32));
    }

    if ((tid & 31) == 0 && local_max > 0.0f && isfinite(local_max)) {
        atomicMax(&d_max_ab[is_b], __float_as_uint(local_max));
    }
}

// ============================================================================
// Ozaki INT8 Matrix Core (Wave32 Compatible + Register Double-Buffered)
// ============================================================================
template <int S>
__global__ void ozaki_slice_rowmajor_kernel(
    const void * __restrict__ mat,
    pp_dtype_t dtype,
    int rows,
    int K,
    int K_pad,
    int ld,
    int64_t stride,
    int8_t * __restrict__ slices,
    int * __restrict__ exps) {
    const int r = blockIdx.x;
    const int b = blockIdx.y;
    if (r >= rows) return;

    const int tid = threadIdx.x;
    double local_max = 0.0;

    if (dtype == PP_FP64) {
        const double *row_ptr = static_cast<const double *>(mat) + (int64_t)b * stride + (int64_t)r * ld;
        for (int k = tid; k < K; k += 256) {
            local_max = fmax(local_max, fabs(row_ptr[k]));
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            double v = ppg::load_as_double(mat, dtype, (int64_t)b * stride + (int64_t)r * ld + k);
            local_max = fmax(local_max, fabs(v));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmax(local_max, __shfl_down(local_max, offset, 32));
    }

    __shared__ double warp_max[8];
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    if (lane_id == 0) warp_max[warp_id] = local_max;
    __syncthreads();

    __shared__ int s_exp;
    if (tid == 0) {
        double m = warp_max[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) m = fmax(m, warp_max[w]);
        int e = (m == 0.0) ? 0 : (ilogb(m) + 2);
        s_exp = e;
        exps[b * rows + r] = e;
    }
    __syncthreads();

    const int exp_val = s_exp;
    const size_t slice_stride = (size_t)rows * K_pad;
    int8_t *out_base = slices + (size_t)(b * S) * slice_stride + (size_t)r * K_pad;

    if (dtype == PP_FP64) {
        const double *row_ptr = static_cast<const double *>(mat) + (int64_t)b * stride + (int64_t)r * ld;
        for (int k = tid; k < K_pad; k += 256) {
            double v = (k < K) ? row_ptr[k] : 0.0;
            double x = scalbn(v, -exp_val);
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                double y = x * 128.0;
                long long q = llrint(y);
                x = y - (double)q;
                out_base[(size_t)s * slice_stride + k] = (int8_t)q;
            }
        }
    } else {
        for (int k = tid; k < K_pad; k += 256) {
            double v = (k < K) ? ppg::load_as_double(mat, dtype, (int64_t)b * stride + (int64_t)r * ld + k) : 0.0;
            double x = scalbn(v, -exp_val);
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                double y = x * 128.0;
                long long q = llrint(y);
                x = y - (double)q;
                out_base[(size_t)s * slice_stride + k] = (int8_t)q;
            }
        }
    }
}

__global__ void ozaki_col_max_kernel(
    const void * __restrict__ B,
    pp_dtype_t dtype,
    int K,
    int N,
    int ld,
    int64_t stride,
    int * __restrict__ e_B) {
    const int col = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    double local_max = 0.0;
    if (col < N) {
        if (dtype == PP_FP64) {
            const double *b_ptr = static_cast<const double *>(B) + (int64_t)b * stride + col;
            for (int k = ty; k < K; k += 4) {
                local_max = fmax(local_max, fabs(b_ptr[(int64_t)k * ld]));
            }
        } else {
            for (int k = ty; k < K; k += 4) {
                double v = ppg::load_as_double(B, dtype, (int64_t)b * stride + (int64_t)k * ld + col);
                local_max = fmax(local_max, fabs(v));
            }
        }
    }

    __shared__ double s_max[4][64];
    s_max[ty][tx] = local_max;
    __syncthreads();

    if (ty == 0 && col < N) {
        double m = fmax(fmax(s_max[0][tx], s_max[1][tx]), fmax(s_max[2][tx], s_max[3][tx]));
        e_B[b * N + col] = (m == 0.0) ? 0 : (ilogb(m) + 2);
    }
}

template <int S>
__global__ void ozaki_transpose_slice_B_kernel(
    const void * __restrict__ B,
    pp_dtype_t dtype,
    int K,
    int K_pad,
    int N,
    int ld,
    int64_t stride,
    const int * __restrict__ e_B,
    int8_t * __restrict__ B_slices) {
    const int n_base = blockIdx.x * 32;
    const int k_base = blockIdx.y * 32;
    const int b = blockIdx.z;

    const int tx = threadIdx.x; // 0..31
    const int ty = threadIdx.y; // 0..7

    // +1 padding 消除 8-byte double 轉置讀取的 LDS Bank Conflict
    __shared__ double tile[32][33];

    const int col_in = n_base + tx;
    if (dtype == PP_FP64) {
        const double *b_ptr = static_cast<const double *>(B) + (int64_t)b * stride;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int k_local = ty + u * 8;
            int k_global = k_base + k_local;
            tile[k_local][tx] = (k_global < K && col_in < N)
                                    ? b_ptr[(int64_t)k_global * ld + col_in]
                                    : 0.0;
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int k_local = ty + u * 8;
            int k_global = k_base + k_local;
            tile[k_local][tx] = (k_global < K && col_in < N)
                                    ? ppg::load_as_double(B, dtype, (int64_t)b * stride + (int64_t)k_global * ld + col_in)
                                    : 0.0;
        }
    }

    __syncthreads();

    const int k_out = k_base + tx;
    if (k_out >= K_pad) return;

    const size_t slice_stride = (size_t)N * K_pad;
    int8_t *out_batch = B_slices + (size_t)(b * S) * slice_stride;

    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        int n_local = ty + u * 8;
        int col_out = n_base + n_local;
        if (col_out < N) {
            int exp_b = e_B[b * N + col_out];
            double x = scalbn(tile[tx][n_local], -exp_b);
            int8_t *out_col = out_batch + (size_t)col_out * K_pad + k_out;
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                double y = x * 128.0;
                long long q = llrint(y);
                x = y - (double)q;
                out_col[(size_t)s * slice_stride] = (int8_t)q;
            }
        }
    }
}

template <bool IS_FIRST_DIAG, typename OutT>
__global__ void __launch_bounds__(256)
ozaki_int8_antidiag_kernel(
    const int8_t * __restrict__ A_slices,
    const int8_t * __restrict__ B_slices,
    const int * __restrict__ e_A,
    const int * __restrict__ e_B,
    OutT * __restrict__ C,
    int M, int N, int K_pad,
    int ldc, int64_t strideC,
    int S, int diag,
    double alpha, double beta) {
    int bx = blockIdx.x;
    int by = blockIdx.y;
    swizzle_block_coords(bx, by, gridDim.x, gridDim.y);

    const int block_row = by * 128;
    const int block_col = bx * 128;
    const int b = blockIdx.z;
    if (block_row >= M || block_col >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int warp_m = (warp_id >> 2) * 64;
    const int warp_n = (warp_id & 3) * 32;

    __shared__ alignas(128) int8_t smem_a[2][128][64];
    __shared__ alignas(128) int8_t smem_b[2][128][64];

    const size_t slice_stride_a = (size_t)M * K_pad;
    const size_t slice_stride_b = (size_t)N * K_pad;
    const int8_t *A_batch = A_slices + (size_t)(b * S) * slice_stride_a;
    const int8_t *B_batch = B_slices + (size_t)(b * S) * slice_stride_b;

    const int ld_r0 = tid >> 2;
    const int ld_r1 = ld_r0 + 64;
    const int ld_chunk = tid & 3;
    const int ld_col = ld_chunk << 4;
    const int phys_col_a0 = (ld_chunk ^ ((ld_r0 >> 1) & 3)) << 4;
    const int phys_col_a1 = (ld_chunk ^ ((ld_r1 >> 1) & 3)) << 4;
    const int phys_col_b0 = (ld_chunk ^ (ld_r0 & 3)) << 4;
    const int phys_col_b1 = (ld_chunk ^ (ld_r1 & 3)) << 4;

    const int gr_a0 = block_row + ld_r0;
    const int gr_a1 = block_row + ld_r1;
    const int gr_b0 = block_col + ld_r0;
    const int gr_b1 = block_col + ld_r1;

    const bool va0_ok = (gr_a0 < M);
    const bool va1_ok = (gr_a1 < M);
    const bool vb0_ok = (gr_b0 < N);
    const bool vb1_ok = (gr_b1 < N);

    const int safe_ra0 = min(gr_a0, M - 1);
    const int safe_ra1 = min(gr_a1, M - 1);
    const int safe_rb0 = min(gr_b0, N - 1);
    const int safe_rb1 = min(gr_b1, N - 1);

    const int base_exp = -14 - 7 * diag;
    const int *eA_batch = e_A + b * M;
    const int *eB_batch = e_B + b * N;
    OutT *C_batch = C + (int64_t)b * strideC;

    auto fetch_tile_vgpr = [&](const int8_t *Ap, const int8_t *Bq, int k_off,
                               uint4 &ra0, uint4 &ra1, uint4 &rb0, uint4 &rb1) {
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        ra0 = va0_ok ? *reinterpret_cast<const uint4 *>(Ap + (size_t)safe_ra0 * K_pad + k_off + ld_col) : z;
        ra1 = va1_ok ? *reinterpret_cast<const uint4 *>(Ap + (size_t)safe_ra1 * K_pad + k_off + ld_col) : z;
        rb0 = vb0_ok ? *reinterpret_cast<const uint4 *>(Bq + (size_t)safe_rb0 * K_pad + k_off + ld_col) : z;
        rb1 = vb1_ok ? *reinterpret_cast<const uint4 *>(Bq + (size_t)safe_rb1 * K_pad + k_off + ld_col) : z;
    };

    auto commit_tile_lds = [&](int stg, uint4 ra0, uint4 ra1, uint4 rb0, uint4 rb1) {
        *reinterpret_cast<uint4 *>(&smem_a[stg][ld_r0][phys_col_a0]) = ra0;
        *reinterpret_cast<uint4 *>(&smem_a[stg][ld_r1][phys_col_a1]) = ra1;
        *reinterpret_cast<uint4 *>(&smem_b[stg][ld_r0][phys_col_b0]) = rb0;
        *reinterpret_cast<uint4 *>(&smem_b[stg][ld_r1][phys_col_b1]) = rb1;
    };

#if defined(__gfx1200__) || defined(__gfx1201__)
    using Int2 = int __attribute__((ext_vector_type(2)));
    using Int8 = int __attribute__((ext_vector_type(8)));

    Int8 acc[4][2];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc[wm][wn] = Int8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const int half_warp = lane_id >> 4;
    const int lane_16 = lane_id & 15;
    const int half_k = half_warp << 3;

    for (int p = 0; p <= diag; ++p) {
        const int q = diag - p;
        const int8_t *Ap = A_batch + (size_t)p * slice_stride_a;
        const int8_t *Bq = B_batch + (size_t)q * slice_stride_b;

        int stage = 0;
        uint4 pf_a0, pf_a1, pf_b0, pf_b1;
        fetch_tile_vgpr(Ap, Bq, 0, pf_a0, pf_a1, pf_b0, pf_b1);
        commit_tile_lds(0, pf_a0, pf_a1, pf_b0, pf_b1);
        __syncthreads();

        for (int k_base = 0; k_base < K_pad; k_base += 64) {
            int next_k = k_base + 64;
            if (next_k < K_pad) {
                // 發射非同步 VMEM 預取到 VGPR，與下方 WMMA 運算重疊
                fetch_tile_vgpr(Ap, Bq, next_k, pf_a0, pf_a1, pf_b0, pf_b1);
            }

            #pragma unroll
            for (int chunk_k = 0; chunk_k < 4; ++chunk_k) {
                Int2 a_frag[4];
                #pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    int ra = warp_m + wm * 16 + lane_16;
                    int pa = ((chunk_k ^ ((ra >> 1) & 3)) << 4) + half_k;
                    a_frag[wm] = *reinterpret_cast<const Int2 *>(&smem_a[stage][ra][pa]);
                }

                Int2 b_frag[2];
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    int rb = warp_n + wn * 16 + lane_16;
                    int pb = ((chunk_k ^ (rb & 3)) << 4) + half_k;
                    b_frag[wn] = *reinterpret_cast<const Int2 *>(&smem_b[stage][rb][pb]);
                }

                #pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    #pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        acc[wm][wn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a_frag[wm], true, b_frag[wn], acc[wm][wn], false);
                    }
                }
            }

            if (next_k < K_pad) {
                int next_stage = stage ^ 1;
                commit_tile_lds(next_stage, pf_a0, pf_a1, pf_b0, pf_b1);
                __syncthreads();
                stage = next_stage;
            }
        }
        __syncthreads();
    }

    const int row_base_in_tile = (lane_id & 16) >> 1;
    const int col_in_tile = lane_id & 15;

    #pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
        int gc = block_col + warp_n + wn * 16 + col_in_tile;
        if (gc < N) {
            int eb = eB_batch[gc];
            #pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                int gr_tile_base = block_row + warp_m + wm * 16 + row_base_in_tile;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int gr = gr_tile_base + e;
                    if (gr < M) {
                        int ea = eA_batch[gr];
                        double val = alpha * scalbn((double)acc[wm][wn][e], ea + eb + base_exp);
                        int64_t idx = (int64_t)gr * ldc + gc;
                        if constexpr (IS_FIRST_DIAG) {
                            C_batch[idx] = (OutT)((beta == 0.0) ? val : (val + beta * (double)C_batch[idx]));
                        } else {
                            C_batch[idx] = (OutT)((double)C_batch[idx] + val);
                        }
                    }
                }
            }
        }
    }

#else
    int32_t acc[4][4][4] = {};
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    for (int p = 0; p <= diag; ++p) {
        const int q = diag - p;
        const int8_t *Ap = A_batch + (size_t)p * slice_stride_a;
        const int8_t *Bq = B_batch + (size_t)q * slice_stride_b;

        int stage = 0;
        uint4 pf_a0, pf_a1, pf_b0, pf_b1;
        fetch_tile_vgpr(Ap, Bq, 0, pf_a0, pf_a1, pf_b0, pf_b1);
        commit_tile_lds(0, pf_a0, pf_a1, pf_b0, pf_b1);
        __syncthreads();

        for (int k_base = 0; k_base < K_pad; k_base += 64) {
            int next_k = k_base + 64;
            if (next_k < K_pad) {
                fetch_tile_vgpr(Ap, Bq, next_k, pf_a0, pf_a1, pf_b0, pf_b1);
            }

            for (int k = 0; k < 64; ++k) {
                int chunk_k = k >> 4;
                int sub_k = k & 15;

                int32_t av[4][2];
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int ra0 = warp_m + m * 16 + group_id;
                    int ra1 = ra0 + 8;
                    int pa0 = ((chunk_k ^ ((ra0 >> 1) & 3)) << 4) + sub_k;
                    int pa1 = ((chunk_k ^ ((ra1 >> 1) & 3)) << 4) + sub_k;
                    av[m][0] = static_cast<int32_t>(smem_a[stage][ra0][pa0]);
                    av[m][1] = static_cast<int32_t>(smem_a[stage][ra1][pa1]);
                }

                int32_t bv[4][2];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int rb0 = warp_n + n * 8 + tid_in_group * 2;
                    int rb1 = rb0 + 1;
                    int pb0 = ((chunk_k ^ (rb0 & 3)) << 4) + sub_k;
                    int pb1 = ((chunk_k ^ (rb1 & 3)) << 4) + sub_k;
                    bv[n][0] = static_cast<int32_t>(smem_b[stage][rb0][pb0]);
                    bv[n][1] = static_cast<int32_t>(smem_b[stage][rb1][pb1]);
                }

                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        acc[m][n][0] += av[m][0] * bv[n][0];
                        acc[m][n][1] += av[m][0] * bv[n][1];
                        acc[m][n][2] += av[m][1] * bv[n][0];
                        acc[m][n][3] += av[m][1] * bv[n][1];
                    }
                }
            }

            if (next_k < K_pad) {
                int next_stage = stage ^ 1;
                commit_tile_lds(next_stage, pf_a0, pf_a1, pf_b0, pf_b1);
                __syncthreads();
                stage = next_stage;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int gr0 = block_row + warp_m + m * 16 + group_id;
        int gr1 = gr0 + 8;
        int ea0 = (gr0 < M) ? eA_batch[gr0] : 0;
        int ea1 = (gr1 < M) ? eA_batch[gr1] : 0;

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int gc0 = block_col + warp_n + n * 8 + tid_in_group * 2;
            int gc1 = gc0 + 1;

            if (gc0 < N) {
                int eb0 = eB_batch[gc0];
                if (gr0 < M) {
                    double val = alpha * scalbn((double)acc[m][n][0], ea0 + eb0 + base_exp);
                    int64_t idx = (int64_t)gr0 * ldc + gc0;
                    C_batch[idx] = IS_FIRST_DIAG ? (OutT)((beta == 0.0) ? val : (val + beta * (double)C_batch[idx]))
                                                 : (OutT)((double)C_batch[idx] + val);
                }
                if (gr1 < M) {
                    double val = alpha * scalbn((double)acc[m][n][2], ea1 + eb0 + base_exp);
                    int64_t idx = (int64_t)gr1 * ldc + gc0;
                    C_batch[idx] = IS_FIRST_DIAG ? (OutT)((beta == 0.0) ? val : (val + beta * (double)C_batch[idx]))
                                                 : (OutT)((double)C_batch[idx] + val);
                }
            }
            if (gc1 < N) {
                int eb1 = eB_batch[gc1];
                if (gr0 < M) {
                    double val = alpha * scalbn((double)acc[m][n][1], ea0 + eb1 + base_exp);
                    int64_t idx = (int64_t)gr0 * ldc + gc1;
                    C_batch[idx] = IS_FIRST_DIAG ? (OutT)((beta == 0.0) ? val : (val + beta * (double)C_batch[idx]))
                                                 : (OutT)((double)C_batch[idx] + val);
                }
                if (gr1 < M) {
                    double val = alpha * scalbn((double)acc[m][n][3], ea1 + eb1 + base_exp);
                    int64_t idx = (int64_t)gr1 * ldc + gc1;
                    C_batch[idx] = IS_FIRST_DIAG ? (OutT)((beta == 0.0) ? val : (val + beta * (double)C_batch[idx]))
                                                 : (OutT)((double)C_batch[idx] + val);
                }
            }
        }
    }
#endif
}

template <int S>
bool run_ozaki_int8_gemm(
    const pp_gemm_desc &d,
    const void *A, const void *B, void *C,
    hipStream_t stream) {
    if (!g_workspace) return false;
    const int M = d.M;
    const int N = d.N;
    const int K = d.K;
    const int batch = d.batch;
    const int K_pad = (K + 63) & ~63;

    const size_t slice_a_bytes = (size_t)batch * S * M * K_pad;
    const size_t slice_b_bytes = (size_t)batch * S * N * K_pad;
    const size_t exp_a_bytes = (((size_t)batch * M + 15) & ~15ull) * sizeof(int);
    const size_t exp_b_bytes = (((size_t)batch * N + 15) & ~15ull) * sizeof(int);
    const size_t total_ws = slice_a_bytes + slice_b_bytes + exp_a_bytes + exp_b_bytes;

    if (total_ws > kWorkspaceBytes) return false;

    int8_t *A_slices = static_cast<int8_t *>(g_workspace);
    int8_t *B_slices = A_slices + slice_a_bytes;
    int *e_A = reinterpret_cast<int *>(B_slices + slice_b_bytes);
    int *e_B = reinterpret_cast<int *>(reinterpret_cast<char *>(e_A) + exp_a_bytes);

    if (d.opA == PP_OP_N) {
        dim3 grid_a(M, batch);
        ozaki_slice_rowmajor_kernel<S><<<grid_a, 256, 0, stream>>>(
            A, d.typeAB, M, K, K_pad, d.lda, d.strideA, A_slices, e_A);
    } else {
        dim3 grid_max((M + 63) / 64, batch);
        dim3 block_max(64, 4);
        ozaki_col_max_kernel<<<grid_max, block_max, 0, stream>>>(
            A, d.typeAB, K, M, d.lda, d.strideA, e_A);

        dim3 grid_tr((M + 31) / 32, (K_pad + 31) / 32, batch);
        dim3 block_tr(32, 8);
        ozaki_transpose_slice_B_kernel<S><<<grid_tr, block_tr, 0, stream>>>(
            A, d.typeAB, K, K_pad, M, d.lda, d.strideA, e_A, A_slices);
    }

    if (d.opB == PP_OP_T) {
        dim3 grid_b(N, batch);
        ozaki_slice_rowmajor_kernel<S><<<grid_b, 256, 0, stream>>>(
            B, d.typeAB, N, K, K_pad, d.ldb, d.strideB, B_slices, e_B);
    } else {
        dim3 grid_max((N + 63) / 64, batch);
        dim3 block_max(64, 4);
        ozaki_col_max_kernel<<<grid_max, block_max, 0, stream>>>(
            B, d.typeAB, K, N, d.ldb, d.strideB, e_B);

        dim3 grid_tr((N + 31) / 32, (K_pad + 31) / 32, batch);
        dim3 block_tr(32, 8);
        ozaki_transpose_slice_B_kernel<S><<<grid_tr, block_tr, 0, stream>>>(
            B, d.typeAB, K, K_pad, N, d.ldb, d.strideB, e_B, B_slices);
    }

    if (d.typeC != PP_FP64 && d.typeC != PP_FP32) return false;

    dim3 grid_gemm((N + 127) / 128, (M + 127) / 128, batch);

    if (d.typeC == PP_FP64) {
        double *C_fp64 = static_cast<double *>(C);
        for (int diag = S - 1; diag >= 0; --diag) {
            if (diag == S - 1) {
                ozaki_int8_antidiag_kernel<true, double><<<grid_gemm, 256, 0, stream>>>(
                    A_slices, B_slices, e_A, e_B, C_fp64,
                    M, N, K_pad, d.ldc, d.strideC, S, diag, d.alpha, d.beta);
            } else {
                ozaki_int8_antidiag_kernel<false, double><<<grid_gemm, 256, 0, stream>>>(
                    A_slices, B_slices, e_A, e_B, C_fp64,
                    M, N, K_pad, d.ldc, d.strideC, S, diag, d.alpha, d.beta);
            }
        }
    } else {
        float *C_fp32 = static_cast<float *>(C);
        for (int diag = S - 1; diag >= 0; --diag) {
            if (diag == S - 1) {
                ozaki_int8_antidiag_kernel<true, float><<<grid_gemm, 256, 0, stream>>>(
                    A_slices, B_slices, e_A, e_B, C_fp32,
                    M, N, K_pad, d.ldc, d.strideC, S, diag, d.alpha, d.beta);
            } else {
                ozaki_int8_antidiag_kernel<false, float><<<grid_gemm, 256, 0, stream>>>(
                    A_slices, B_slices, e_A, e_B, C_fp32,
                    M, N, K_pad, d.ldc, d.strideC, S, diag, d.alpha, d.beta);
            }
        }
    }

    return true;
}

// ============================================================================
// Dual-FP16 WMMA Kernel (Wave32 Matrix Core + Transposed smem_b for 128-bit LDS)
// ============================================================================
__global__ void __launch_bounds__(256)
ptx_mma_fp32_dual_fp16_128x128_kernel(
    pp_gemm_desc d,
    const void * __restrict__ A,
    const void * __restrict__ B,
    void * __restrict__ C,
    const uint32_t * __restrict__ d_max_ab) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int LD_SMEM = BK + 8; // 40 halfs = 80 bytes (16B aligned, bank-conflict-free)

    // smem_b_hi / lo 採 [BN][LD_SMEM] 轉置佈局，WMMA 讀取 B 時可直接使用 128-bit uint4
    __shared__ alignas(128) __half smem_a_hi[BM][LD_SMEM];
    __shared__ alignas(128) __half smem_a_lo[BM][LD_SMEM];
    __shared__ alignas(128) __half smem_b_hi[BN][LD_SMEM];
    __shared__ alignas(128) __half smem_b_lo[BN][LD_SMEM];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    swizzle_block_coords(bx, by, gridDim.x, gridDim.y);
    int batch_id = blockIdx.z;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    int warp_m = (warp_id >> 2) * 64;
    int warp_n = (warp_id & 3) * 32;

    int block_row = by * BM;
    int block_col = bx * BN;
    if (block_row >= d.M || block_col >= d.N) return;

    float max_a = __uint_as_float(d_max_ab[0]);
    float max_b = __uint_as_float(d_max_ab[1]);
    int exp_a = (max_a > 0.0f && isfinite(max_a)) ? max(-115, min(115, ilogbf(max_a) - 10)) : 0;
    int exp_b = (max_b > 0.0f && isfinite(max_b)) ? max(-115, min(115, ilogbf(max_b) - 10)) : 0;
    float inv_scale_a = scalbnf(1.0f, -exp_a);
    float inv_scale_b = scalbnf(1.0f, -exp_b);

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    bool fast_a_f32 = (d.typeAB == PP_FP32 && d.opA == PP_OP_N && (((uintptr_t)A_batch & 15) == 0) && ((d.lda & 3) == 0));
    bool fast_b_f32 = (d.typeAB == PP_FP32 && d.opB == PP_OP_N && (((uintptr_t)B_batch & 15) == 0) && ((d.ldb & 3) == 0));
    bool is_full_mn = (block_row + BM <= d.M) && (block_col + BN <= d.N);

    int r128_0 = tid >> 2;
    int r128_1 = r128_0 + 64;
    int c32_col = (tid & 3) << 3;

    int r32_0 = tid >> 4;
    int r32_1 = r32_0 + 16;
    int c128_col = (tid & 15) << 3;

    auto split_f32x8_to_hi_lo = [](float4 lo, float4 hi, float inv_s, uint4 &out_hi, uint4 &out_lo) {
        auto split2 = [&](float x, float y, uint32_t &h_pack, uint32_t &l_pack) {
            float sx = x * inv_s;
            float sy = y * inv_s;
            __half hx = __float2half_rn(sx);
            __half hy = __float2half_rn(sy);
            __half lx = __float2half_rn(sx - __half2float(hx));
            __half ly = __float2half_rn(sy - __half2float(hy));
            __half2 h2 = __halves2half2(hx, hy);
            __half2 l2 = __halves2half2(lx, ly);
            h_pack = *reinterpret_cast<uint32_t *>(&h2);
            l_pack = *reinterpret_cast<uint32_t *>(&l2);
        };
        split2(lo.x, lo.y, out_hi.x, out_lo.x);
        split2(lo.z, lo.w, out_hi.y, out_lo.y);
        split2(hi.x, hi.y, out_hi.z, out_lo.z);
        split2(hi.z, hi.w, out_hi.w, out_lo.w);
    };

    float4 va0_lo, va0_hi, va1_lo, va1_hi;
    float4 vb0_lo, vb0_hi, vb1_lo, vb1_hi;

    auto prefetch_gmem = [&](int k_base) {
        bool full_k = (k_base + BK <= d.K);
        if (is_full_mn && full_k && fast_a_f32) {
            const float *Af = reinterpret_cast<const float *>(A_batch);
            const float *pa0 = Af + (int64_t)(block_row + r128_0) * d.lda + (k_base + c32_col);
            const float *pa1 = Af + (int64_t)(block_row + r128_1) * d.lda + (k_base + c32_col);
            va0_lo = *reinterpret_cast<const float4 *>(pa0 + 0);
            va0_hi = *reinterpret_cast<const float4 *>(pa0 + 4);
            va1_lo = *reinterpret_cast<const float4 *>(pa1 + 0);
            va1_hi = *reinterpret_cast<const float4 *>(pa1 + 4);
        } else {
            float tmp0[8], tmp1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gr0 = block_row + r128_0;
                int gr1 = block_row + r128_1;
                int gk = k_base + c32_col + i;
                tmp0[i] = (gr0 < d.M && gk < d.K)
                              ? ppg::load_as_float(A_batch, d.typeAB, (d.opA == PP_OP_N) ? ((int64_t)gr0 * d.lda + gk) : ((int64_t)gk * d.lda + gr0))
                              : 0.0f;
                tmp1[i] = (gr1 < d.M && gk < d.K)
                              ? ppg::load_as_float(A_batch, d.typeAB, (d.opA == PP_OP_N) ? ((int64_t)gr1 * d.lda + gk) : ((int64_t)gk * d.lda + gr1))
                              : 0.0f;
            }
            va0_lo = make_float4(tmp0[0], tmp0[1], tmp0[2], tmp0[3]);
            va0_hi = make_float4(tmp0[4], tmp0[5], tmp0[6], tmp0[7]);
            va1_lo = make_float4(tmp1[0], tmp1[1], tmp1[2], tmp1[3]);
            va1_hi = make_float4(tmp1[4], tmp1[5], tmp1[6], tmp1[7]);
        }

        if (is_full_mn && full_k && fast_b_f32) {
            const float *Bf = reinterpret_cast<const float *>(B_batch);
            const float *pb0 = Bf + (int64_t)(k_base + r32_0) * d.ldb + (block_col + c128_col);
            const float *pb1 = Bf + (int64_t)(k_base + r32_1) * d.ldb + (block_col + c128_col);
            vb0_lo = *reinterpret_cast<const float4 *>(pb0 + 0);
            vb0_hi = *reinterpret_cast<const float4 *>(pb0 + 4);
            vb1_lo = *reinterpret_cast<const float4 *>(pb1 + 0);
            vb1_hi = *reinterpret_cast<const float4 *>(pb1 + 4);
        } else {
            float tmp0[8], tmp1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int gk0 = k_base + r32_0;
                int gk1 = k_base + r32_1;
                int gc = block_col + c128_col + i;
                tmp0[i] = (gk0 < d.K && gc < d.N)
                              ? ppg::load_as_float(B_batch, d.typeAB, (d.opB == PP_OP_N) ? ((int64_t)gk0 * d.ldb + gc) : ((int64_t)gc * d.ldb + gk0))
                              : 0.0f;
                tmp1[i] = (gk1 < d.K && gc < d.N)
                              ? ppg::load_as_float(B_batch, d.typeAB, (d.opB == PP_OP_N) ? ((int64_t)gk1 * d.ldb + gc) : ((int64_t)gc * d.ldb + gk1))
                              : 0.0f;
            }
            vb0_lo = make_float4(tmp0[0], tmp0[1], tmp0[2], tmp0[3]);
            vb0_hi = make_float4(tmp0[4], tmp0[5], tmp0[6], tmp0[7]);
            vb1_lo = make_float4(tmp1[0], tmp1[1], tmp1[2], tmp1[3]);
            vb1_hi = make_float4(tmp1[4], tmp1[5], tmp1[6], tmp1[7]);
        }
    };

    auto commit_prefetched_to_smem = [&]() {
        uint4 ua0_h, ua0_l, ua1_h, ua1_l;
        uint4 ub0_h, ub0_l, ub1_h, ub1_l;
        split_f32x8_to_hi_lo(va0_lo, va0_hi, inv_scale_a, ua0_h, ua0_l);
        split_f32x8_to_hi_lo(va1_lo, va1_hi, inv_scale_a, ua1_h, ua1_l);
        split_f32x8_to_hi_lo(vb0_lo, vb0_hi, inv_scale_b, ub0_h, ub0_l);
        split_f32x8_to_hi_lo(vb1_lo, vb1_hi, inv_scale_b, ub1_h, ub1_l);

        *reinterpret_cast<uint4 *>(&smem_a_hi[r128_0][c32_col]) = ua0_h;
        *reinterpret_cast<uint4 *>(&smem_a_lo[r128_0][c32_col]) = ua0_l;
        *reinterpret_cast<uint4 *>(&smem_a_hi[r128_1][c32_col]) = ua1_h;
        *reinterpret_cast<uint4 *>(&smem_a_lo[r128_1][c32_col]) = ua1_l;

        // 轉置寫入 smem_b_hi / lo[n][k]
        const __half *bh0 = reinterpret_cast<const __half *>(&ub0_h);
        const __half *bl0 = reinterpret_cast<const __half *>(&ub0_l);
        const __half *bh1 = reinterpret_cast<const __half *>(&ub1_h);
        const __half *bl1 = reinterpret_cast<const __half *>(&ub1_l);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem_b_hi[c128_col + i][r32_0] = bh0[i];
            smem_b_lo[c128_col + i][r32_0] = bl0[i];
            smem_b_hi[c128_col + i][r32_1] = bh1[i];
            smem_b_lo[c128_col + i][r32_1] = bl1[i];
        }
    };

    prefetch_gmem(0);
    commit_prefetched_to_smem();
    __syncthreads();

    double alpha_scaled_d = scalbn(d.alpha, exp_a + exp_b);
    int64_t c_batch_off = (int64_t)batch_id * d.strideC;

#if defined(__gfx1200__) || defined(__gfx1201__)
    using Half8  = _Float16 __attribute__((ext_vector_type(8)));
    using Float8 = float    __attribute__((ext_vector_type(8)));

    Float8 acc[4][2];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            acc[wm][wn] = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int half_warp = lane_id >> 4;
    const int lane_16 = lane_id & 15;

    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        if (next_k < d.K) {
            prefetch_gmem(next_k);
        }

        #pragma unroll
        for (int k_step = 0; k_step < 2; ++k_step) {
            const int k_sub = k_step * 16 + half_warp * 8;

            Half8 a_hi[4], a_lo[4];
            #pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                int ra = warp_m + wm * 16 + lane_16;
                uint4 vh = *reinterpret_cast<const uint4 *>(&smem_a_hi[ra][k_sub]);
                uint4 vl = *reinterpret_cast<const uint4 *>(&smem_a_lo[ra][k_sub]);
                a_hi[wm] = *reinterpret_cast<const Half8 *>(&vh);
                a_lo[wm] = *reinterpret_cast<const Half8 *>(&vl);
            }

            // 單條 128-bit uint4 載入轉置後的 B 矩陣
            Half8 b_hi[2], b_lo[2];
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                int cb = warp_n + wn * 16 + lane_16;
                uint4 vh = *reinterpret_cast<const uint4 *>(&smem_b_hi[cb][k_sub]);
                uint4 vl = *reinterpret_cast<const uint4 *>(&smem_b_lo[cb][k_sub]);
                b_hi[wn] = *reinterpret_cast<const Half8 *>(&vh);
                b_lo[wn] = *reinterpret_cast<const Half8 *>(&vl);
            }

            #pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_hi[wm], b_hi[wn], acc[wm][wn]);
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_hi[wm], b_lo[wn], acc[wm][wn]);
                    acc[wm][wn] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_lo[wm], b_hi[wn], acc[wm][wn]);
                }
            }
        }

        if (next_k < d.K) {
            __syncthreads();
            commit_prefetched_to_smem();
            __syncthreads();
        }
    }

    const int row_base_in_tile = (lane_id & 16) >> 1;
    const int col_in_tile = lane_id & 15;

    float alpha = (float)alpha_scaled_d;
    float beta = (float)d.beta;
    bool safe_f32_alpha = (abs(exp_a + exp_b) <= 64);
    float *C_f32 = (float *)C + c_batch_off;

    if (d.typeC == PP_FP32 && beta == 0.0f && safe_f32_alpha && is_full_mn) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            int gc = block_col + warp_n + wn * 16 + col_in_tile;
            #pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                int gr_base = block_row + warp_m + wm * 16 + row_base_in_tile;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    C_f32[(int64_t)(gr_base + e) * d.ldc + gc] = alpha * acc[wm][wn][e];
                }
            }
        }
    } else {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            int gc = block_col + warp_n + wn * 16 + col_in_tile;
            if (gc < d.N) {
                #pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    int gr_base = block_row + warp_m + wm * 16 + row_base_in_tile;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int gr = gr_base + e;
                        if (gr < d.M) {
                            double v = alpha_scaled_d * (double)acc[wm][wn][e];
                            ppg::epilogue_write_f64(C, d.typeC, c_batch_off + (int64_t)gr * d.ldc + gc, v, 1.0, d.beta);
                        }
                    }
                }
            }
        }
    }

#else
    float acc[4][4][4] = {};
    const int group_id = lane_id >> 2;
    const int thread_in_group = lane_id & 3;

    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        if (next_k < d.K) {
            prefetch_gmem(next_k);
        }

        for (int k = 0; k < BK; ++k) {
            float ah[4][2], al[4][2];
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                int ra0 = warp_m + m * 16 + group_id;
                int ra1 = ra0 + 8;
                ah[m][0] = __half2float(smem_a_hi[ra0][k]);
                ah[m][1] = __half2float(smem_a_hi[ra1][k]);
                al[m][0] = __half2float(smem_a_lo[ra0][k]);
                al[m][1] = __half2float(smem_a_lo[ra1][k]);
            }

            float bh[4][2], bl[4][2];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                int cb0 = warp_n + n * 8 + thread_in_group * 2;
                int cb1 = cb0 + 1;
                bh[n][0] = __half2float(smem_b_hi[cb0][k]);
                bh[n][1] = __half2float(smem_b_hi[cb1][k]);
                bl[n][0] = __half2float(smem_b_lo[cb0][k]);
                bl[n][1] = __half2float(smem_b_lo[cb1][k]);
            }

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    acc[m][n][0] = fmaf(ah[m][0], bh[n][0], fmaf(ah[m][0], bl[n][0], fmaf(al[m][0], bh[n][0], acc[m][n][0])));
                    acc[m][n][1] = fmaf(ah[m][0], bh[n][1], fmaf(ah[m][0], bl[n][1], fmaf(al[m][0], bh[n][1], acc[m][n][1])));
                    acc[m][n][2] = fmaf(ah[m][1], bh[n][0], fmaf(ah[m][1], bl[n][0], fmaf(al[m][1], bh[n][0], acc[m][n][2])));
                    acc[m][n][3] = fmaf(ah[m][1], bh[n][1], fmaf(ah[m][1], bl[n][1], fmaf(al[m][1], bh[n][1], acc[m][n][3])));
                }
            }
        }

        if (next_k < d.K) {
            __syncthreads();
            commit_prefetched_to_smem();
            __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int gr0 = block_row + warp_m + m * 16 + group_id;
        int gr1 = gr0 + 8;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int gc0 = block_col + warp_n + n * 8 + thread_in_group * 2;
            int gc1 = gc0 + 1;
            if (gr0 < d.M) {
                if (gc0 < d.N) ppg::epilogue_write_f64(C, d.typeC, c_batch_off + (int64_t)gr0 * d.ldc + gc0, alpha_scaled_d * (double)acc[m][n][0], 1.0, d.beta);
                if (gc1 < d.N) ppg::epilogue_write_f64(C, d.typeC, c_batch_off + (int64_t)gr0 * d.ldc + gc1, alpha_scaled_d * (double)acc[m][n][1], 1.0, d.beta);
            }
            if (gr1 < d.M) {
                if (gc0 < d.N) ppg::epilogue_write_f64(C, d.typeC, c_batch_off + (int64_t)gr1 * d.ldc + gc0, alpha_scaled_d * (double)acc[m][n][2], 1.0, d.beta);
                if (gc1 < d.N) ppg::epilogue_write_f64(C, d.typeC, c_batch_off + (int64_t)gr1 * d.ldc + gc1, alpha_scaled_d * (double)acc[m][n][3], 1.0, d.beta);
            }
        }
    }
#endif
}

// ============================================================================
// N/M == 1 GEMV Kernels (with 128-bit Vectorized Fast Path)
// ============================================================================
template <typename ComputeT>
__global__ void __launch_bounds__(256)
gemv_n1_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int TILE_K = 1024;
    __shared__ ComputeT smem_b[TILE_K];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row = blockIdx.x * 8 + warp_id;
    int batch_id = blockIdx.y;
    if (batch_id >= d.batch) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    const bool fast_f32_vec4 = std::is_same_v<ComputeT, float> && (d.typeAB == PP_FP32) &&
                               (d.opA == PP_OP_N) && (((uintptr_t)A_batch & 15) == 0) && ((d.lda & 3) == 0);

    ComputeT acc = (ComputeT)0;

    for (int k0 = 0; k0 < d.K; k0 += TILE_K) {
        int k_len = min(TILE_K, d.K - k0);
        for (int idx = tid; idx < k_len; idx += 256) {
            int gk = k0 + idx;
            int64_t b_idx = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb) : (int64_t)gk;
            if constexpr (std::is_same_v<ComputeT, double>) {
                smem_b[idx] = ppg::load_as_double(B_batch, d.typeAB, b_idx);
            } else {
                smem_b[idx] = ppg::load_as_float(B_batch, d.typeAB, b_idx);
            }
        }
        __syncthreads();

        if (row < d.M) {
            if constexpr (std::is_same_v<ComputeT, float>) {
                if (fast_f32_vec4 && ((k0 & 3) == 0)) {
                    const float *a_row = reinterpret_cast<const float *>(A_batch) + (int64_t)row * d.lda + k0;
                    int k_vec = k_len >> 2;
                    for (int v = lane_id; v < k_vec; v += 32) {
                        int idx = v << 2;
                        float4 va = *reinterpret_cast<const float4 *>(a_row + idx);
                        float4 vb = *reinterpret_cast<const float4 *>(&smem_b[idx]);
                        acc = fmaf(va.x, vb.x, acc);
                        acc = fmaf(va.y, vb.y, acc);
                        acc = fmaf(va.z, vb.z, acc);
                        acc = fmaf(va.w, vb.w, acc);
                    }
                    for (int idx = (k_vec << 2) + lane_id; idx < k_len; idx += 32) {
                        acc = fmaf(a_row[idx], smem_b[idx], acc);
                    }
                } else if (d.opA == PP_OP_N) {
                    int64_t row_off = (int64_t)row * d.lda + k0;
                    for (int idx = lane_id; idx < k_len; idx += 32) {
                        acc = fmaf(ppg::load_as_float(A_batch, d.typeAB, row_off + idx), smem_b[idx], acc);
                    }
                } else {
                    for (int idx = lane_id; idx < k_len; idx += 32) {
                        int64_t a_idx = (int64_t)(k0 + idx) * d.lda + row;
                        acc = fmaf(ppg::load_as_float(A_batch, d.typeAB, a_idx), smem_b[idx], acc);
                    }
                }
            } else {
                if (d.opA == PP_OP_N) {
                    int64_t row_off = (int64_t)row * d.lda + k0;
                    for (int idx = lane_id; idx < k_len; idx += 32) {
                        acc += ppg::load_as_double(A_batch, d.typeAB, row_off + idx) * smem_b[idx];
                    }
                } else {
                    for (int idx = lane_id; idx < k_len; idx += 32) {
                        int64_t a_idx = (int64_t)(k0 + idx) * d.lda + row;
                        acc += ppg::load_as_double(A_batch, d.typeAB, a_idx) * smem_b[idx];
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down(acc, offset, 32);
    }

    if (row < d.M && lane_id == 0) {
        int64_t c_idx = (int64_t)batch_id * d.strideC + (int64_t)row * d.ldc;
        if constexpr (std::is_same_v<ComputeT, double>) {
            ppg::epilogue_write_f64(C, d.typeC, c_idx, acc, d.alpha, d.beta);
        } else {
            ppg::epilogue_write_f32(C, d.typeC, c_idx, acc, (float)d.alpha, (float)d.beta);
        }
    }
}

template <typename ComputeT>
__global__ void __launch_bounds__(256)
gemv_m1_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int TILE_K = 512;
    __shared__ ComputeT smem_a[TILE_K];

    int tid = threadIdx.x;
    int col = blockIdx.x * 256 + tid;
    int batch_id = blockIdx.y;
    if (batch_id >= d.batch) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    ComputeT acc = (ComputeT)0;

    for (int k0 = 0; k0 < d.K; k0 += TILE_K) {
        int k_len = min(TILE_K, d.K - k0);
        for (int idx = tid; idx < k_len; idx += 256) {
            int gk = k0 + idx;
            int64_t a_idx = (d.opA == PP_OP_N) ? (int64_t)gk : ((int64_t)gk * d.lda);
            if constexpr (std::is_same_v<ComputeT, double>) {
                smem_a[idx] = ppg::load_as_double(A_batch, d.typeAB, a_idx);
            } else {
                smem_a[idx] = ppg::load_as_float(A_batch, d.typeAB, a_idx);
            }
        }
        __syncthreads();

        if (col < d.N) {
            if (d.opB == PP_OP_N) {
                int64_t b_base = (int64_t)k0 * d.ldb + col;
                for (int idx = 0; idx < k_len; ++idx) {
                    if constexpr (std::is_same_v<ComputeT, double>) {
                        acc += smem_a[idx] * ppg::load_as_double(B_batch, d.typeAB, b_base + (int64_t)idx * d.ldb);
                    } else {
                        acc += smem_a[idx] * ppg::load_as_float(B_batch, d.typeAB, b_base + (int64_t)idx * d.ldb);
                    }
                }
            } else {
                int64_t b_base = (int64_t)col * d.ldb + k0;
                for (int idx = 0; idx < k_len; ++idx) {
                    if constexpr (std::is_same_v<ComputeT, double>) {
                        acc += smem_a[idx] * ppg::load_as_double(B_batch, d.typeAB, b_base + idx);
                    } else {
                        acc += smem_a[idx] * ppg::load_as_float(B_batch, d.typeAB, b_base + idx);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (col < d.N) {
        int64_t c_idx = (int64_t)batch_id * d.strideC + col;
        if constexpr (std::is_same_v<ComputeT, double>) {
            ppg::epilogue_write_f64(C, d.typeC, c_idx, acc, d.alpha, d.beta);
        } else {
            ppg::epilogue_write_f32(C, d.typeC, c_idx, acc, (float)d.alpha, (float)d.beta);
        }
    }
}

// ============================================================================
// WMMA Flat Matrix Core Kernel (uses transposed smem_b[BN][BK + PAD])
// ============================================================================
template <typename WmmaT, int BM, int BN, int WMMA_K = 16, typename AccT = float>
__global__ void __launch_bounds__(256)
wmma_gemm_flat_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    using Ops = ppg::WmmaTileOps<WmmaT, WMMA_K, AccT>;
    using SmemT = typename Ops::SmemT;

    constexpr int BK = (sizeof(SmemT) == 2) ? 32 : 16;
    constexpr int PAD_AB = (sizeof(SmemT) == 2) ? 8 : 16;
    constexpr int PAD_C = 4;

    constexpr int WM_TILES = (BM == 32) ? 1 : 2;
    constexpr int WN_TILES = (BN == 32) ? 1 : 2;

    __shared__ alignas(16) union {
        struct {
            SmemT a[2][BM][BK + PAD_AB];
            SmemT b_t[2][BN][BK + PAD_AB];
        } ab;
        AccT c[BM][BN + PAD_C];
    } smem;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int batch_id = blockIdx.z;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int warp_row = (BM == 32) ? ((warp_id >> 2) * 16) : ((warp_id >> 1) * 32);
    int warp_col = (BM == 32) ? ((warp_id & 3) * 32)  : ((warp_id & 1) * 16);

    int block_row = by * BM;
    int block_col = bx * BN;
    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    typename Ops::FragAcc acc[WM_TILES][WN_TILES];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn)
            Ops::zero_acc(acc[wm][wn]);

    ppg::load_tile_A_to_smem<SmemT, BM, BK, BK + PAD_AB>(
        A_batch, d.typeAB, d.opA, d.M, d.K, d.lda, block_row, 0, smem.ab.a[0], tid, 256);
    ppg::load_tile_B_transposed_to_smem<SmemT, BK, BN, BK + PAD_AB>(
        B_batch, d.typeAB, d.opB, d.K, d.N, d.ldb, 0, block_col, smem.ab.b_t[0], tid, 256);
    __syncthreads();

    int stage = 0;
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;

        if (next_k < d.K) {
            ppg::load_tile_A_to_smem<SmemT, BM, BK, BK + PAD_AB>(
                A_batch, d.typeAB, d.opA, d.M, d.K, d.lda, block_row, next_k, smem.ab.a[next_stage], tid, 256);
            ppg::load_tile_B_transposed_to_smem<SmemT, BK, BN, BK + PAD_AB>(
                B_batch, d.typeAB, d.opB, d.K, d.N, d.ldb, next_k, block_col, smem.ab.b_t[next_stage], tid, 256);
        }

        #pragma unroll
        for (int ks = 0; ks < BK; ks += WMMA_K) {
            Ops::template mma_warp_tile_k_step<WM_TILES, WN_TILES, BK + PAD_AB, BK + PAD_AB>(
                acc, &smem.ab.a[stage][warp_row][0], &smem.ab.b_t[stage][warp_col][0], ks);
        }

        if (next_k < d.K) {
            __syncthreads();
            stage = next_stage;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
            Ops::store_acc_to_smem(
                &smem.c[warp_row + wm * 16][warp_col + wn * 16],
                BN + PAD_C,
                acc[wm][wn]);
        }
    }
    __syncthreads();

    float alpha = (float)d.alpha;
    float beta = (float)d.beta;
    int64_t c_batch_off = (int64_t)batch_id * d.strideC;

    for (int idx = tid; idx < BM * BN; idx += 256) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = block_row + r;
        int gc = block_col + c;
        if (gr < d.M && gc < d.N) {
            int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
            if constexpr (std::is_same_v<AccT, float>) {
                ppg::epilogue_write_f32(C, d.typeC, c_idx, smem.c[r][c], alpha, beta);
            } else {
                ppg::epilogue_write_f32(C, d.typeC, c_idx, __half2float(smem.c[r][c]), alpha, beta);
            }
        }
    }
}

// ============================================================================
// Standard 128x64 WMMA Matrix Core Kernel (uses transposed smem_b[BN][BK + PAD])
// ============================================================================
template <typename WmmaT, int WMMA_K = 16, typename AccT = float>
__global__ void __launch_bounds__(256)
wmma_gemm_128x128_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    using Ops = ppg::WmmaTileOps<WmmaT, WMMA_K, AccT>;
    using SmemT = typename Ops::SmemT;

    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = (sizeof(SmemT) == 2) ? 32 : 16;
    constexpr int PAD_AB = (sizeof(SmemT) == 2) ? 8 : 16;
    constexpr int PAD_C = 4;

    __shared__ alignas(16) union {
        struct {
            SmemT a[2][BM][BK + PAD_AB];
            SmemT b_t[2][BN][BK + PAD_AB];
        } ab;
        AccT c[BM][BN + PAD_C];
    } smem;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    swizzle_block_coords(bx, by, gridDim.x, gridDim.y);
    int batch_id = blockIdx.z;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int warp_row = (warp_id >> 1) * 32;
    int warp_col = (warp_id & 1) * 32;

    int block_row = by * BM;
    int block_col = bx * BN;
    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    typename Ops::FragAcc acc[2][2];
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn)
            Ops::zero_acc(acc[wm][wn]);

    ppg::load_tile_A_to_smem<SmemT, BM, BK, BK + PAD_AB>(
        A_batch, d.typeAB, d.opA, d.M, d.K, d.lda, block_row, 0, smem.ab.a[0], tid, 256);
    ppg::load_tile_B_transposed_to_smem<SmemT, BK, BN, BK + PAD_AB>(
        B_batch, d.typeAB, d.opB, d.K, d.N, d.ldb, 0, block_col, smem.ab.b_t[0], tid, 256);
    __syncthreads();

    int stage = 0;
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;

        if (next_k < d.K) {
            ppg::load_tile_A_to_smem<SmemT, BM, BK, BK + PAD_AB>(
                A_batch, d.typeAB, d.opA, d.M, d.K, d.lda, block_row, next_k, smem.ab.a[next_stage], tid, 256);
            ppg::load_tile_B_transposed_to_smem<SmemT, BK, BN, BK + PAD_AB>(
                B_batch, d.typeAB, d.opB, d.K, d.N, d.ldb, next_k, block_col, smem.ab.b_t[next_stage], tid, 256);
        }

        #pragma unroll
        for (int ks = 0; ks < BK; ks += WMMA_K) {
            Ops::template mma_warp_tile_k_step<2, 2, BK + PAD_AB, BK + PAD_AB>(
                acc, &smem.ab.a[stage][warp_row][0], &smem.ab.b_t[stage][warp_col][0], ks);
        }

        if (next_k < d.K) {
            __syncthreads();
            stage = next_stage;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        #pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
            Ops::store_acc_to_smem(
                &smem.c[warp_row + wm * 16][warp_col + wn * 16],
                BN + PAD_C,
                acc[wm][wn]);
        }
    }
    __syncthreads();

    float alpha = (float)d.alpha;
    float beta = (float)d.beta;
    int64_t c_batch_off = (int64_t)batch_id * d.strideC;

    for (int idx = tid; idx < BM * BN; idx += 256) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = block_row + r;
        int gc = block_col + c;
        if (gr < d.M && gc < d.N) {
            int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
            if constexpr (std::is_same_v<AccT, float>) {
                ppg::epilogue_write_f32(C, d.typeC, c_idx, smem.c[r][c], alpha, beta);
            } else {
                ppg::epilogue_write_f32(C, d.typeC, c_idx, __half2float(smem.c[r][c]), alpha, beta);
            }
        }
    }
}

// ============================================================================
// Flat Register-Tiled FP32 Kernel
// ============================================================================
template <int BM, int BN>
__global__ void __launch_bounds__(256)
reg_tiled_f32_flat_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int BK = 16;
    constexpr int TM = (BM == 16) ? 1 : 4;
    constexpr int TN = (BN == 16) ? 1 : 4;
    constexpr int PAD = 4;

    __shared__ alignas(16) float smem_a[2][BK][BM + PAD];
    __shared__ alignas(16) float smem_b[2][BK][BN + PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;
    int batch_id = blockIdx.z;
    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    auto load_ab = [&](int stage, int k_base) {
        for (int idx = tid; idx < BM * BK; idx += 256) {
            int r = idx / BK;
            int c = idx % BK;
            int gr = block_row + r;
            int gk = k_base + c;
            float val = 0.0f;
            if (gr < d.M && gk < d.K) {
                int64_t g_idx = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + gk) : ((int64_t)gk * d.lda + gr);
                val = ppg::load_as_float(A_batch, d.typeAB, g_idx);
            }
            smem_a[stage][c][r] = val;
        }
        for (int idx = tid; idx < BK * BN; idx += 256) {
            int r = idx / BN;
            int c = idx % BN;
            int gk = k_base + r;
            int gc = block_col + c;
            float val = 0.0f;
            if (gk < d.K && gc < d.N) {
                int64_t g_idx = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + gc) : ((int64_t)gc * d.ldb + gk);
                val = ppg::load_as_float(B_batch, d.typeAB, g_idx);
            }
            smem_b[stage][r][c] = val;
        }
    };

    load_ab(0, 0);
    __syncthreads();

    float reg_c[TM][TN] = {};

    int stage = 0;
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;
        if (next_k < d.K) load_ab(next_stage, next_k);

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                float a_val = smem_a[stage][k][ty * TM + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    reg_c[i][j] = fmaf(a_val, smem_b[stage][k][tx * TN + j], reg_c[i][j]);
                }
            }
        }

        if (next_k < d.K) {
            __syncthreads();
            stage = next_stage;
        }
    }

    float alpha = (float)d.alpha;
    float beta = (float)d.beta;
    int64_t c_batch_off = (int64_t)batch_id * d.strideC;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gr = block_row + ty * TM + i;
        if (gr >= d.M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = block_col + tx * TN + j;
            if (gc < d.N) {
                int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
                ppg::epilogue_write_f32(C, d.typeC, c_idx, reg_c[i][j], alpha, beta);
            }
        }
    }
}

// ============================================================================
// Split-K Kernel (for large K)
// ============================================================================
template <typename ComputeT>
__global__ void __launch_bounds__(256)
splitk_tiled64_partial_kernel(
    pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B,
    ComputeT * __restrict__ partial_buf, int split_k) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int TM = 4;
    constexpr int TN = 4;
    constexpr int PAD = 4;

    __shared__ alignas(16) ComputeT smem_a[2][BK][BM + PAD];
    __shared__ alignas(16) ComputeT smem_b[2][BK][BN + PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int block_col = blockIdx.x * BN;
    int block_row = blockIdx.y * BM;
    int z = blockIdx.z;
    int s = z % split_k;
    int b = z / split_k;

    if (block_row >= d.M || block_col >= d.N || b >= d.batch) return;

    int k_chunk = ((d.K + split_k - 1) / split_k + 15) & ~15;
    int k_start = s * k_chunk;
    int k_end = min(d.K, k_start + k_chunk);
    if (k_start >= k_end) {
        int64_t slice_base = ((int64_t)s * d.batch + b) * ((int64_t)d.M * d.N);
        for (int i = 0; i < TM; ++i) {
            int gr = block_row + ty * TM + i;
            if (gr >= d.M) continue;
            for (int j = 0; j < TN; ++j) {
                int gc = block_col + tx * TN + j;
                if (gc < d.N) partial_buf[slice_base + (int64_t)gr * d.N + gc] = (ComputeT)0;
            }
        }
        return;
    }

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)b * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)b * d.strideB * elem_bytes;

    bool a_vec4 = std::is_same_v<ComputeT, float> && (d.typeAB == PP_FP32 && d.opA == PP_OP_N && (((uintptr_t)A_batch & 15) == 0) && ((d.lda & 3) == 0));
    bool b_vec4 = std::is_same_v<ComputeT, float> && (d.typeAB == PP_FP32 && d.opB == PP_OP_N && (((uintptr_t)B_batch & 15) == 0) && ((d.ldb & 3) == 0));

    int a_r = tid >> 2;
    int a_c = (tid & 3) << 2;
    int b_r = tid >> 4;
    int b_c = (tid & 15) << 2;

    auto load_tile = [&](int stage, int k_base) {
        if constexpr (std::is_same_v<ComputeT, float>) {
            if (a_vec4 && (block_row + a_r < d.M) && (k_base + a_c + 4 <= k_end)) {
                float4 va = *reinterpret_cast<const float4 *>((const float *)A_batch + (int64_t)(block_row + a_r) * d.lda + (k_base + a_c));
                smem_a[stage][a_c + 0][a_r] = va.x;
                smem_a[stage][a_c + 1][a_r] = va.y;
                smem_a[stage][a_c + 2][a_r] = va.z;
                smem_a[stage][a_c + 3][a_r] = va.w;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int gr = block_row + a_r;
                    int gk = k_base + a_c + i;
                    float val = 0.0f;
                    if (gr < d.M && gk < k_end) {
                        int64_t g_idx = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + gk) : ((int64_t)gk * d.lda + gr);
                        val = ppg::load_as_float(A_batch, d.typeAB, g_idx);
                    }
                    smem_a[stage][a_c + i][a_r] = val;
                }
            }

            if (b_vec4 && (k_base + b_r < k_end) && (block_col + b_c + 4 <= d.N)) {
                *reinterpret_cast<float4 *>(&smem_b[stage][b_r][b_c]) =
                    *reinterpret_cast<const float4 *>((const float *)B_batch + (int64_t)(k_base + b_r) * d.ldb + (block_col + b_c));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int gk = k_base + b_r;
                    int gc = block_col + b_c + i;
                    float val = 0.0f;
                    if (gk < k_end && gc < d.N) {
                        int64_t g_idx = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + gc) : ((int64_t)gc * d.ldb + gk);
                        val = ppg::load_as_float(B_batch, d.typeAB, g_idx);
                    }
                    smem_b[stage][b_r][b_c + i] = val;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gr = block_row + a_r;
                int gk = k_base + a_c + i;
                double val = 0.0;
                if (gr < d.M && gk < k_end) {
                    int64_t g_idx = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + gk) : ((int64_t)gk * d.lda + gr);
                    val = ppg::load_as_double(A_batch, d.typeAB, g_idx);
                }
                smem_a[stage][a_c + i][a_r] = val;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gk = k_base + b_r;
                int gc = block_col + b_c + i;
                double val = 0.0;
                if (gk < k_end && gc < d.N) {
                    int64_t g_idx = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + gc) : ((int64_t)gc * d.ldb + gk);
                    val = ppg::load_as_double(B_batch, d.typeAB, g_idx);
                }
                smem_b[stage][b_r][b_c + i] = val;
            }
        }
    };

    load_tile(0, k_start);
    __syncthreads();

    ComputeT reg_c[TM][TN] = {};

    int stage = 0;
    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;
        if (next_k < k_end) load_tile(next_stage, next_k);

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                ComputeT a_v = smem_a[stage][k][ty * TM + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    reg_c[i][j] += a_v * smem_b[stage][k][tx * TN + j];
                }
            }
        }

        if (next_k < k_end) {
            __syncthreads();
            stage = next_stage;
        }
    }

    int64_t slice_base = ((int64_t)s * d.batch + b) * ((int64_t)d.M * d.N);
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gr = block_row + ty * TM + i;
        if (gr >= d.M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = block_col + tx * TN + j;
            if (gc < d.N) {
                partial_buf[slice_base + (int64_t)gr * d.N + gc] = reg_c[i][j];
            }
        }
    }
}

template <typename ComputeT>
__global__ void splitk_reduce_kernel(
    pp_gemm_desc d, const ComputeT * __restrict__ partial_buf, void * __restrict__ C, int split_k) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (i >= d.M || j >= d.N || b >= d.batch) return;

    ComputeT sum = (ComputeT)0;
    int64_t stride_s = (int64_t)d.batch * d.M * d.N;
    int64_t base = (int64_t)b * d.M * d.N + (int64_t)i * d.N + j;

    for (int s = 0; s < split_k; ++s) {
        sum += partial_buf[s * stride_s + base];
    }

    int64_t c_idx = (int64_t)b * d.strideC + (int64_t)i * d.ldc + j;
    if constexpr (std::is_same_v<ComputeT, double>) {
        ppg::epilogue_write_f64(C, d.typeC, c_idx, sum, d.alpha, d.beta);
    } else {
        ppg::epilogue_write_f32(C, d.typeC, c_idx, sum, (float)d.alpha, (float)d.beta);
    }
}

// ============================================================================
// Standard Register-Tiled FP32 GEMM Kernel
// ============================================================================
__global__ void __launch_bounds__(256)
reg_tiled_f32_128x128_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 16;
    constexpr int TM = 8;
    constexpr int TN = 8;
    constexpr int PAD = 4;

    __shared__ alignas(16) float smem_a[2][BK][BM + PAD];
    __shared__ alignas(16) float smem_b[2][BK][BN + PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    swizzle_block_coords(bx, by, gridDim.x, gridDim.y);

    int block_row = by * BM;
    int block_col = bx * BN;
    int batch_id = blockIdx.z;

    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    bool a_vec4 = (d.typeAB == PP_FP32 && d.opA == PP_OP_N && (((uintptr_t)A_batch & 15) == 0) && ((d.lda & 3) == 0));
    bool b_vec4 = (d.typeAB == PP_FP32 && d.opB == PP_OP_N && (((uintptr_t)B_batch & 15) == 0) && ((d.ldb & 3) == 0));

    int a_r0 = tid % 128;
    int a_c0 = (tid / 128) * 4;
    int a_r1 = (tid + 256) % 128;
    int a_c1 = ((tid + 256) / 128) * 4;

    int b_r0 = tid / 32;
    int b_c0 = (tid % 32) * 4;
    int b_r1 = (tid + 256) / 32;
    int b_c1 = ((tid + 256) % 32) * 4;

    auto fetch_a_vec = [&](int k_base, int r, int c) -> float4 {
        if (a_vec4 && (block_row + r < d.M) && (k_base + c + 4 <= d.K)) {
            return *reinterpret_cast<const float4 *>((const float *)A_batch + (int64_t)(block_row + r) * d.lda + (k_base + c));
        }
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int gr = block_row + r;
        if (gr < d.M) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gk = k_base + c + i;
                if (gk < d.K) {
                    int64_t g_idx = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + gk) : ((int64_t)gk * d.lda + gr);
                    tmp[i] = ppg::load_as_float(A_batch, d.typeAB, g_idx);
                }
            }
        }
        return make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
    };

    auto fetch_b_vec = [&](int k_base, int r, int c) -> float4 {
        if (b_vec4 && (k_base + r < d.K) && (block_col + c + 4 <= d.N)) {
            return *reinterpret_cast<const float4 *>((const float *)B_batch + (int64_t)(k_base + r) * d.ldb + (block_col + c));
        }
        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int gk = k_base + r;
        if (gk < d.K) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int gc = block_col + c + i;
                if (gc < d.N) {
                    int64_t g_idx = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + gc) : ((int64_t)gc * d.ldb + gk);
                    tmp[i] = ppg::load_as_float(B_batch, d.typeAB, g_idx);
                }
            }
        }
        return make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
    };

    float4 va0 = fetch_a_vec(0, a_r0, a_c0);
    float4 va1 = fetch_a_vec(0, a_r1, a_c1);
    float4 vb0 = fetch_b_vec(0, b_r0, b_c0);
    float4 vb1 = fetch_b_vec(0, b_r1, b_c1);

    smem_a[0][a_c0 + 0][a_r0] = va0.x; smem_a[0][a_c0 + 1][a_r0] = va0.y;
    smem_a[0][a_c0 + 2][a_r0] = va0.z; smem_a[0][a_c0 + 3][a_r0] = va0.w;
    smem_a[0][a_c1 + 0][a_r1] = va1.x; smem_a[0][a_c1 + 1][a_r1] = va1.y;
    smem_a[0][a_c1 + 2][a_r1] = va1.z; smem_a[0][a_c1 + 3][a_r1] = va1.w;

    *reinterpret_cast<float4 *>(&smem_b[0][b_r0][b_c0]) = vb0;
    *reinterpret_cast<float4 *>(&smem_b[0][b_r1][b_c1]) = vb1;
    __syncthreads();

    float reg_c[TM][TN] = {};

    int stage = 0;
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;

        if (next_k < d.K) {
            va0 = fetch_a_vec(next_k, a_r0, a_c0);
            va1 = fetch_a_vec(next_k, a_r1, a_c1);
            vb0 = fetch_b_vec(next_k, b_r0, b_c0);
            vb1 = fetch_b_vec(next_k, b_r1, b_c1);
        }

        ppg::mma_reg_tile_f32_vec4<BK, TM, TN, BM + PAD, BN + PAD>(
            reg_c, smem_a[stage], smem_b[stage], ty * TM, tx * TN);

        if (next_k < d.K) {
            smem_a[next_stage][a_c0 + 0][a_r0] = va0.x; smem_a[next_stage][a_c0 + 1][a_r0] = va0.y;
            smem_a[next_stage][a_c0 + 2][a_r0] = va0.z; smem_a[next_stage][a_c0 + 3][a_r0] = va0.w;
            smem_a[next_stage][a_c1 + 0][a_r1] = va1.x; smem_a[next_stage][a_c1 + 1][a_r1] = va1.y;
            smem_a[next_stage][a_c1 + 2][a_r1] = va1.z; smem_a[next_stage][a_c1 + 3][a_r1] = va1.w;

            *reinterpret_cast<float4 *>(&smem_b[next_stage][b_r0][b_c0]) = vb0;
            *reinterpret_cast<float4 *>(&smem_b[next_stage][b_r1][b_c1]) = vb1;
            __syncthreads();
            stage = next_stage;
        }
    }

    float alpha = (float)d.alpha;
    float beta = (float)d.beta;
    int64_t c_batch_off = (int64_t)batch_id * d.strideC;
    float *C_f32 = (float *)C + c_batch_off;

    int row_base = block_row + ty * TM;
    int col_base = block_col + tx * TN;
    bool fast_vec4_c = (d.typeC == PP_FP32 && beta == 0.0f &&
                        (((uintptr_t)C_f32 & 15) == 0) && ((d.ldc & 3) == 0) && ((col_base & 3) == 0) &&
                        (row_base + TM <= d.M) && (col_base + TN <= d.N));

    if (fast_vec4_c) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            float4 out0 = make_float4(alpha * reg_c[i][0], alpha * reg_c[i][1], alpha * reg_c[i][2], alpha * reg_c[i][3]);
            float4 out1 = make_float4(alpha * reg_c[i][4], alpha * reg_c[i][5], alpha * reg_c[i][6], alpha * reg_c[i][7]);
            float *dst = &C_f32[(int64_t)(row_base + i) * d.ldc + col_base];
            *reinterpret_cast<float4 *>(dst + 0) = out0;
            *reinterpret_cast<float4 *>(dst + 4) = out1;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            int gr = row_base + i;
            if (gr >= d.M) continue;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int gc = col_base + j;
                if (gc < d.N) {
                    int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
                    ppg::epilogue_write_f32(C, d.typeC, c_idx, reg_c[i][j], alpha, beta);
                }
            }
        }
    }
}

// ============================================================================
// Double-Double FP32 / FP64 GEMM Kernels
// ============================================================================
__device__ __forceinline__ void dd_fma_asym(
    float &c_hi, float &c_lo,
    float a_hi, float a_lo,
    float b_hi, float b_lo) {
    float p   = __fmul_rn(a_hi, b_hi);
    float e   = __fmaf_rn(a_hi, b_hi, -p);
    e         = __fmaf_rn(a_hi, b_lo, e);
    e         = __fmaf_rn(a_lo, b_hi, e);

    float lo  = __fadd_rn(c_lo, e);

    float s   = __fadd_rn(c_hi, p);
    float v   = __fsub_rn(s, c_hi);
    float t1  = __fsub_rn(c_hi, __fsub_rn(s, v));
    float t2  = __fsub_rn(p, v);
    float err = __fadd_rn(t1, t2);

    c_lo      = __fadd_rn(lo, err);
    c_hi      = s;
}

__global__ void __launch_bounds__(256)
dd_f32_gemm_128x16_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int BM = 128;
    constexpr int BN = 16;
    constexpr int BK = 16;
    constexpr int TM = 8;
    constexpr int PAD = 4;

    __shared__ alignas(16) float smem_a_hi[2][BK][BM + PAD];
    __shared__ alignas(16) float smem_a_lo[2][BK][BM + PAD];
    __shared__ alignas(16) float smem_b_hi[2][BK][BN + PAD];
    __shared__ alignas(16) float smem_b_lo[2][BK][BN + PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;
    int batch_id = blockIdx.z;
    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    bool a_vec2 = (d.typeAB == PP_FP64 && d.opA == PP_OP_N && (((uintptr_t)A_batch & 15) == 0) && ((d.lda & 1) == 0));
    bool b_vec2 = (d.typeAB == PP_FP64 && d.opB == PP_OP_N && (((uintptr_t)B_batch & 15) == 0) && ((d.ldb & 1) == 0));

    int a_r_base = tid >> 3;
    int a_c = (tid & 7) << 1;
    int b_r = tid >> 3;
    int b_c = (tid & 7) << 1;

    auto fetch_a_pair = [&](int k_base, int r, int c) -> double2 {
        if (a_vec2 && (block_row + r < d.M) && (k_base + c + 2 <= d.K)) {
            return *reinterpret_cast<const double2 *>((const double *)A_batch + (int64_t)(block_row + r) * d.lda + (k_base + c));
        }
        double v0 = 0.0, v1 = 0.0;
        int gr = block_row + r;
        if (gr < d.M) {
            if (k_base + c < d.K) {
                int64_t idx0 = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + (k_base + c)) : ((int64_t)(k_base + c) * d.lda + gr);
                v0 = ppg::load_as_double(A_batch, d.typeAB, idx0);
            }
            if (k_base + c + 1 < d.K) {
                int64_t idx1 = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + (k_base + c + 1)) : ((int64_t)(k_base + c + 1) * d.lda + gr);
                v1 = ppg::load_as_double(A_batch, d.typeAB, idx1);
            }
        }
        return make_double2(v0, v1);
    };

    auto fetch_b_pair = [&](int k_base, int r, int c) -> double2 {
        if (b_vec2 && (k_base + r < d.K) && (block_col + c + 2 <= d.N)) {
            return *reinterpret_cast<const double2 *>((const double *)B_batch + (int64_t)(k_base + r) * d.ldb + (block_col + c));
        }
        double v0 = 0.0, v1 = 0.0;
        int gk = k_base + r;
        if (gk < d.K) {
            if (block_col + c < d.N) {
                int64_t idx0 = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + (block_col + c)) : ((int64_t)(block_col + c) * d.ldb + gk);
                v0 = ppg::load_as_double(B_batch, d.typeAB, idx0);
            }
            if (block_col + c + 1 < d.N) {
                int64_t idx1 = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + (block_col + c + 1)) : ((int64_t)(block_col + c + 1) * d.ldb + gk);
                v1 = ppg::load_as_double(B_batch, d.typeAB, idx1);
            }
        }
        return make_double2(v0, v1);
    };

    auto load_stage = [&](int s, int k_base) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int r = a_r_base + u * 32;
            double2 da = fetch_a_pair(k_base, r, a_c);
            float x_hi = (float)da.x; float x_lo = (float)(da.x - (double)x_hi);
            float y_hi = (float)da.y; float y_lo = (float)(da.y - (double)y_hi);
            smem_a_hi[s][a_c + 0][r] = x_hi; smem_a_lo[s][a_c + 0][r] = x_lo;
            smem_a_hi[s][a_c + 1][r] = y_hi; smem_a_lo[s][a_c + 1][r] = y_lo;
        }
        if (tid < 128) {
            double2 db = fetch_b_pair(k_base, b_r, b_c);
            float x_hi = (float)db.x; float x_lo = (float)(db.x - (double)x_hi);
            float y_hi = (float)db.y; float y_lo = (float)(db.y - (double)y_hi);
            *reinterpret_cast<float2 *>(&smem_b_hi[s][b_r][b_c]) = make_float2(x_hi, y_hi);
            *reinterpret_cast<float2 *>(&smem_b_lo[s][b_r][b_c]) = make_float2(x_lo, y_lo);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    float c_hi[TM] = {};
    float c_lo[TM] = {};

    int stage = 0;
    int r_base = ty * TM;
    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;
        if (next_k < d.K) load_stage(next_stage, next_k);

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float4 ra_hi0 = *reinterpret_cast<const float4 *>(&smem_a_hi[stage][k][r_base + 0]);
            float4 ra_hi1 = *reinterpret_cast<const float4 *>(&smem_a_hi[stage][k][r_base + 4]);
            float4 ra_lo0 = *reinterpret_cast<const float4 *>(&smem_a_lo[stage][k][r_base + 0]);
            float4 ra_lo1 = *reinterpret_cast<const float4 *>(&smem_a_lo[stage][k][r_base + 4]);
            float b_h = smem_b_hi[stage][k][tx];
            float b_l = smem_b_lo[stage][k][tx];

            dd_fma_asym(c_hi[0], c_lo[0], ra_hi0.x, ra_lo0.x, b_h, b_l);
            dd_fma_asym(c_hi[1], c_lo[1], ra_hi0.y, ra_lo0.y, b_h, b_l);
            dd_fma_asym(c_hi[2], c_lo[2], ra_hi0.z, ra_lo0.z, b_h, b_l);
            dd_fma_asym(c_hi[3], c_lo[3], ra_hi0.w, ra_lo0.w, b_h, b_l);
            dd_fma_asym(c_hi[4], c_lo[4], ra_hi1.x, ra_lo1.x, b_h, b_l);
            dd_fma_asym(c_hi[5], c_lo[5], ra_hi1.y, ra_lo1.y, b_h, b_l);
            dd_fma_asym(c_hi[6], c_lo[6], ra_hi1.z, ra_lo1.z, b_h, b_l);
            dd_fma_asym(c_hi[7], c_lo[7], ra_hi1.w, ra_lo1.w, b_h, b_l);
        }

        if (next_k < d.K) {
            __syncthreads();
            stage = next_stage;
        }
    }

    int64_t c_batch_off = (int64_t)batch_id * d.strideC;
    int gc = block_col + tx;
    if (gc < d.N) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            int gr = block_row + r_base + i;
            if (gr < d.M) {
                double acc = (double)c_hi[i] + (double)c_lo[i];
                int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
                ppg::epilogue_write_f64(C, d.typeC, c_idx, acc, d.alpha, d.beta);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
dd_f32_gemm_64x64_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 8;
    constexpr int TM = 8;
    constexpr int TN = 8;
    constexpr int PAD = 4;

    __shared__ alignas(16) float smem_a_hi[2][BK][BM + PAD];
    __shared__ alignas(16) float smem_a_lo[2][BK][BM + PAD];
    __shared__ alignas(16) float smem_b_hi[2][BK][BN + PAD];
    __shared__ alignas(16) float smem_b_lo[2][BK][BN + PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    swizzle_block_coords(bx, by, gridDim.x, gridDim.y);
    int batch_id = blockIdx.z;

    int block_row = by * BM;
    int block_col = bx * BN;
    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    bool a_vec2 = (d.typeAB == PP_FP64 && d.opA == PP_OP_N && (((uintptr_t)A_batch & 15) == 0) && ((d.lda & 1) == 0));
    bool b_vec2 = (d.typeAB == PP_FP64 && d.opB == PP_OP_N && (((uintptr_t)B_batch & 15) == 0) && ((d.ldb & 1) == 0));

    int a_r      = tid & 127;
    int a_c_base = (tid >> 7) << 1;

    int b_r_base = tid >> 6;
    int b_c      = (tid & 63) << 1;

    auto fetch_a_pair = [&](int k_base, int r, int c) -> double2 {
        if (a_vec2 && (block_row + r < d.M) && (k_base + c + 2 <= d.K)) {
            return *reinterpret_cast<const double2 *>((const double *)A_batch + (int64_t)(block_row + r) * d.lda + (k_base + c));
        }
        double v0 = 0.0, v1 = 0.0;
        int gr = block_row + r;
        if (gr < d.M) {
            if (k_base + c < d.K) {
                int64_t idx0 = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + (k_base + c)) : ((int64_t)(k_base + c) * d.lda + gr);
                v0 = ppg::load_as_double(A_batch, d.typeAB, idx0);
            }
            if (k_base + c + 1 < d.K) {
                int64_t idx1 = (d.opA == PP_OP_N) ? ((int64_t)gr * d.lda + (k_base + c + 1)) : ((int64_t)(k_base + c + 1) * d.lda + gr);
                v1 = ppg::load_as_double(A_batch, d.typeAB, idx1);
            }
        }
        return make_double2(v0, v1);
    };

    auto fetch_b_pair = [&](int k_base, int r, int c) -> double2 {
        if (b_vec2 && (k_base + r < d.K) && (block_col + c + 2 <= d.N)) {
            return *reinterpret_cast<const double2 *>((const double *)B_batch + (int64_t)(k_base + r) * d.ldb + (block_col + c));
        }
        double v0 = 0.0, v1 = 0.0;
        int gk = k_base + r;
        if (gk < d.K) {
            if (block_col + c < d.N) {
                int64_t idx0 = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + (block_col + c)) : ((int64_t)(block_col + c) * d.ldb + gk);
                v0 = ppg::load_as_double(B_batch, d.typeAB, idx0);
            }
            if (block_col + c + 1 < d.N) {
                int64_t idx1 = (d.opB == PP_OP_N) ? ((int64_t)gk * d.ldb + (block_col + c + 1)) : ((int64_t)(block_col + c + 1) * d.ldb + gk);
                v1 = ppg::load_as_double(B_batch, d.typeAB, idx1);
            }
        }
        return make_double2(v0, v1);
    };

    auto store_dd_to_smem = [&](int s, double2 da0, double2 da1, double2 db0, double2 db1) {
        float a0_x_hi = (float)da0.x; float a0_x_lo = (float)(da0.x - (double)a0_x_hi);
        float a0_y_hi = (float)da0.y; float a0_y_lo = (float)(da0.y - (double)a0_y_hi);
        smem_a_hi[s][a_c_base + 0][a_r] = a0_x_hi; smem_a_lo[s][a_c_base + 0][a_r] = a0_x_lo;
        smem_a_hi[s][a_c_base + 1][a_r] = a0_y_hi; smem_a_lo[s][a_c_base + 1][a_r] = a0_y_lo;

        float a1_x_hi = (float)da1.x; float a1_x_lo = (float)(da1.x - (double)a1_x_hi);
        float a1_y_hi = (float)da1.y; float a1_y_lo = (float)(da1.y - (double)a1_y_hi);
        smem_a_hi[s][a_c_base + 4][a_r] = a1_x_hi; smem_a_lo[s][a_c_base + 4][a_r] = a1_x_lo;
        smem_a_hi[s][a_c_base + 5][a_r] = a1_y_hi; smem_a_lo[s][a_c_base + 5][a_r] = a1_y_lo;

        float b0_x_hi = (float)db0.x; float b0_x_lo = (float)(db0.x - (double)b0_x_hi);
        float b0_y_hi = (float)db0.y; float b0_y_lo = (float)(db0.y - (double)b0_y_hi);
        *reinterpret_cast<float2 *>(&smem_b_hi[s][b_r_base][b_c]) = make_float2(b0_x_hi, b0_y_hi);
        *reinterpret_cast<float2 *>(&smem_b_lo[s][b_r_base][b_c]) = make_float2(b0_x_lo, b0_y_lo);

        float b1_x_hi = (float)db1.x; float b1_x_lo = (float)(db1.x - (double)b1_x_hi);
        float b1_y_hi = (float)db1.y; float b1_y_lo = (float)(db1.y - (double)b1_y_hi);
        *reinterpret_cast<float2 *>(&smem_b_hi[s][b_r_base + 4][b_c]) = make_float2(b1_x_hi, b1_y_hi);
        *reinterpret_cast<float2 *>(&smem_b_lo[s][b_r_base + 4][b_c]) = make_float2(b1_x_lo, b1_y_lo);
    };

    double2 da0 = fetch_a_pair(0, a_r, a_c_base);
    double2 da1 = fetch_a_pair(0, a_r, a_c_base + 4);
    double2 db0 = fetch_b_pair(0, b_r_base, b_c);
    double2 db1 = fetch_b_pair(0, b_r_base + 4, b_c);
    store_dd_to_smem(0, da0, da1, db0, db1);
    __syncthreads();

    float c_hi[TM][TN] = {};
    float c_lo[TM][TN] = {};

    int stage = 0;
    int r_base = ty * TM;
    int c_base = tx * TN;

    for (int k0 = 0; k0 < d.K; k0 += BK) {
        int next_k = k0 + BK;
        int next_stage = stage ^ 1;

        if (next_k < d.K) {
            da0 = fetch_a_pair(next_k, a_r, a_c_base);
            da1 = fetch_a_pair(next_k, a_r, a_c_base + 4);
            db0 = fetch_b_pair(next_k, b_r_base, b_c);
            db1 = fetch_b_pair(next_k, b_r_base + 4, b_c);
        }

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float4 ra_hi0 = *reinterpret_cast<const float4 *>(&smem_a_hi[stage][k][r_base + 0]);
            float4 ra_hi1 = *reinterpret_cast<const float4 *>(&smem_a_hi[stage][k][r_base + 4]);
            float4 ra_lo0 = *reinterpret_cast<const float4 *>(&smem_a_lo[stage][k][r_base + 0]);
            float4 ra_lo1 = *reinterpret_cast<const float4 *>(&smem_a_lo[stage][k][r_base + 4]);

            float4 rb_hi0 = *reinterpret_cast<const float4 *>(&smem_b_hi[stage][k][c_base + 0]);
            float4 rb_hi1 = *reinterpret_cast<const float4 *>(&smem_b_hi[stage][k][c_base + 4]);
            float4 rb_lo0 = *reinterpret_cast<const float4 *>(&smem_b_lo[stage][k][c_base + 0]);
            float4 rb_lo1 = *reinterpret_cast<const float4 *>(&smem_b_lo[stage][k][c_base + 4]);

            float ah[8] = {ra_hi0.x, ra_hi0.y, ra_hi0.z, ra_hi0.w, ra_hi1.x, ra_hi1.y, ra_hi1.z, ra_hi1.w};
            float al[8] = {ra_lo0.x, ra_lo0.y, ra_lo0.z, ra_lo0.w, ra_lo1.x, ra_lo1.y, ra_lo1.z, ra_lo1.w};

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dd_fma_asym(c_hi[i][0], c_lo[i][0], ah[i], al[i], rb_hi0.x, rb_lo0.x);
                dd_fma_asym(c_hi[i][1], c_lo[i][1], ah[i], al[i], rb_hi0.y, rb_lo0.y);
                dd_fma_asym(c_hi[i][2], c_lo[i][2], ah[i], al[i], rb_hi0.z, rb_lo0.z);
                dd_fma_asym(c_hi[i][3], c_lo[i][3], ah[i], al[i], rb_hi0.w, rb_lo0.w);
                dd_fma_asym(c_hi[i][4], c_lo[i][4], ah[i], al[i], rb_hi1.x, rb_lo1.x);
                dd_fma_asym(c_hi[i][5], c_lo[i][5], ah[i], al[i], rb_hi1.y, rb_lo1.y);
                dd_fma_asym(c_hi[i][6], c_lo[i][6], ah[i], al[i], rb_hi1.z, rb_lo1.z);
                dd_fma_asym(c_hi[i][7], c_lo[i][7], ah[i], al[i], rb_hi1.w, rb_lo1.w);
            }
        }

        if (next_k < d.K) {
            store_dd_to_smem(next_stage, da0, da1, db0, db1);
            __syncthreads();
            stage = next_stage;
        }
    }

    int64_t c_batch_off = (int64_t)batch_id * d.strideC;
    int row_base = block_row + r_base;
    int col_base = block_col + c_base;
    double *C_f64 = (double *)C + c_batch_off;

    bool fast_f64_vec2 = (d.typeC == PP_FP64 && d.beta == 0.0 &&
                          (((uintptr_t)C_f64 & 15) == 0) && ((d.ldc & 1) == 0) &&
                          (row_base + TM <= d.M) && (col_base + TN <= d.N));

    if (fast_f64_vec2) {
        double alpha = d.alpha;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            double *dst = &C_f64[(int64_t)(row_base + i) * d.ldc + col_base];
            *reinterpret_cast<double2 *>(dst + 0) = make_double2(
                alpha * ((double)c_hi[i][0] + (double)c_lo[i][0]),
                alpha * ((double)c_hi[i][1] + (double)c_lo[i][1]));
            *reinterpret_cast<double2 *>(dst + 2) = make_double2(
                alpha * ((double)c_hi[i][2] + (double)c_lo[i][2]),
                alpha * ((double)c_hi[i][3] + (double)c_lo[i][3]));
            *reinterpret_cast<double2 *>(dst + 4) = make_double2(
                alpha * ((double)c_hi[i][4] + (double)c_lo[i][4]),
                alpha * ((double)c_hi[i][5] + (double)c_lo[i][5]));
            *reinterpret_cast<double2 *>(dst + 6) = make_double2(
                alpha * ((double)c_hi[i][6] + (double)c_lo[i][6]),
                alpha * ((double)c_hi[i][7] + (double)c_lo[i][7]));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            int gr = row_base + i;
            if (gr >= d.M) continue;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int gc = col_base + j;
                if (gc < d.N) {
                    double acc = (double)c_hi[i][j] + (double)c_lo[i][j];
                    int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
                    ppg::epilogue_write_f64(C, d.typeC, c_idx, acc, d.alpha, d.beta);
                }
            }
        }
    }
}

__global__ void reg_tiled_f64_64x64_kernel(pp_gemm_desc d, const void * __restrict__ A, const void * __restrict__ B, void * __restrict__ C) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 16;
    constexpr int TM = 4;
    constexpr int TN = 4;
    constexpr int PAD = 1;

    __shared__ double smem_a[BM][BK + PAD];
    __shared__ double smem_b[BK][BN + PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;
    int batch_id = blockIdx.z;

    if (block_row >= d.M || block_col >= d.N) return;

    size_t elem_bytes = ppg::dtype_size_bytes(d.typeAB);
    const char *A_batch = (const char *)A + (int64_t)batch_id * d.strideA * elem_bytes;
    const char *B_batch = (const char *)B + (int64_t)batch_id * d.strideB * elem_bytes;

    double reg_c[TM][TN] = {};

    for (int k0 = 0; k0 < d.K; k0 += BK) {
        ppg::load_tile_A_to_smem<double, BM, BK, BK + PAD>(
            A_batch, d.typeAB, d.opA, d.M, d.K, d.lda, block_row, k0, smem_a, tid, 256);
        ppg::load_tile_B_to_smem<double, BK, BN, BN + PAD>(
            B_batch, d.typeAB, d.opB, d.K, d.N, d.ldb, k0, block_col, smem_b, tid, 256);
        __syncthreads();

        ppg::mma_reg_tile<double, BK, TM, TN, BK + PAD, BN + PAD>(
            reg_c, smem_a, smem_b, ty * TM, tx * TN);
        __syncthreads();
    }

    int64_t c_batch_off = (int64_t)batch_id * d.strideC;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gr = block_row + ty * TM + i;
        if (gr >= d.M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gc = block_col + tx * TN + j;
            if (gc < d.N) {
                int64_t c_idx = c_batch_off + (int64_t)gr * d.ldc + gc;
                ppg::epilogue_write_f64(C, d.typeC, c_idx, reg_c[i][j], d.alpha, d.beta);
            }
        }
    }
}

// ============================================================================
// Dispatch Policy (Adapted for RDNA4 gfx1201 Matrix Cores)
// ============================================================================
struct GemmDispatchPolicy {
    bool need_fp64;
    bool is_flat_m;
    bool is_flat_n;
    bool can_use_tc;
    bool use_wmma_fp16;
    bool use_wmma_bf16;
    bool try_ozaki_fp32;
    bool use_dual_fp16;
    int64_t total_macs;
    int ozaki_fp64_slices;
    bool use_dd_narrow;
    bool use_dd_general;
};

int64_t compute_total_macs(const pp_gemm_desc &d) {
    int64_t total = d.M;
    const int64_t max_value = std::numeric_limits<int64_t>::max();
    if (total > max_value / d.N) return max_value;
    total *= d.N;
    if (total > max_value / d.K) return max_value;
    return total * d.K;
}

GemmDispatchPolicy make_gemm_dispatch_policy(const pp_gemm_desc &d) {
    GemmDispatchPolicy policy{};

    policy.need_fp64 =
        (d.tol < 1e-6) ||
        (d.typeAB == PP_FP64 && d.typeC == PP_FP64 && d.tol < 5e-5 &&
         d.M >= 256 && d.N >= 256 && d.K >= 256);

    policy.is_flat_m = (d.M <= 32 && d.N >= 64);
    policy.is_flat_n = (d.N <= 32 && d.M >= 64);
    policy.can_use_tc = (d.M >= 16 && d.N >= 16 && d.K >= 32);
    policy.total_macs = compute_total_macs(d);

    if (d.typeC == PP_FP64 && d.tol >= 1e-14 &&
        d.M >= 256 && d.N >= 256 && d.K >= 256) {
        if (d.tol >= 5e-6) {
            policy.ozaki_fp64_slices = 3;
        } else if (d.tol >= 1e-6) {
            policy.ozaki_fp64_slices = 4;
        } else if (d.tol >= 5e-12 ||
                   (d.tol >= 1e-12 && policy.total_macs >= 3072LL * 3072LL * 3072LL)) {
            policy.ozaki_fp64_slices = 6;
        } else {
            policy.ozaki_fp64_slices = 7;
        }
    }

    policy.use_dd_narrow = d.tol >= 1e-14 && d.N <= 16 && d.M >= 64 && d.K >= 32;
    policy.use_dd_general = d.tol >= 1e-14 && d.M >= 32 && d.N >= 32 && d.K >= 32;

    const bool allow_f32_to_fp16 =
        (d.typeAB == PP_FP32 && d.tol >= 8e-4 && d.K <= 8192 &&
         d.M >= 256 && d.N >= 256 && g_workspace != nullptr);

    policy.use_wmma_fp16 =
        policy.can_use_tc &&
        ((d.typeAB == PP_FP16 && d.tol >= 5e-4) || allow_f32_to_fp16);
    policy.use_wmma_bf16 =
        policy.can_use_tc &&
        ((d.typeAB == PP_BF16 && d.tol >= 1e-5) ||
         (d.typeAB == PP_FP32 && d.tol >= 3e-3));

    policy.try_ozaki_fp32 =
        policy.can_use_tc && g_workspace != nullptr &&
        (d.typeAB == PP_FP32 || d.typeAB == PP_FP64) &&
        d.M >= 256 && d.N >= 256 && d.K >= 256 &&
        policy.total_macs >= 4096LL * 4096LL * 4096LL &&
        d.tol >= 5e-6 && d.tol < 8e-4;

    // RDNA4 無原生 TF32 WMMA：將原本 TF32 / 中等精度 FP32 區間統一導向 Dual-FP16 WMMA
    policy.use_dual_fp16 =
        policy.can_use_tc && g_workspace != nullptr &&
        (d.typeAB == PP_FP32 || d.typeAB == PP_FP64) &&
        d.tol >= 5e-6 && d.tol < 3e-3;

    return policy;
}

int choose_split_k(const pp_gemm_desc &d, const GemmDispatchPolicy &policy) {
    const int64_t tiles_m_128 = (d.M + 127) / 128;
    const int64_t tiles_n_128 = (d.N + 127) / 128;
    const int64_t base_blocks = tiles_m_128 * tiles_n_128 * d.batch;
    if (g_workspace == nullptr || base_blocks >= 85 || d.K < 2048) return 0;

    const size_t elem_size = policy.need_fp64 ? sizeof(double) : sizeof(float);
    const size_t single_slice_bytes = (size_t)d.batch * d.M * d.N * elem_size;
    if (single_slice_bytes == 0 || single_slice_bytes * 4 > kWorkspaceBytes) return 0;

    const int max_splits_ws = (int)(kWorkspaceBytes / single_slice_bytes);
    const int64_t tiles_64 =
        ((int64_t)(d.M + 63) / 64) * ((int64_t)(d.N + 63) / 64) * d.batch;
    return std::min({max_splits_ws,
                     (int)(1360 / std::max<int64_t>(1, tiles_64)),
                     d.K / 256,
                     256});
}

} // namespace

// ============================================================================
// Host API
// ============================================================================
extern "C" int pp_gemm_init(void) {
    if (!g_workspace) {
        if (hipMalloc(&g_workspace, kWorkspaceBytes) != hipSuccess) {
            g_workspace = nullptr;
            return 1;
        }
    }
    return 0;
}
extern "C" int pp_gemm(const pp_gemm_desc *desc, const void *A, const void *B, void *C, hipStream_t stream) {
    if (!desc || !A || !B || !C) return 1;
    pp_gemm_desc d = *desc;
    if (d.M <= 0 || d.N <= 0 || d.K <= 0 || d.batch <= 0) return 0;
    if (d.batch == 1) d.strideA = d.strideB = d.strideC = 0;

    const GemmDispatchPolicy policy = make_gemm_dispatch_policy(d);
    bool use_wmma_fp16 = policy.use_wmma_fp16;

    // ------------------------------------------------------------------------
    // Path 1: GEMV (M == 1 or N == 1)
    // ------------------------------------------------------------------------
    if (d.N == 1) {
        dim3 block(256);
        dim3 grid((d.M + 7) / 8, d.batch);
        if (policy.need_fp64) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 1: gemv_n1_kernel<double>\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            gemv_n1_kernel<double><<<grid, block, 0, stream>>>(d, A, B, C);
        } else {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 1: gemv_n1_kernel<float>\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            gemv_n1_kernel<float><<<grid, block, 0, stream>>>(d, A, B, C);
        }
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }
    if (d.M == 1) {
        dim3 block(256);
        dim3 grid((d.N + 255) / 256, d.batch);
        if (policy.need_fp64) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 1: gemv_m1_kernel<double>\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            gemv_m1_kernel<double><<<grid, block, 0, stream>>>(d, A, B, C);
        } else {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 1: gemv_m1_kernel<float>\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            gemv_m1_kernel<float><<<grid, block, 0, stream>>>(d, A, B, C);
        }
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Path 2: Split-K
    // ------------------------------------------------------------------------
    const int split_k = choose_split_k(d, policy);
    if (split_k >= 2) {
        dim3 block_part(16, 16);
        dim3 grid_part((d.N + 63) / 64, (d.M + 63) / 64, d.batch * split_k);
        dim3 block_red(16, 16);
        dim3 grid_red((d.N + 15) / 16, (d.M + 15) / 16, d.batch);
        if (policy.need_fp64) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 2: splitk_tiled64<double> (splits=%d)\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol, split_k);
            splitk_tiled64_partial_kernel<double><<<grid_part, block_part, 0, stream>>>(d, A, B, (double *)g_workspace, split_k);
            splitk_reduce_kernel<double><<<grid_red, block_red, 0, stream>>>(d, (const double *)g_workspace, C, split_k);
        } else {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 2: splitk_tiled64<float> (splits=%d)\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol, split_k);
            splitk_tiled64_partial_kernel<float><<<grid_part, block_part, 0, stream>>>(d, A, B, (float *)g_workspace, split_k);
            splitk_reduce_kernel<float><<<grid_red, block_red, 0, stream>>>(d, (const float *)g_workspace, C, split_k);
        }
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Path 3: High Precision / FP64 (Ozaki INT8 / Double-Double / Native FP64)
    // ------------------------------------------------------------------------
    if (policy.need_fp64) {
        if (policy.ozaki_fp64_slices != 0) {
            bool ok = false;
            switch (policy.ozaki_fp64_slices) {
                case 3: ok = run_ozaki_int8_gemm<3>(d, A, B, C, stream); break;
                case 4: ok = run_ozaki_int8_gemm<4>(d, A, B, C, stream); break;
                case 6: ok = run_ozaki_int8_gemm<6>(d, A, B, C, stream); break;
                case 7: ok = run_ozaki_int8_gemm<7>(d, A, B, C, stream); break;
            }
            if (ok) {
                fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 3: run_ozaki_int8_gemm<%d> (FP64)\n",
                        d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol, policy.ozaki_fp64_slices);
                return hipGetLastError() == hipSuccess ? 0 : 1;
            }
        }
        if (policy.use_dd_narrow) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 3: dd_f32_gemm_128x16_kernel\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            dim3 block(16, 16);
            dim3 grid((d.N + 15) / 16, (d.M + 127) / 128, d.batch);
            dd_f32_gemm_128x16_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
            return hipGetLastError() == hipSuccess ? 0 : 1;
        }
        if (policy.use_dd_general) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 3: dd_f32_gemm_64x64_kernel\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            dim3 block(16, 16);
            dim3 grid((d.N + 127) / 128, (d.M + 127) / 128, d.batch);
            dd_f32_gemm_64x64_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
            return hipGetLastError() == hipSuccess ? 0 : 1;
        }
        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 3: reg_tiled_f64_64x64_kernel\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
        dim3 block(16, 16);
        dim3 grid((d.N + 63) / 64, (d.M + 63) / 64, d.batch);
        reg_tiled_f64_64x64_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Path 4: Ozaki FP32 & Flat Shapes (M <= 32 or N <= 32)
    // ------------------------------------------------------------------------
    if (policy.try_ozaki_fp32) {
        if (run_ozaki_int8_gemm<3>(d, A, B, C, stream)) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 4: run_ozaki_int8_gemm<3> (FP32)\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
            return hipGetLastError() == hipSuccess ? 0 : 1;
        }
    }
    if (policy.is_flat_m || policy.is_flat_n) {
        const char *flat_dir = policy.is_flat_m ? "flat_m(32x128)" : "flat_n(128x32)";
        if (use_wmma_fp16) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 4: wmma_gemm_flat_kernel<__half> [%s]\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol, flat_dir);
            dim3 block(256);
            if (policy.is_flat_m) {
                dim3 grid((d.N + 127) / 128, (d.M + 31) / 32, d.batch);
                wmma_gemm_flat_kernel<__half, 32, 128, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
            } else {
                dim3 grid((d.N + 31) / 32, (d.M + 127) / 128, d.batch);
                wmma_gemm_flat_kernel<__half, 128, 32, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
            }
            return hipGetLastError() == hipSuccess ? 0 : 1;
        }
        if (policy.use_wmma_bf16) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 4: wmma_gemm_flat_kernel<hip_bfloat16> [%s]\n",
                    d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol, flat_dir);
            dim3 block(256);
            if (policy.is_flat_m) {
                dim3 grid((d.N + 127) / 128, (d.M + 31) / 32, d.batch);
                wmma_gemm_flat_kernel<hip_bfloat16, 32, 128, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
            } else {
                dim3 grid((d.N + 31) / 32, (d.M + 127) / 128, d.batch);
                wmma_gemm_flat_kernel<hip_bfloat16, 128, 32, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
            }
            return hipGetLastError() == hipSuccess ? 0 : 1;
        }

        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 4: reg_tiled_f32_flat_kernel [%s]\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol, policy.is_flat_m ? "16x64" : "64x16");
        dim3 block(16, 16);
        if (policy.is_flat_m) {
            dim3 grid((d.N + 63) / 64, (d.M + 15) / 16, d.batch);
            reg_tiled_f32_flat_kernel<16, 64><<<grid, block, 0, stream>>>(d, A, B, C);
        } else {
            dim3 grid((d.N + 15) / 16, (d.M + 63) / 64, d.batch);
            reg_tiled_f32_flat_kernel<64, 16><<<grid, block, 0, stream>>>(d, A, B, C);
        }
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }

    // ------------------------------------------------------------------------
    // Path 5: Standard 2D/Batched GEMM (Routed to gfx1201 Hardware WMMA)
    // ------------------------------------------------------------------------
    if (policy.can_use_tc && (d.typeAB == PP_FP32 || d.typeAB == PP_FP64) && d.tol >= 8e-3) {
        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 5 Fast-BF16: wmma_gemm_128x128_kernel<hip_bfloat16, acc=float>\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
        dim3 block(256);
        dim3 grid((d.N + 63) / 64, (d.M + 127) / 128, d.batch);
        wmma_gemm_128x128_kernel<hip_bfloat16, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }
    if (policy.can_use_tc && d.typeAB == PP_FP16 && d.typeC == PP_FP16 && d.tol >= 1.5e-2 && d.K <= 4096) {
        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 5: wmma_gemm_128x128_kernel<__half, acc=__half>\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
        dim3 block(256);
        dim3 grid((d.N + 63) / 64, (d.M + 127) / 128, d.batch);
        wmma_gemm_128x128_kernel<__half, 16, __half><<<grid, block, 0, stream>>>(d, A, B, C);
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }
    if (use_wmma_fp16 && d.typeAB == PP_FP32) {
        uint32_t *d_max_ab = reinterpret_cast<uint32_t *>(g_workspace);
        hipMemsetAsync(d_max_ab, 0, 2 * sizeof(uint32_t), stream);
        int64_t total_a = (int64_t)d.batch * d.M * d.K;
        int64_t total_b = (int64_t)d.batch * d.K * d.N;
        int64_t max_elems = std::max(total_a, total_b);
        int scan_blocks = (int)std::min<int64_t>(1024, (max_elems + 255) / 256);
        if (scan_blocks > 0) {
            dim3 grid_scan(scan_blocks, 2);
            find_max_abs_ab_kernel<<<grid_scan, 256, 0, stream>>>(d, A, B, d_max_ab);
        }
        uint32_t h_max_ab[2] = {0, 0};
        hipMemcpyAsync(h_max_ab, d_max_ab, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost, stream);
        hipStreamSynchronize(stream);

        union { uint32_t u; float f; } ua{h_max_ab[0]}, ub{h_max_ab[1]};
        float fp16_max_a = ua.f, fp16_max_b = ub.f;
        bool safe_fp16_range = std::isfinite(fp16_max_a) && std::isfinite(fp16_max_b) &&
                               (fp16_max_a <= 32768.0f) && (fp16_max_b <= 32768.0f) &&
                               (fp16_max_a == 0.0f || fp16_max_a >= 1e-2f) &&
                               (fp16_max_b == 0.0f || fp16_max_b >= 1e-2f);
        if (!safe_fp16_range) {
            fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d) FP32->FP16 range check failed (maxA=%.3e, maxB=%.3e), fallback from FP16 WMMA\n",
                    d.M, d.N, d.K, fp16_max_a, fp16_max_b);
            use_wmma_fp16 = false;
        }
    }
    if (use_wmma_fp16) {
        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 5: wmma_gemm_128x128_kernel<__half, acc=float>\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
        dim3 block(256);
        dim3 grid((d.N + 63) / 64, (d.M + 127) / 128, d.batch);
        wmma_gemm_128x128_kernel<__half, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }
    if (policy.use_wmma_bf16) {
        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 5: wmma_gemm_128x128_kernel<hip_bfloat16, acc=float>\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
        dim3 block(256);
        dim3 grid((d.N + 63) / 64, (d.M + 127) / 128, d.batch);
        wmma_gemm_128x128_kernel<hip_bfloat16, 16, float><<<grid, block, 0, stream>>>(d, A, B, C);
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }
    if (policy.use_dual_fp16) {
        fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 5: ptx_mma_fp32_dual_fp16_128x128_kernel\n",
                d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
        uint32_t *d_max_ab = reinterpret_cast<uint32_t *>(g_workspace);
        hipMemsetAsync(d_max_ab, 0, 2 * sizeof(uint32_t), stream);
        int64_t total_a = (int64_t)d.batch * d.M * d.K;
        int64_t total_b = (int64_t)d.batch * d.K * d.N;
        int64_t max_elems = std::max(total_a, total_b);
        int scan_blocks = (int)std::min<int64_t>(1024, (max_elems + 255) / 256);
        if (scan_blocks > 0) {
            dim3 grid_scan(scan_blocks, 2);
            find_max_abs_ab_kernel<<<grid_scan, 256, 0, stream>>>(d, A, B, d_max_ab);
        }
        dim3 block(256);
        dim3 grid((d.N + 127) / 128, (d.M + 127) / 128, d.batch);
        ptx_mma_fp32_dual_fp16_128x128_kernel<<<grid, block, 0, stream>>>(d, A, B, C, d_max_ab);
        return hipGetLastError() == hipSuccess ? 0 : 1;
    }

    // Fallback: Register-Tiled FP32 SIMT
    fprintf(stderr, "[pp_gemm] (M=%d, N=%d, K=%d, B=%d, in=%d, out=%d, tol=%.1e) -> Path 5 Fallback: reg_tiled_f32_128x128_kernel\n",
            d.M, d.N, d.K, d.batch, (int)d.typeAB, (int)d.typeC, d.tol);
    dim3 block(16, 16);
    dim3 grid((d.N + 127) / 128, (d.M + 127) / 128, d.batch);
    reg_tiled_f32_128x128_kernel<<<grid, block, 0, stream>>>(d, A, B, C);
    return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" void pp_gemm_finalize(void) {
    if (g_workspace) {
        hipFree(g_workspace);
        g_workspace = nullptr;
    }
}