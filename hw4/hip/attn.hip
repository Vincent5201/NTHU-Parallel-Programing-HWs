#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if __has_include("pp_attn.h")
#include "pp_attn.h"
#elif __has_include("pp.h")
#include "pp.h"
#endif

#include "gemm_device.hiph"

namespace {

// 16-bit Tensor Core: BR=128, BC=64 (8 Warps = 256 Threads)
constexpr int BR_TC = 128;
constexpr int BC_TC = 64;
constexpr int THREADS_TC = 256;

// TF32 Tensor Core: BR=64, BC=64 (4 Warps = 128 Threads)
constexpr int BR_TF32 = 64;
constexpr int BC_TF32 = 64;
constexpr int THREADS_TF32 = 128;

// FP32: BR=64, BC=64 (8 Warps = 256 Threads)
constexpr int BR_F32 = 64;
constexpr int BC_F32 = 64;
constexpr int THREADS_F32 = 256;

constexpr float kLog2e = 1.44269504088896340736f;

constexpr size_t kAttnWorkspaceBytes = 128ull * 1024ull * 1024ull;
float *g_attn_workspace = nullptr;

float *get_attn_workspace() {
    if (g_attn_workspace == nullptr) {
        if (hipMalloc(&g_attn_workspace, kAttnWorkspaceBytes) != hipSuccess) {
            g_attn_workspace = nullptr;
        }
    }
    return g_attn_workspace;
}

template <typename KernelFunc, typename... Args>
inline void launch_with_dynamic_smem(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    hipStream_t stream,
    Args... args) {
    if (smem_bytes > 48 * 1024) {
        hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
            hipFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
    }
    kernel<<<grid, block, smem_bytes, stream>>>(args...);
}

template <typename T>
__device__ __forceinline__ uint32_t pack_f32x2_to_16b(float a, float b) {
    T pair[2];
    if constexpr (std::is_same_v<T, __half>) {
        pair[0] = __float2half_rn(a);
        pair[1] = __float2half_rn(b);
    } else {
        pair[0] = hip_bfloat16(a);
        pair[1] = hip_bfloat16(b);
    }
    return *reinterpret_cast<const uint32_t *>(pair);
}

template <typename T>
__device__ __forceinline__ float load_elem_as_f32(const void *ptr, pp_dtype_t dtype, int64_t idx) {
    if (dtype == PP_FP32) {
        return static_cast<const float *>(ptr)[idx];
    } else if (dtype == PP_FP16) {
        return __half2float(static_cast<const __half *>(ptr)[idx]);
    } else {
        return static_cast<float>(static_cast<const hip_bfloat16 *>(ptr)[idx]);
    }
}

__device__ __forceinline__ void store_f32_as_elem(void *ptr, pp_dtype_t dtype, int64_t idx, float val) {
    if (dtype == PP_FP32) {
        static_cast<float *>(ptr)[idx] = val;
    } else if (dtype == PP_FP16) {
        static_cast<__half *>(ptr)[idx] = __float2half_rn(val);
    } else {
        static_cast<hip_bfloat16 *>(ptr)[idx] = hip_bfloat16(val);
    }
}

// ============================================================================
// 1. 16-bit Tensor Core FlashAttention Kernel (RDNA4 gfx1201 WMMA + exp2f)
// ============================================================================
template <typename T, int D_PAD, bool SPLIT_K>
__global__ void __launch_bounds__(THREADS_TC)
flash_attn_ptx_16bit_kernel(
    pp_attn_desc desc,
    const void * __restrict__ Q_ptr,
    const void * __restrict__ K_ptr,
    const void * __restrict__ V_ptr,
    void * __restrict__ O_ptr,
    float * __restrict__ partial_o,
    float * __restrict__ partial_m,
    float * __restrict__ partial_l,
    int num_splits) {

    using Ops = ppg::PtxFusedAttnOps<T, D_PAD>;
    constexpr int D_TILES = D_PAD / 8;

    const int q_block_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;
    const int split_idx = SPLIT_K ? blockIdx.z : 0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    const int q_start = q_block_idx * BR_TC;
    if (q_start >= desc.Nq) return;

    const int D = desc.D;
    const float scale = desc.scale;
    const float scale_log2 = scale * kLog2e;
    const int causal_offset = desc.Nkv - desc.Nq;

    int kv_total_end = desc.Nkv;
    if (desc.causal) {
        int max_q_in_block = min(desc.Nq - 1, q_start + BR_TC - 1);
        int max_valid_key = max_q_in_block + causal_offset;
        kv_total_end = (max_valid_key < 0) ? 0 : min(desc.Nkv, max_valid_key + 1);
    }

    int kv_start = 0;
    int kv_end = kv_total_end;
    if constexpr (SPLIT_K) {
        int total_tiles = (kv_total_end + BC_TC - 1) / BC_TC;
        int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        kv_start = split_idx * tiles_per_split * BC_TC;
        kv_end = min(kv_total_end, (split_idx + 1) * tiles_per_split * BC_TC);
    }

    __shared__ alignas(128) T smem_q[BR_TC][D_PAD];
    __shared__ alignas(128) union {
        T k[BC_TC][D_PAD];
        T vt[D_PAD][Ops::LD_VT];
    } smem_kv;

    const T *Q_b = static_cast<const T *>(Q_ptr) + (int64_t)batch_idx * desc.Nq * D;
    const T *K_b = static_cast<const T *>(K_ptr) + (int64_t)batch_idx * desc.Nkv * D;
    const T *V_b = static_cast<const T *>(V_ptr) + (int64_t)batch_idx * desc.Nkv * D;

    const int valid_q = min(BR_TC, desc.Nq - q_start);
    ppg::load_attn_swizzled_16b<T, BR_TC, D_PAD>(
        Q_b + (int64_t)q_start * D, desc.dtype, valid_q, D, D, smem_q, tid, THREADS_TC);
    __syncthreads();

    float acc_o[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        acc_o[dt][0] = acc_o[dt][1] = acc_o[dt][2] = acc_o[dt][3] = 0.0f;
    }

    // m0, m1 維護以 log2 為底的最大值，減少 Softmax 中的指令延遲
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int warp_q_offset = warp_id * 16;
    const int global_i0 = q_start + warp_q_offset + group_id;
    const int global_i1 = global_i0 + 8;
    const bool valid_i0 = (global_i0 < desc.Nq);
    const bool valid_i1 = (global_i1 < desc.Nq);
    const bool block_rows_full = (q_start + BR_TC <= desc.Nq);
    const int max_j0 = global_i0 + causal_offset;
    const int max_j1 = global_i1 + causal_offset;

    for (int j0 = kv_start; j0 < kv_end; j0 += BC_TC) {
        const int valid_kv = min(BC_TC, kv_end - j0);

        ppg::load_attn_swizzled_16b<T, BC_TC, D_PAD>(
            K_b + (int64_t)j0 * D, desc.dtype, valid_kv, D, D, smem_kv.k, tid, THREADS_TC);
        __syncthreads();

        float acc_s[8][4];
        Ops::gemm_nt_16x64_reg(acc_s, smem_q, warp_q_offset, smem_kv.k, lane_id);

        const bool fast_unmasked = block_rows_full && (j0 + BC_TC <= desc.Nkv) &&
                                   (!desc.causal || (j0 + BC_TC - 1 <= q_start + causal_offset));

        float row_max0 = -INFINITY;
        float row_max1 = -INFINITY;

        if (fast_unmasked) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc_s[n][0] *= scale_log2;
                acc_s[n][1] *= scale_log2;
                acc_s[n][2] *= scale_log2;
                acc_s[n][3] *= scale_log2;
                row_max0 = fmaxf(row_max0, fmaxf(acc_s[n][0], acc_s[n][1]));
                row_max1 = fmaxf(row_max1, fmaxf(acc_s[n][2], acc_s[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int gc0 = j0 + n * 8 + tid_in_group * 2;
                int gc1 = gc0 + 1;

                float s00 = acc_s[n][0] * scale_log2;
                float s01 = acc_s[n][1] * scale_log2;
                float s10 = acc_s[n][2] * scale_log2;
                float s11 = acc_s[n][3] * scale_log2;

                if (!valid_i0 || gc0 >= desc.Nkv || (desc.causal && gc0 > max_j0)) s00 = -INFINITY;
                if (!valid_i0 || gc1 >= desc.Nkv || (desc.causal && gc1 > max_j0)) s01 = -INFINITY;
                if (!valid_i1 || gc0 >= desc.Nkv || (desc.causal && gc0 > max_j1)) s10 = -INFINITY;
                if (!valid_i1 || gc1 >= desc.Nkv || (desc.causal && gc1 > max_j1)) s11 = -INFINITY;

                acc_s[n][0] = s00;
                acc_s[n][1] = s01;
                acc_s[n][2] = s10;
                acc_s[n][3] = s11;

                row_max0 = fmaxf(row_max0, fmaxf(s00, s01));
                row_max1 = fmaxf(row_max1, fmaxf(s10, s11));
            }
        }

        row_max0 = fmaxf(row_max0, __shfl_xor(row_max0, 1, 32));
        row_max0 = fmaxf(row_max0, __shfl_xor(row_max0, 2, 32));
        row_max1 = fmaxf(row_max1, __shfl_xor(row_max1, 1, 32));
        row_max1 = fmaxf(row_max1, __shfl_xor(row_max1, 2, 32));

        float m0_new = fmaxf(m0, row_max0);
        float m1_new = fmaxf(m1, row_max1);
        float corr0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
        float corr1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        float p_val[8][4];

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            p_val[n][0] = (row_max0 == -INFINITY || acc_s[n][0] == -INFINITY) ? 0.0f : exp2f(acc_s[n][0] - m0_new);
            p_val[n][1] = (row_max0 == -INFINITY || acc_s[n][1] == -INFINITY) ? 0.0f : exp2f(acc_s[n][1] - m0_new);
            p_val[n][2] = (row_max1 == -INFINITY || acc_s[n][2] == -INFINITY) ? 0.0f : exp2f(acc_s[n][2] - m1_new);
            p_val[n][3] = (row_max1 == -INFINITY || acc_s[n][3] == -INFINITY) ? 0.0f : exp2f(acc_s[n][3] - m1_new);

            sum0 += p_val[n][0] + p_val[n][1];
            sum1 += p_val[n][2] + p_val[n][3];
        }

        sum0 += __shfl_xor(sum0, 1, 32);
        sum0 += __shfl_xor(sum0, 2, 32);
        sum1 += __shfl_xor(sum1, 1, 32);
        sum1 += __shfl_xor(sum1, 2, 32);

        if (row_max0 != -INFINITY) {
            l0 = fmaf(corr0, l0, sum0);
            m0 = m0_new;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                acc_o[dt][0] *= corr0;
                acc_o[dt][1] *= corr0;
            }
        }
        if (row_max1 != -INFINITY) {
            l1 = fmaf(corr1, l1, sum1);
            m1 = m1_new;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                acc_o[dt][2] *= corr1;
                acc_o[dt][3] *= corr1;
            }
        }

        uint32_t p_reg[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            p_reg[ks][0] = pack_f32x2_to_16b<T>(p_val[ks * 2][0], p_val[ks * 2][1]);
            p_reg[ks][1] = pack_f32x2_to_16b<T>(p_val[ks * 2][2], p_val[ks * 2][3]);
            p_reg[ks][2] = pack_f32x2_to_16b<T>(p_val[ks * 2 + 1][0], p_val[ks * 2 + 1][1]);
            p_reg[ks][3] = pack_f32x2_to_16b<T>(p_val[ks * 2 + 1][2], p_val[ks * 2 + 1][3]);
        }

        __syncthreads();

#if PPG_HAS_GFX12_WMMA
        ppg::load_attn_v_transposed_16b<T, BC_TC, D_PAD, Ops::LD_VT>(
            V_b + (int64_t)j0 * D, desc.dtype, valid_kv, D, D, smem_kv.vt, tid, THREADS_TC);
        __syncthreads();

        Ops::gemm_nn_16xD_wmma(acc_o, p_reg, smem_kv.vt, lane_id);
#else
        ppg::load_attn_swizzled_16b<T, BC_TC, D_PAD>(
            V_b + (int64_t)j0 * D, desc.dtype, valid_kv, D, D, smem_kv.k, tid, THREADS_TC);
        __syncthreads();

        Ops::gemm_nn_16xD_reg(acc_o, p_reg, smem_kv.k, lane_id);
#endif
        __syncthreads();
    }

    if constexpr (SPLIT_K) {
        // 還原回自然對數底的 m0, m1 供 splitk_combine 使用
        const float ln2 = 0.69314718055994530942f;
        float m0_nat = (m0 == -INFINITY) ? -INFINITY : (m0 * ln2);
        float m1_nat = (m1 == -INFINITY) ? -INFINITY : (m1 * ln2);

        int64_t split_row_offset = ((int64_t)batch_idx * num_splits + split_idx) * desc.Nq;
        if (valid_i0) {
            partial_m[split_row_offset + global_i0] = m0_nat;
            partial_l[split_row_offset + global_i0] = l0;
            float *out_row0 = partial_o + (split_row_offset + global_i0) * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) out_row0[c0] = acc_o[dt][0];
                if (c1 < D) out_row0[c1] = acc_o[dt][1];
            }
        }
        if (valid_i1) {
            partial_m[split_row_offset + global_i1] = m1_nat;
            partial_l[split_row_offset + global_i1] = l1;
            float *out_row1 = partial_o + (split_row_offset + global_i1) * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) out_row1[c0] = acc_o[dt][2];
                if (c1 < D) out_row1[c1] = acc_o[dt][3];
            }
        }
    } else {
        T *O_b = static_cast<T *>(O_ptr) + (int64_t)batch_idx * desc.Nq * D;
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

        if (valid_i0) {
            T *out_row0 = O_b + (int64_t)global_i0 * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) {
                    float v = acc_o[dt][0] * inv_l0;
                    if constexpr (std::is_same_v<T, __half>) out_row0[c0] = __float2half_rn(v);
                    else out_row0[c0] = hip_bfloat16(v);
                }
                if (c1 < D) {
                    float v = acc_o[dt][1] * inv_l0;
                    if constexpr (std::is_same_v<T, __half>) out_row0[c1] = __float2half_rn(v);
                    else out_row0[c1] = hip_bfloat16(v);
                }
            }
        }
        if (valid_i1) {
            T *out_row1 = O_b + (int64_t)global_i1 * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) {
                    float v = acc_o[dt][2] * inv_l1;
                    if constexpr (std::is_same_v<T, __half>) out_row1[c0] = __float2half_rn(v);
                    else out_row1[c0] = hip_bfloat16(v);
                }
                if (c1 < D) {
                    float v = acc_o[dt][3] * inv_l1;
                    if constexpr (std::is_same_v<T, __half>) out_row1[c1] = __float2half_rn(v);
                    else out_row1[c1] = hip_bfloat16(v);
                }
            }
        }
    }
}

// ============================================================================
// 2. TF32 FlashAttention Kernel
// ============================================================================
template <int D_PAD, bool SPLIT_K>
__global__ void __launch_bounds__(THREADS_TF32, 1)
flash_attn_tf32_residual_kernel(
    pp_attn_desc desc,
    const void * __restrict__ Q_ptr,
    const void * __restrict__ K_ptr,
    const void * __restrict__ V_ptr,
    void * __restrict__ O_ptr,
    float * __restrict__ partial_o,
    float * __restrict__ partial_m,
    float * __restrict__ partial_l,
    int num_splits) {

    using Ops = ppg::PtxTf32ResidualAttnOps<D_PAD>;
    constexpr int D_TILES = D_PAD / 8;

    const int q_block_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;
    const int split_idx = SPLIT_K ? blockIdx.z : 0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    const int q_start = q_block_idx * BR_TF32;
    if (q_start >= desc.Nq) return;

    const int D = desc.D;
    const float scale_log2 = desc.scale * kLog2e;
    const int causal_offset = desc.Nkv - desc.Nq;

    int kv_total_end = desc.Nkv;
    if (desc.causal) {
        int max_q_in_block = min(desc.Nq - 1, q_start + BR_TF32 - 1);
        int max_valid_key = max_q_in_block + causal_offset;
        kv_total_end = (max_valid_key < 0) ? 0 : min(desc.Nkv, max_valid_key + 1);
    }

    int kv_start = 0;
    int kv_end = kv_total_end;
    if constexpr (SPLIT_K) {
        int total_tiles = (kv_total_end + BC_TF32 - 1) / BC_TF32;
        int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        kv_start = split_idx * tiles_per_split * BC_TF32;
        kv_end = min(kv_total_end, (split_idx + 1) * tiles_per_split * BC_TF32);
    }

    extern __shared__ __align__(128) uint8_t dyn_smem_tf32[];
    float (*smem_q)[D_PAD] = reinterpret_cast<float (*)[D_PAD]>(dyn_smem_tf32);
    float (*smem_kv)[D_PAD] = smem_q + BR_TF32;

    const int elem_bytes = (desc.dtype == PP_FP32) ? 4 : 2;
    const char *Q_b = static_cast<const char *>(Q_ptr) + (int64_t)batch_idx * desc.Nq * D * elem_bytes;
    const char *K_b = static_cast<const char *>(K_ptr) + (int64_t)batch_idx * desc.Nkv * D * elem_bytes;
    const char *V_b = static_cast<const char *>(V_ptr) + (int64_t)batch_idx * desc.Nkv * D * elem_bytes;

    const int valid_q = min(BR_TF32, desc.Nq - q_start);
    ppg::load_attn_swizzled_f32<BR_TF32, D_PAD>(
        Q_b + (int64_t)q_start * D * elem_bytes, desc.dtype, valid_q, D, D,
        smem_q, tid, THREADS_TF32);
    __syncthreads();

    float acc_o[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        acc_o[dt][0] = acc_o[dt][1] = acc_o[dt][2] = acc_o[dt][3] = 0.0f;
    }

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int warp_q_offset = warp_id * 16;
    const int global_i0 = q_start + warp_q_offset + group_id;
    const int global_i1 = global_i0 + 8;
    const bool valid_i0 = (global_i0 < desc.Nq);
    const bool valid_i1 = (global_i1 < desc.Nq);
    const bool block_rows_full = (q_start + BR_TF32 <= desc.Nq);
    const int max_j0 = global_i0 + causal_offset;
    const int max_j1 = global_i1 + causal_offset;

    for (int j0 = kv_start; j0 < kv_end; j0 += BC_TF32) {
        const int valid_kv = min(BC_TF32, kv_end - j0);

        ppg::load_attn_swizzled_f32<BC_TF32, D_PAD>(
            K_b + (int64_t)j0 * D * elem_bytes, desc.dtype, valid_kv, D, D,
            smem_kv, tid, THREADS_TF32);
        __syncthreads();

        float acc_s[8][4];
        Ops::gemm_nt_16x64_reg(acc_s, smem_q, warp_q_offset, smem_kv, lane_id);

        const bool fast_unmasked = block_rows_full && (j0 + BC_TF32 <= desc.Nkv) &&
                                   (!desc.causal || (j0 + BC_TF32 - 1 <= q_start + causal_offset));

        float row_max0 = -INFINITY;
        float row_max1 = -INFINITY;

        if (fast_unmasked) {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc_s[n][0] *= scale_log2;
                acc_s[n][1] *= scale_log2;
                acc_s[n][2] *= scale_log2;
                acc_s[n][3] *= scale_log2;
                row_max0 = fmaxf(row_max0, fmaxf(acc_s[n][0], acc_s[n][1]));
                row_max1 = fmaxf(row_max1, fmaxf(acc_s[n][2], acc_s[n][3]));
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                int gc0 = j0 + n * 8 + tid_in_group * 2;
                int gc1 = gc0 + 1;

                float s00 = acc_s[n][0] * scale_log2;
                float s01 = acc_s[n][1] * scale_log2;
                float s10 = acc_s[n][2] * scale_log2;
                float s11 = acc_s[n][3] * scale_log2;

                if (!valid_i0 || gc0 >= desc.Nkv || (desc.causal && gc0 > max_j0)) s00 = -INFINITY;
                if (!valid_i0 || gc1 >= desc.Nkv || (desc.causal && gc1 > max_j0)) s01 = -INFINITY;
                if (!valid_i1 || gc0 >= desc.Nkv || (desc.causal && gc0 > max_j1)) s10 = -INFINITY;
                if (!valid_i1 || gc1 >= desc.Nkv || (desc.causal && gc1 > max_j1)) s11 = -INFINITY;

                acc_s[n][0] = s00;
                acc_s[n][1] = s01;
                acc_s[n][2] = s10;
                acc_s[n][3] = s11;

                row_max0 = fmaxf(row_max0, fmaxf(s00, s01));
                row_max1 = fmaxf(row_max1, fmaxf(s10, s11));
            }
        }

        row_max0 = fmaxf(row_max0, __shfl_xor(row_max0, 1, 32));
        row_max0 = fmaxf(row_max0, __shfl_xor(row_max0, 2, 32));
        row_max1 = fmaxf(row_max1, __shfl_xor(row_max1, 1, 32));
        row_max1 = fmaxf(row_max1, __shfl_xor(row_max1, 2, 32));

        float m0_new = fmaxf(m0, row_max0);
        float m1_new = fmaxf(m1, row_max1);
        float corr0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
        float corr1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);

        float sum0 = 0.0f;
        float sum1 = 0.0f;

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc_s[n][0] = (row_max0 == -INFINITY || acc_s[n][0] == -INFINITY) ? 0.0f : exp2f(acc_s[n][0] - m0_new);
            acc_s[n][1] = (row_max0 == -INFINITY || acc_s[n][1] == -INFINITY) ? 0.0f : exp2f(acc_s[n][1] - m0_new);
            acc_s[n][2] = (row_max1 == -INFINITY || acc_s[n][2] == -INFINITY) ? 0.0f : exp2f(acc_s[n][2] - m1_new);
            acc_s[n][3] = (row_max1 == -INFINITY || acc_s[n][3] == -INFINITY) ? 0.0f : exp2f(acc_s[n][3] - m1_new);

            sum0 += acc_s[n][0] + acc_s[n][1];
            sum1 += acc_s[n][2] + acc_s[n][3];
        }

        sum0 += __shfl_xor(sum0, 1, 32);
        sum0 += __shfl_xor(sum0, 2, 32);
        sum1 += __shfl_xor(sum1, 1, 32);
        sum1 += __shfl_xor(sum1, 2, 32);

        if (row_max0 != -INFINITY) {
            l0 = fmaf(corr0, l0, sum0);
            m0 = m0_new;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                acc_o[dt][0] *= corr0;
                acc_o[dt][1] *= corr0;
            }
        }
        if (row_max1 != -INFINITY) {
            l1 = fmaf(corr1, l1, sum1);
            m1 = m1_new;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                acc_o[dt][2] *= corr1;
                acc_o[dt][3] *= corr1;
            }
        }

        __syncthreads();

        ppg::load_attn_swizzled_f32<BC_TF32, D_PAD>(
            V_b + (int64_t)j0 * D * elem_bytes, desc.dtype, valid_kv, D, D,
            smem_kv, tid, THREADS_TF32);
        __syncthreads();

        Ops::gemm_nn_16xD_reg(acc_o, acc_s, smem_kv, lane_id);
        __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const float ln2 = 0.69314718055994530942f;
        float m0_nat = (m0 == -INFINITY) ? -INFINITY : (m0 * ln2);
        float m1_nat = (m1 == -INFINITY) ? -INFINITY : (m1 * ln2);

        int64_t split_row_offset = ((int64_t)batch_idx * num_splits + split_idx) * desc.Nq;
        if (valid_i0) {
            partial_m[split_row_offset + global_i0] = m0_nat;
            partial_l[split_row_offset + global_i0] = l0;
            float *out_row0 = partial_o + (split_row_offset + global_i0) * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) out_row0[c0] = acc_o[dt][0];
                if (c1 < D) out_row0[c1] = acc_o[dt][1];
            }
        }
        if (valid_i1) {
            partial_m[split_row_offset + global_i1] = m1_nat;
            partial_l[split_row_offset + global_i1] = l1;
            float *out_row1 = partial_o + (split_row_offset + global_i1) * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) out_row1[c0] = acc_o[dt][2];
                if (c1 < D) out_row1[c1] = acc_o[dt][3];
            }
        }
    } else {
        float *O_b = static_cast<float *>(O_ptr) + (int64_t)batch_idx * desc.Nq * D;
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;

        if (valid_i0) {
            float *out_row0 = O_b + (int64_t)global_i0 * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) out_row0[c0] = acc_o[dt][0] * inv_l0;
                if (c1 < D) out_row0[c1] = acc_o[dt][1] * inv_l0;
            }
        }
        if (valid_i1) {
            float *out_row1 = O_b + (int64_t)global_i1 * D;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                int c0 = dt * 8 + tid_in_group * 2;
                int c1 = c0 + 1;
                if (c0 < D) out_row1[c0] = acc_o[dt][2] * inv_l1;
                if (c1 < D) out_row1[c1] = acc_o[dt][3] * inv_l1;
            }
        }
    }
}

// ============================================================================
// 3. FP32 Register-Tiled FlashAttention Kernel
// ============================================================================
template <bool SPLIT_K>
__global__ void __launch_bounds__(THREADS_F32)
flash_attn_reg_f32_kernel(
    pp_attn_desc desc,
    const void * __restrict__ Q_ptr,
    const void * __restrict__ K_ptr,
    const void * __restrict__ V_ptr,
    void * __restrict__ O_ptr,
    float * __restrict__ partial_o,
    float * __restrict__ partial_m,
    float * __restrict__ partial_l,
    int num_splits) {

    const int q_block_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;
    const int split_idx = SPLIT_K ? blockIdx.z : 0;

    const int tid = threadIdx.x;
    const int q_start = q_block_idx * BR_F32;
    if (q_start >= desc.Nq) return;

    const int D = desc.D;
    const float scale_log2 = desc.scale * kLog2e;
    const int causal_offset = desc.Nkv - desc.Nq;

    int kv_total_end = desc.Nkv;
    if (desc.causal) {
        int max_q_in_block = min(desc.Nq - 1, q_start + BR_F32 - 1);
        int max_valid_key = max_q_in_block + causal_offset;
        kv_total_end = (max_valid_key < 0) ? 0 : min(desc.Nkv, max_valid_key + 1);
    }

    int kv_start = 0;
    int kv_end = kv_total_end;
    if constexpr (SPLIT_K) {
        int total_tiles = (kv_total_end + BC_F32 - 1) / BC_F32;
        int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        kv_start = split_idx * tiles_per_split * BC_F32;
        kv_end = min(kv_total_end, (split_idx + 1) * tiles_per_split * BC_F32);
    }

    constexpr int QT_STRIDE = BR_F32;
    constexpr int KT_STRIDE = BC_F32 + 4;
    constexpr int S_STRIDE = BC_F32 + 4;
    const int v_stride = (D <= 64) ? 68 : 132;
    const int kv_floats = max(D * KT_STRIDE, BC_F32 * v_stride);

    extern __shared__ __align__(128) uint8_t dyn_smem_f32[];
    float *smem_qt = reinterpret_cast<float *>(dyn_smem_f32);
    float *smem_kv = smem_qt + D * QT_STRIDE;
    float *smem_s = smem_kv + kv_floats;

    const int64_t q_batch_off = (int64_t)batch_idx * desc.Nq * D;
    const int64_t kv_batch_off = (int64_t)batch_idx * desc.Nkv * D;

    for (int idx = tid; idx < BR_F32 * D; idx += THREADS_F32) {
        int r = idx / D;
        int d = idx % D;
        int gr = q_start + r;
        float val = (gr < desc.Nq) ? load_elem_as_f32<float>(Q_ptr, desc.dtype, q_batch_off + (int64_t)gr * D + d) : 0.0f;
        smem_qt[d * QT_STRIDE + r] = val;
    }

    __shared__ float row_m[BR_F32];
    __shared__ float row_l[BR_F32];
    __shared__ float row_corr[BR_F32];

    if (tid < BR_F32) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_corr[tid] = 1.0f;
    }
    __syncthreads();

    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int r0 = ty * 4;
    const int c0 = tx * 4;

    float acc_o[4][16];
    const int d_iters = (D + 15) / 16;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        for (int di = 0; di < d_iters; ++di) {
            acc_o[r][di] = 0.0f;
        }
    }

    for (int j0 = kv_start; j0 < kv_end; j0 += BC_F32) {
        for (int idx = tid; idx < BC_F32 * D; idx += THREADS_F32) {
            int c = idx / D;
            int d = idx % D;
            int gc = j0 + c;
            float val = (gc < kv_end) ? load_elem_as_f32<float>(K_ptr, desc.dtype, kv_batch_off + (int64_t)gc * D + d) : 0.0f;
            smem_kv[d * KT_STRIDE + c] = val;
        }
        __syncthreads();

        float acc_s[4][4] = {{0.0f}};
        for (int d = 0; d < D; ++d) {
            float q0 = smem_qt[d * QT_STRIDE + (r0 + 0)];
            float q1 = smem_qt[d * QT_STRIDE + (r0 + 1)];
            float q2 = smem_qt[d * QT_STRIDE + (r0 + 2)];
            float q3 = smem_qt[d * QT_STRIDE + (r0 + 3)];

            float k0 = smem_kv[d * KT_STRIDE + (c0 + 0)];
            float k1 = smem_kv[d * KT_STRIDE + (c0 + 1)];
            float k2 = smem_kv[d * KT_STRIDE + (c0 + 2)];
            float k3 = smem_kv[d * KT_STRIDE + (c0 + 3)];

            acc_s[0][0] = fmaf(q0, k0, acc_s[0][0]); acc_s[0][1] = fmaf(q0, k1, acc_s[0][1]);
            acc_s[0][2] = fmaf(q0, k2, acc_s[0][2]); acc_s[0][3] = fmaf(q0, k3, acc_s[0][3]);
            acc_s[1][0] = fmaf(q1, k0, acc_s[1][0]); acc_s[1][1] = fmaf(q1, k1, acc_s[1][1]);
            acc_s[1][2] = fmaf(q1, k2, acc_s[1][2]); acc_s[1][3] = fmaf(q1, k3, acc_s[1][3]);
            acc_s[2][0] = fmaf(q2, k0, acc_s[2][0]); acc_s[2][1] = fmaf(q2, k1, acc_s[2][1]);
            acc_s[2][2] = fmaf(q2, k2, acc_s[2][2]); acc_s[2][3] = fmaf(q2, k3, acc_s[2][3]);
            acc_s[3][0] = fmaf(q3, k0, acc_s[3][0]); acc_s[3][1] = fmaf(q3, k1, acc_s[3][1]);
            acc_s[3][2] = fmaf(q3, k2, acc_s[3][2]); acc_s[3][3] = fmaf(q3, k3, acc_s[3][3]);
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int gr = q_start + r0 + r;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int gc = j0 + c0 + c;
                float s = acc_s[r][c] * scale_log2;
                if (gr >= desc.Nq || gc >= kv_end || (desc.causal && gc > gr + causal_offset)) {
                    s = -INFINITY;
                }
                smem_s[(r0 + r) * S_STRIDE + (c0 + c)] = s;
            }
        }
        __syncthreads();

        const int s_row = tid >> 2;
        const int lane4 = tid & 3;
        float local_max = -INFINITY;
        float vals[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            vals[k] = smem_s[s_row * S_STRIDE + lane4 * 16 + k];
            local_max = fmaxf(local_max, vals[k]);
        }
        local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
        local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));

        float m_prev = row_m[s_row];
        float m_new = fmaxf(m_prev, local_max);
        float corr = (m_prev == -INFINITY) ? 0.0f : exp2f(m_prev - m_new);

        float local_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float p = (local_max == -INFINITY || vals[k] == -INFINITY) ? 0.0f : exp2f(vals[k] - m_new);
            smem_s[s_row * S_STRIDE + lane4 * 16 + k] = p;
            local_sum += p;
        }
        local_sum += __shfl_xor(local_sum, 1, 32);
        local_sum += __shfl_xor(local_sum, 2, 32);

        if (lane4 == 0) {
            if (local_max != -INFINITY) {
                row_l[s_row] = fmaf(corr, row_l[s_row], local_sum);
                row_m[s_row] = m_new;
                row_corr[s_row] = corr;
            } else {
                row_corr[s_row] = 1.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float c_val = row_corr[r0 + r];
            for (int di = 0; di < d_iters; ++di) {
                acc_o[r][di] *= c_val;
            }
        }

        for (int idx = tid; idx < BC_F32 * D; idx += THREADS_F32) {
            int c = idx / D;
            int d = idx % D;
            int gc = j0 + c;
            float val = (gc < kv_end) ? load_elem_as_f32<float>(V_ptr, desc.dtype, kv_batch_off + (int64_t)gc * D + d) : 0.0f;
            smem_kv[c * v_stride + d] = val;
        }
        __syncthreads();

        for (int c = 0; c < BC_F32; ++c) {
            float p0 = smem_s[(r0 + 0) * S_STRIDE + c];
            float p1 = smem_s[(r0 + 1) * S_STRIDE + c];
            float p2 = smem_s[(r0 + 2) * S_STRIDE + c];
            float p3 = smem_s[(r0 + 3) * S_STRIDE + c];
            for (int di = 0; di < d_iters; ++di) {
                int d = tx + di * 16;
                if (d < D) {
                    float v = smem_kv[c * v_stride + d];
                    acc_o[0][di] = fmaf(p0, v, acc_o[0][di]);
                    acc_o[1][di] = fmaf(p1, v, acc_o[1][di]);
                    acc_o[2][di] = fmaf(p2, v, acc_o[2][di]);
                    acc_o[3][di] = fmaf(p3, v, acc_o[3][di]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const float ln2 = 0.69314718055994530942f;
        int64_t split_row_offset = ((int64_t)batch_idx * num_splits + split_idx) * desc.Nq;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lr = r0 + r;
            int gr = q_start + lr;
            if (gr < desc.Nq) {
                if (tx == 0) {
                    float m_val = row_m[lr];
                    partial_m[split_row_offset + gr] = (m_val == -INFINITY) ? -INFINITY : (m_val * ln2);
                    partial_l[split_row_offset + gr] = row_l[lr];
                }
                for (int di = 0; di < d_iters; ++di) {
                    int d = tx + di * 16;
                    if (d < D) {
                        partial_o[(split_row_offset + gr) * D + d] = acc_o[r][di];
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int lr = r0 + r;
            int gr = q_start + lr;
            if (gr < desc.Nq) {
                float l_val = row_l[lr];
                float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
                for (int di = 0; di < d_iters; ++di) {
                    int d = tx + di * 16;
                    if (d < D) {
                        store_f32_as_elem(O_ptr, desc.dtype, q_batch_off + (int64_t)gr * D + d, acc_o[r][di] * inv_l);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. Split-KV Online Softmax Kernel
// ============================================================================
__global__ void flash_attn_splitk_combine_kernel(
    pp_attn_desc desc,
    const float * __restrict__ partial_o,
    const float * __restrict__ partial_m,
    const float * __restrict__ partial_l,
    void * __restrict__ O_ptr,
    int num_splits) {

    const int q_idx = blockIdx.x;
    const int batch_idx = blockIdx.y;
    if (q_idx >= desc.Nq) return;

    const int D = desc.D;
    float global_m = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        int64_t idx = ((int64_t)batch_idx * num_splits + s) * desc.Nq + q_idx;
        global_m = fmaxf(global_m, partial_m[idx]);
    }

    float total_l = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int64_t idx = ((int64_t)batch_idx * num_splits + s) * desc.Nq + q_idx;
        float m_s = partial_m[idx];
        float l_s = partial_l[idx];
        if (m_s != -INFINITY && l_s > 0.0f) {
            total_l += l_s * expf(m_s - global_m);
        }
    }

    const float inv_total_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
    const int64_t out_row_offset = ((int64_t)batch_idx * desc.Nq + q_idx) * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            int64_t row_idx = ((int64_t)batch_idx * num_splits + s) * desc.Nq + q_idx;
            float m_s = partial_m[row_idx];
            float l_s = partial_l[row_idx];
            if (m_s != -INFINITY && l_s > 0.0f) {
                float w = expf(m_s - global_m);
                acc = fmaf(partial_o[row_idx * D + d], w, acc);
            }
        }
        store_f32_as_elem(O_ptr, desc.dtype, out_row_offset + d, acc * inv_total_l);
    }
}

} // namespace

extern "C" int pp_attn_init(void) {
    if (g_attn_workspace == nullptr) {
        if (hipMalloc(&g_attn_workspace, kAttnWorkspaceBytes) != hipSuccess) {
            g_attn_workspace = nullptr;
            return 1;
        }
    }
    return 0;
}

extern "C" void pp_attn_finalize(void) {
    if (g_attn_workspace != nullptr) {
        hipFree(g_attn_workspace);
        g_attn_workspace = nullptr;
    }
}

// ============================================================================
// Host Entry Point: pp_attention
// ============================================================================
extern "C" int pp_attention(
    const pp_attn_desc *desc,
    const void *Q, const void *K, const void *V, void *O,
    hipStream_t stream) {

    if (!desc || !Q || !K || !V || !O) return 1;
    pp_attn_desc d = *desc;
    if (d.B <= 0 || d.Nq <= 0 || d.Nkv <= 0 || d.D <= 0) return 0;

    const bool use_tc_16b = ((d.dtype == PP_FP16 && d.tol >= 5e-4) ||
                             (d.dtype == PP_BF16 && d.tol >= 1e-5)) && (d.D <= 128);
    const bool use_tf32_res = (!use_tc_16b) && (d.dtype == PP_FP32 && d.tol >= 5e-5) && (d.D <= 128);

    const int br = use_tc_16b ? BR_TC : (use_tf32_res ? BR_TF32 : BR_F32);
    const int bc = use_tc_16b ? BC_TC : (use_tf32_res ? BC_TF32 : BC_F32);

    const int q_blocks = (d.Nq + br - 1) / br;
    const int64_t base_blocks = (int64_t)d.B * q_blocks;

    int num_splits = 1;
    float *partial_o = nullptr;
    float *partial_m = nullptr;
    float *partial_l = nullptr;

    if (base_blocks <= 256 && d.Nkv >= 512) {
        float *ws = get_attn_workspace();
        if (ws != nullptr) {
            int max_kv_tiles = (d.Nkv + bc - 1) / bc;
            int target_blocks = (base_blocks <= 85) ? 340 : 512;
            int desired_splits = (int)((target_blocks + base_blocks - 1) / std::max<int64_t>(1, base_blocks));
            int target_splits = std::min({64, max_kv_tiles, desired_splits});

            if (target_splits >= 2) {
                size_t per_split_elems = (size_t)d.B * d.Nq;
                size_t bytes_per_split = per_split_elems * (d.D + 2) * sizeof(float);
                int max_ws_splits = (int)(kAttnWorkspaceBytes / std::max<size_t>(1, bytes_per_split));
                num_splits = std::min(target_splits, max_ws_splits);

                if (num_splits >= 2) {
                    size_t total_rows = (size_t)d.B * num_splits * d.Nq;
                    partial_o = ws;
                    partial_m = partial_o + total_rows * d.D;
                    partial_l = partial_m + total_rows;
                } else {
                    num_splits = 1;
                }
            }
        }
    }

    const bool is_split_k = (num_splits >= 2);
    dim3 grid(q_blocks, d.B, num_splits);

    if (use_tc_16b) {
        fprintf(stderr, "16-bit\n");
        dim3 block(THREADS_TC);
        if (d.dtype == PP_FP16) {
            if (d.D <= 64) {
                if (is_split_k) flash_attn_ptx_16bit_kernel<__half, 64, true><<<grid, block, 0, stream>>>(d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
                else flash_attn_ptx_16bit_kernel<__half, 64, false><<<grid, block, 0, stream>>>(d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
            } else {
                if (is_split_k) flash_attn_ptx_16bit_kernel<__half, 128, true><<<grid, block, 0, stream>>>(d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
                else flash_attn_ptx_16bit_kernel<__half, 128, false><<<grid, block, 0, stream>>>(d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
            }
        } else {
            if (d.D <= 64) {
                if (is_split_k) flash_attn_ptx_16bit_kernel<hip_bfloat16, 64, true><<<grid, block, 0, stream>>>(d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
                else flash_attn_ptx_16bit_kernel<hip_bfloat16, 64, false><<<grid, block, 0, stream>>>(d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
            } else {
                if (is_split_k) flash_attn_ptx_16bit_kernel<hip_bfloat16, 128, true><<<grid, block, 0, stream>>>(d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
                else flash_attn_ptx_16bit_kernel<hip_bfloat16, 128, false><<<grid, block, 0, stream>>>(d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
            }
        }
    } else if (use_tf32_res) {
        fprintf(stderr, "tf32\n");
        dim3 block(THREADS_TF32);
        if (d.D <= 64) {
            size_t smem_bytes = (size_t)(BR_TF32 + BC_TF32) * 64 * sizeof(float);
            if (is_split_k) {
                launch_with_dynamic_smem(
                    flash_attn_tf32_residual_kernel<64, true>, grid, block, smem_bytes, stream,
                    d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
            } else {
                launch_with_dynamic_smem(
                    flash_attn_tf32_residual_kernel<64, false>, grid, block, smem_bytes, stream,
                    d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
            }
        } else {
            size_t smem_bytes = (size_t)(BR_TF32 + BC_TF32) * 128 * sizeof(float);
            if (is_split_k) {
                launch_with_dynamic_smem(
                    flash_attn_tf32_residual_kernel<128, true>, grid, block, smem_bytes, stream,
                    d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
            } else {
                launch_with_dynamic_smem(
                    flash_attn_tf32_residual_kernel<128, false>, grid, block, smem_bytes, stream,
                    d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
            }
        }
    } else {
        fprintf(stderr, "F32\n");
        dim3 block(THREADS_F32);
        constexpr int QT_STRIDE_REG = BR_F32;
        constexpr int KT_STRIDE_REG = BC_F32 + 4;
        constexpr int S_STRIDE_REG = BC_F32 + 4;
        const int v_stride_reg = (d.D <= 64) ? 68 : 132;
        const int kv_floats_reg = std::max(d.D * KT_STRIDE_REG, BC_F32 * v_stride_reg);
        size_t smem_bytes = (size_t)(d.D * QT_STRIDE_REG + kv_floats_reg + BR_F32 * S_STRIDE_REG) * sizeof(float);
        if (is_split_k) {
            launch_with_dynamic_smem(
                flash_attn_reg_f32_kernel<true>, grid, block, smem_bytes, stream,
                d, Q, K, V, O, partial_o, partial_m, partial_l, num_splits);
        } else {
            launch_with_dynamic_smem(
                flash_attn_reg_f32_kernel<false>, grid, block, smem_bytes, stream,
                d, Q, K, V, O, nullptr, nullptr, nullptr, 1);
        }
    }

    if (is_split_k) {
        dim3 combine_grid(d.Nq, d.B);
        dim3 combine_block(d.D <= 64 ? 64 : 128);
        flash_attn_splitk_combine_kernel<<<combine_grid, combine_block, 0, stream>>>(
            d, partial_o, partial_m, partial_l, O, num_splits);
    }

    return hipGetLastError() == hipSuccess ? 0 : 1;
}