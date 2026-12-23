#pragma once
#include <stdint.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include "pp_gemm.h"

namespace ppg {

using namespace nvcuda;

// ============================================================================
// 1. L2 Cache Block Swizzling & Asynchronous Copy Primitives
// ============================================================================

// 2D L2 Cache Swizzling: Row-major to Column-major grouped order
__device__ __forceinline__ void swizzle_block_coords(int &bx, int &by, int grid_x, int grid_y) {
    constexpr int SWIZZLE_M = 8;
    int linear_id = by * grid_x + bx;
    int group_rows = min(SWIZZLE_M, grid_y - (by / SWIZZLE_M) * SWIZZLE_M);
    int group_start_y = (by / SWIZZLE_M) * SWIZZLE_M;
    int local_id = linear_id - group_start_y * grid_x;
    bx = local_id / group_rows;
    by = group_start_y + (local_id % group_rows);
}

// Global -> Shared asynchronous copy (16B, bypass L1)
__device__ __forceinline__ void cp_async_cg_16(void *smem_dst, const void *gmem_src, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_src), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT));
}

// ============================================================================
// 2. Shared PTX Tensor Core & ldmatrix Building Blocks (Used by GEMM & Attn)
// ============================================================================

template <typename Elem16T>
__device__ __forceinline__ void ptx_mma_m16n8k16_f32(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    if constexpr (std::is_same_v<Elem16T, __nv_bfloat16>) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void ptx_mma_m16n8k32_s8(
    int32_t &c0, int32_t &c1, int32_t &c2, int32_t &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ptx_mma_m16n8k8_tf32(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ptx_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void ptx_ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

// ============================================================================
// 3. Type Conversion, Packing & Epilogue Helpers
// ============================================================================

__host__ __device__ __forceinline__ size_t dtype_size_bytes(pp_dtype_t t) {
    return (t == PP_FP64) ? sizeof(double) : ((t == PP_FP32) ? sizeof(float) : sizeof(uint16_t));
}

__device__ __forceinline__ float load_as_float(const void *p, pp_dtype_t t, int64_t idx) {
    switch (t) {
    case PP_FP16: return __half2float(((const __half *)p)[idx]);
    case PP_BF16: return __bfloat162float(((const __nv_bfloat16 *)p)[idx]);
    case PP_FP32: return ((const float *)p)[idx];
    default:      return (float)((const double *)p)[idx];
    }
}

__device__ __forceinline__ double load_as_double(const void *p, pp_dtype_t t, int64_t idx) {
    switch (t) {
    case PP_FP16: return (double)__half2float(((const __half *)p)[idx]);
    case PP_BF16: return (double)__bfloat162float(((const __nv_bfloat16 *)p)[idx]);
    case PP_FP32: return (double)((const float *)p)[idx];
    default:      return ((const double *)p)[idx];
    }
}

__device__ __forceinline__ void store_from_float(void *p, pp_dtype_t t, int64_t idx, float v) {
    switch (t) {
    case PP_FP16: ((__half *)p)[idx] = __float2half(v); break;
    case PP_BF16: ((__nv_bfloat16 *)p)[idx] = __float2bfloat16(v); break;
    case PP_FP32: ((float *)p)[idx] = v; break;
    default:      ((double *)p)[idx] = (double)v; break;
    }
}

__device__ __forceinline__ void store_from_double(void *p, pp_dtype_t t, int64_t idx, double v) {
    switch (t) {
    case PP_FP16: ((__half *)p)[idx] = __double2half(v); break;
    case PP_BF16: ((__nv_bfloat16 *)p)[idx] = __double2bfloat16(v); break;
    case PP_FP32: ((float *)p)[idx] = (float)v; break;
    default:      ((double *)p)[idx] = v; break;
    }
}

template <typename T>
__device__ __forceinline__ T convert_from_float(float v);

template <>
__device__ __forceinline__ __half convert_from_float<__half>(float v) { return __float2half(v); }

template <>
__device__ __forceinline__ __nv_bfloat16 convert_from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <>
__device__ __forceinline__ float convert_from_float<float>(float v) { return v; }

template <>
__device__ __forceinline__ double convert_from_float<double>(float v) { return (double)v; }

template <typename Elem16T>
__device__ __forceinline__ uint32_t pack_two_floats_to_16b(float x, float y) {
    if constexpr (std::is_same_v<Elem16T, __nv_bfloat16>) {
        __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
        return *reinterpret_cast<uint32_t *>(&v);
    } else {
        __half2 v = __floats2half2_rn(x, y);
        return *reinterpret_cast<uint32_t *>(&v);
    }
}

__device__ __forceinline__ uint32_t f32_to_tf32_bits(float x) {
    uint32_t res;
    asm volatile("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(res) : "f"(x));
    return res;
}

__device__ __forceinline__ void split_f32_to_tf32_pair(float x, uint32_t &hi_bits, uint32_t &lo_bits) {
    hi_bits = f32_to_tf32_bits(x);
    float hi_f = __uint_as_float(hi_bits);
    lo_bits = f32_to_tf32_bits(x - hi_f);
}

__device__ __forceinline__ void epilogue_write_f32(
    void *C, pp_dtype_t typeC, int64_t idx, float acc, float alpha, float beta) {
    float out = alpha * acc;
    if (beta != 0.0f) {
        out += beta * load_as_float(C, typeC, idx);
    }
    store_from_float(C, typeC, idx, out);
}

__device__ __forceinline__ void epilogue_write_f64(
    void *C, pp_dtype_t typeC, int64_t idx, double acc, double alpha, double beta) {
    double out = alpha * acc;
    if (beta != 0.0) {
        out += beta * load_as_double(C, typeC, idx);
    }
    store_from_double(C, typeC, idx, out);
}

// ============================================================================
// 4. GEMM Shared Memory Tile Loaders &  CUDA Core Building Blocks
// ============================================================================

// load tile to shared memory
template <typename SmemT, int ROWS, int COLS, int SMEM_STRIDE>
__device__ __forceinline__ void load_tile_A_to_smem(
    const void * __restrict__ A, pp_dtype_t typeAB, pp_op_t opA,
    int M, int K, int64_t lda,
    int row_start, int k_start,
    SmemT smem[ROWS][SMEM_STRIDE],
    int tid, int num_threads) {

    // 16-bit path, move 8 uint4 one time
    if constexpr (sizeof(SmemT) == 2 && (COLS % 8 == 0) && (ROWS % 8 == 0)) {
        const bool is_same_16bit = (std::is_same_v<SmemT, __half> && typeAB == PP_FP16) ||
                                   (std::is_same_v<SmemT, __nv_bfloat16> && typeAB == PP_BF16);
        if (is_same_16bit && (((uintptr_t)A & 15) == 0) && ((lda & 7) == 0) &&
            (row_start + ROWS <= M) && (k_start + COLS <= K)) {
            const SmemT *A_typed = (const SmemT *)A;
            if (opA == PP_OP_N && ((k_start & 7) == 0)) {
                constexpr int VEC_COLS = COLS / 8;
                constexpr int TOTAL_VEC = ROWS * VEC_COLS;
                for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                    int r = idx / VEC_COLS;
                    int c = (idx % VEC_COLS) * 8;
                    uint4 v = *reinterpret_cast<const uint4 *>(&A_typed[(int64_t)(row_start + r) * lda + (k_start + c)]);
                    *reinterpret_cast<uint4 *>(&smem[r][c]) = v;
                }
                return;
            } else if (opA == PP_OP_T && ((row_start & 7) == 0)) {
                constexpr int VEC_ROWS = ROWS / 8;
                constexpr int TOTAL_VEC = COLS * VEC_ROWS;
                for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                    int c = idx / VEC_ROWS;
                    int r = (idx % VEC_ROWS) * 8;
                    uint4 v = *reinterpret_cast<const uint4 *>(&A_typed[(int64_t)(k_start + c) * lda + (row_start + r)]);
                    const SmemT *elems = reinterpret_cast<const SmemT *>(&v);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) smem[r + i][c] = elems[i];
                }
                return;
            }
        }
    }

    // FP32 path, move 4 float one time
    if constexpr (!std::is_same_v<SmemT, double> && (COLS % 4 == 0)) {
        if (typeAB == PP_FP32 && opA == PP_OP_N &&
            (((uintptr_t)A & 15) == 0) && ((lda & 3) == 0) && ((k_start & 3) == 0) &&
            (row_start + ROWS <= M) && (k_start + COLS <= K)) {
            constexpr int VEC_COLS = COLS / 4;
            constexpr int TOTAL_VEC = ROWS * VEC_COLS;
            const float *A_f32 = (const float *)A;
            for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                int r = idx / VEC_COLS;
                int c = (idx % VEC_COLS) * 4;
                float4 v = *reinterpret_cast<const float4 *>(&A_f32[(int64_t)(row_start + r) * lda + (k_start + c)]);
                if constexpr (std::is_same_v<SmemT, float>) {
                    *reinterpret_cast<float4 *>(&smem[r][c]) = v;
                } else {
                    smem[r][c + 0] = convert_from_float<SmemT>(v.x);
                    smem[r][c + 1] = convert_from_float<SmemT>(v.y);
                    smem[r][c + 2] = convert_from_float<SmemT>(v.z);
                    smem[r][c + 3] = convert_from_float<SmemT>(v.w);
                }
            }
            return;
        }
    }

    // FP64 path, move 2 double one time
    if constexpr (!std::is_same_v<SmemT, double> && (COLS % 2 == 0)) {
        if (typeAB == PP_FP64 && opA == PP_OP_N &&
            (((uintptr_t)A & 15) == 0) && ((lda & 1) == 0) && ((k_start & 1) == 0) &&
            (row_start + ROWS <= M) && (k_start + COLS <= K)) {
            constexpr int VEC_COLS = COLS / 2;
            constexpr int TOTAL_VEC = ROWS * VEC_COLS;
            const double *A_f64 = (const double *)A;
            for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                int r = idx / VEC_COLS;
                int c = (idx % VEC_COLS) * 2;
                double2 v = *reinterpret_cast<const double2 *>(&A_f64[(int64_t)(row_start + r) * lda + (k_start + c)]);
                smem[r][c + 0] = convert_from_float<SmemT>((float)v.x);
                smem[r][c + 1] = convert_from_float<SmemT>((float)v.y);
            }
            return;
        }
    }

    // Fallback, for remaining elements
    constexpr int TOTAL = ROWS * COLS;
    for (int idx = tid; idx < TOTAL; idx += num_threads) {
        int r = idx / COLS;
        int c = idx % COLS;
        int gr = row_start + r;
        int gk = k_start + c;
        SmemT val = convert_from_float<SmemT>(0.0f);
        if (gr < M && gk < K) {
            int64_t g_idx = (opA == PP_OP_N) ? ((int64_t)gr * lda + gk) : ((int64_t)gk * lda + gr);
            if constexpr (std::is_same_v<SmemT, double>) {
                val = load_as_double(A, typeAB, g_idx);
            } else {
                val = convert_from_float<SmemT>(load_as_float(A, typeAB, g_idx));
            }
        }
        smem[r][c] = val;
    }
}

template <typename SmemT, int ROWS, int COLS, int SMEM_STRIDE>
__device__ __forceinline__ void load_tile_B_to_smem(
    const void * __restrict__ B, pp_dtype_t typeAB, pp_op_t opB,
    int K, int N, int64_t ldb,
    int k_start, int col_start,
    SmemT smem[ROWS][SMEM_STRIDE],
    int tid, int num_threads) {

    if constexpr (sizeof(SmemT) == 2 && (COLS % 8 == 0) && (ROWS % 8 == 0)) {
        const bool is_same_16bit = (std::is_same_v<SmemT, __half> && typeAB == PP_FP16) ||
                                   (std::is_same_v<SmemT, __nv_bfloat16> && typeAB == PP_BF16);
        if (is_same_16bit && (((uintptr_t)B & 15) == 0) && ((ldb & 7) == 0) &&
            (k_start + ROWS <= K) && (col_start + COLS <= N)) {
            const SmemT *B_typed = (const SmemT *)B;
            if (opB == PP_OP_N && ((col_start & 7) == 0)) {
                constexpr int VEC_COLS = COLS / 8;
                constexpr int TOTAL_VEC = ROWS * VEC_COLS;
                for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                    int r = idx / VEC_COLS;
                    int c = (idx % VEC_COLS) * 8;
                    uint4 v = *reinterpret_cast<const uint4 *>(&B_typed[(int64_t)(k_start + r) * ldb + (col_start + c)]);
                    *reinterpret_cast<uint4 *>(&smem[r][c]) = v;
                }
                return;
            } else if (opB == PP_OP_T && ((k_start & 7) == 0)) {
                constexpr int VEC_ROWS = ROWS / 8;
                constexpr int TOTAL_VEC = COLS * VEC_ROWS;
                for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                    int c = idx / VEC_ROWS;
                    int r = (idx % VEC_ROWS) * 8;
                    uint4 v = *reinterpret_cast<const uint4 *>(&B_typed[(int64_t)(col_start + c) * ldb + (k_start + r)]);
                    const SmemT *elems = reinterpret_cast<const SmemT *>(&v);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) smem[r + i][c] = elems[i];
                }
                return;
            }
        }
    }

    if constexpr (!std::is_same_v<SmemT, double> && (COLS % 4 == 0)) {
        if (typeAB == PP_FP32 && opB == PP_OP_N &&
            (((uintptr_t)B & 15) == 0) && ((ldb & 3) == 0) && ((col_start & 3) == 0) &&
            (k_start + ROWS <= K) && (col_start + COLS <= N)) {
            constexpr int VEC_COLS = COLS / 4;
            constexpr int TOTAL_VEC = ROWS * VEC_COLS;
            const float *B_f32 = (const float *)B;
            for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                int r = idx / VEC_COLS;
                int c = (idx % VEC_COLS) * 4;
                float4 v = *reinterpret_cast<const float4 *>(&B_f32[(int64_t)(k_start + r) * ldb + (col_start + c)]);
                if constexpr (std::is_same_v<SmemT, float>) {
                    *reinterpret_cast<float4 *>(&smem[r][c]) = v;
                } else {
                    smem[r][c + 0] = convert_from_float<SmemT>(v.x);
                    smem[r][c + 1] = convert_from_float<SmemT>(v.y);
                    smem[r][c + 2] = convert_from_float<SmemT>(v.z);
                    smem[r][c + 3] = convert_from_float<SmemT>(v.w);
                }
            }
            return;
        }
    }

    if constexpr (!std::is_same_v<SmemT, double> && (COLS % 2 == 0)) {
        if (typeAB == PP_FP64 && opB == PP_OP_N &&
            (((uintptr_t)B & 15) == 0) && ((ldb & 1) == 0) && ((col_start & 1) == 0) &&
            (k_start + ROWS <= K) && (col_start + COLS <= N)) {
            constexpr int VEC_COLS = COLS / 2;
            constexpr int TOTAL_VEC = ROWS * VEC_COLS;
            const double *B_f64 = (const double *)B;
            for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
                int r = idx / VEC_COLS;
                int c = (idx % VEC_COLS) * 2;
                double2 v = *reinterpret_cast<const double2 *>(&B_f64[(int64_t)(k_start + r) * ldb + (col_start + c)]);
                smem[r][c + 0] = convert_from_float<SmemT>((float)v.x);
                smem[r][c + 1] = convert_from_float<SmemT>((float)v.y);
            }
            return;
        }
    }

    constexpr int TOTAL = ROWS * COLS;
    for (int idx = tid; idx < TOTAL; idx += num_threads) {
        int r = idx / COLS;
        int c = idx % COLS;
        int gk = k_start + r;
        int gc = col_start + c;
        SmemT val = convert_from_float<SmemT>(0.0f);
        if (gk < K && gc < N) {
            int64_t g_idx = (opB == PP_OP_N) ? ((int64_t)gk * ldb + gc) : ((int64_t)gc * ldb + gk);
            if constexpr (std::is_same_v<SmemT, double>) {
                val = load_as_double(B, typeAB, g_idx);
            } else {
                val = convert_from_float<SmemT>(load_as_float(B, typeAB, g_idx));
            }
        }
        smem[r][c] = val;
    }
}


// Register-tiled CUDA Core for f32
// $$C_{TM \times TN} \mathrel{+}= A_{TM \times BK} \times B_{BK \times TN}$$
template <int BK, int TM, int TN, int SMEM_A_STRIDE, int SMEM_B_STRIDE>
__device__ __forceinline__ void mma_reg_tile_f32_vec4(
    float reg_c[TM][TN],
    const float smem_a[][SMEM_A_STRIDE],
    const float smem_b[][SMEM_B_STRIDE],
    int row_base, int col_base) {
    static_assert(TM % 4 == 0 && TN % 4 == 0, "TM and TN must be multiples of 4");
    float reg_a[TM];
    float reg_b[TN];

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
        #pragma unroll
        for (int i = 0; i < TM; i += 4) {
            *reinterpret_cast<float4 *>(&reg_a[i]) = *reinterpret_cast<const float4 *>(&smem_a[k][row_base + i]);
        }
        #pragma unroll
        for (int j = 0; j < TN; j += 4) {
            *reinterpret_cast<float4 *>(&reg_b[j]) = *reinterpret_cast<const float4 *>(&smem_b[k][col_base + j]);
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                reg_c[i][j] = fmaf(reg_a[i], reg_b[j], reg_c[i][j]);
            }
        }
    }
}

// Register-tiled CUDA Core
template <typename ComputeT, int BK, int TM, int TN, int SMEM_A_STRIDE, int SMEM_B_STRIDE>
__device__ __forceinline__ void mma_reg_tile(
    ComputeT reg_c[TM][TN],
    const ComputeT smem_a[][SMEM_A_STRIDE],
    const ComputeT smem_b[][SMEM_B_STRIDE],
    int row_base, int col_base) {
    ComputeT reg_a[TM];
    ComputeT reg_b[TN];

    #pragma unroll
    for (int k = 0; k < BK; ++k) {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            reg_a[i] = smem_a[row_base + i][k];
        }
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            reg_b[j] = smem_b[k][col_base + j];
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                reg_c[i][j] += reg_a[i] * reg_b[j];
            }
        }
    }
}

// ============================================================================
// 5. Fused FlashAttention 16-bit Tensor Core Building Blocks (Reusing ptx_*)
// ============================================================================

// load from global memory to shared memory with XOR Swizzling to prevent Shared Memory Bank Conflict
template <typename Elem16T, int TILE_ROWS, int D_PAD>
__device__ __forceinline__ void load_attn_swizzled_16b(
    const void * __restrict__ src, pp_dtype_t dtype,
    int valid_rows, int valid_cols, int64_t ld,
    Elem16T smem[TILE_ROWS][D_PAD],
    int tid, int num_threads) {

    const bool is_same_16bit = (std::is_same_v<Elem16T, __half> && dtype == PP_FP16) ||
                               (std::is_same_v<Elem16T, __nv_bfloat16> && dtype == PP_BF16);

    // 16-bit (uint4) path
    if (is_same_16bit && (valid_rows == TILE_ROWS) && (valid_cols == D_PAD) &&
        (((uintptr_t)src & 15) == 0) && ((ld & 7) == 0)) {
        const Elem16T *src_typed = static_cast<const Elem16T *>(src);
        constexpr int VEC_COLS = D_PAD >> 3;
        constexpr int TOTAL_VEC = TILE_ROWS * VEC_COLS;
        for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
            int r = idx / VEC_COLS;
            int chunk = idx % VEC_COLS;
            int phys_col = (chunk ^ (r & 7)) << 3;
            *reinterpret_cast<uint4 *>(&smem[r][phys_col]) =
                *reinterpret_cast<const uint4 *>(src_typed + (int64_t)r * ld + (chunk << 3));
        }
        return;
    }

    // others
    constexpr int TOTAL_ELEMS = TILE_ROWS * D_PAD;
    for (int idx = tid; idx < TOTAL_ELEMS; idx += num_threads) {
        int r = idx / D_PAD;
        int c = idx % D_PAD;
        Elem16T val = convert_from_float<Elem16T>(0.0f);
        if (r < valid_rows && c < valid_cols) {
            val = convert_from_float<Elem16T>(load_as_float(src, dtype, (int64_t)r * ld + c));
        }
        int chunk = c >> 3;
        int phys_col = ((chunk ^ (r & 7)) << 3) + (c & 7);
        smem[r][phys_col] = val;
    }
}

template <typename Elem16T, int D_PAD>
struct PtxFusedAttnOps {
    static constexpr int D_STEPS = D_PAD / 16; // 4 (D=64) or 8 (D=128)
    static constexpr int D_TILES = D_PAD / 8;  // 8 (D=64) or 16 (D=128)
    // $S_{16 \times 64} = Q_{16 \times D} \times K^T_{D \times 64}$
    static __device__ __forceinline__ void gemm_nt_16x64_reg(
        float acc_s[8][4],          // leave results in registers
        const Elem16T smem_q[][D_PAD], int q_row_base,
        const Elem16T smem_k[][D_PAD],
        int lane_id) {

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc_s[n][0] = acc_s[n][1] = acc_s[n][2] = acc_s[n][3] = 0.0f;
        }

        const int ld_row = lane_id & 15;
        const int ld_chunk_off = (lane_id >> 4) & 1;

        #pragma unroll
        for (int ds = 0; ds < D_STEPS; ++ds) {
            uint32_t frag_q[4];
            int qr = q_row_base + ld_row;
            int q_chunk = ds * 2 + ld_chunk_off;
            ptx_ldmatrix_x4(
                frag_q[0], frag_q[1], frag_q[2], frag_q[3],
                &smem_q[qr][(q_chunk ^ (qr & 7)) << 3]);

            #pragma unroll
            for (int n2 = 0; n2 < 4; ++n2) {
                uint32_t frag_kt[2][2];
                int kr = n2 * 16 + ld_row;
                int k_chunk = ds * 2 + ld_chunk_off;
                ptx_ldmatrix_x4(
                    frag_kt[0][0], frag_kt[0][1], frag_kt[1][0], frag_kt[1][1],
                    &smem_k[kr][(k_chunk ^ (kr & 7)) << 3]);

                ptx_mma_m16n8k16_f32<Elem16T>(
                    acc_s[n2 * 2 + 0][0], acc_s[n2 * 2 + 0][1], acc_s[n2 * 2 + 0][2], acc_s[n2 * 2 + 0][3],
                    frag_q[0], frag_q[1], frag_q[2], frag_q[3],
                    frag_kt[0][0], frag_kt[1][0]);
                ptx_mma_m16n8k16_f32<Elem16T>(
                    acc_s[n2 * 2 + 1][0], acc_s[n2 * 2 + 1][1], acc_s[n2 * 2 + 1][2], acc_s[n2 * 2 + 1][3],
                    frag_q[0], frag_q[1], frag_q[2], frag_q[3],
                    frag_kt[0][1], frag_kt[1][1]);
            }
        }
    }
    // $O_{16 \times D} \mathrel{+}= P_{16 \times 64} \times V_{64 \times D}$
    static __device__ __forceinline__ void gemm_nn_16xD_reg(
        float acc_o[D_TILES][4],
        const uint32_t frag_p[4][4],
        const Elem16T smem_v[][D_PAD],
        int lane_id) {

        const int ld_row = lane_id & 15;
        const int ld_chunk_off = (lane_id >> 4) & 1;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int vr = ks * 16 + ld_row;
            #pragma unroll
            for (int dt2 = 0; dt2 < (D_TILES >> 1); ++dt2) {
                uint32_t frag_v[2][2];
                int v_chunk = dt2 * 2 + ld_chunk_off;
                ptx_ldmatrix_x4_trans(
                    frag_v[0][0], frag_v[0][1], frag_v[1][0], frag_v[1][1],
                    &smem_v[vr][(v_chunk ^ (vr & 7)) << 3]);

                ptx_mma_m16n8k16_f32<Elem16T>(
                    acc_o[dt2 * 2 + 0][0], acc_o[dt2 * 2 + 0][1], acc_o[dt2 * 2 + 0][2], acc_o[dt2 * 2 + 0][3],
                    frag_p[ks][0], frag_p[ks][1], frag_p[ks][2], frag_p[ks][3],
                    frag_v[0][0], frag_v[0][1]);
                ptx_mma_m16n8k16_f32<Elem16T>(
                    acc_o[dt2 * 2 + 1][0], acc_o[dt2 * 2 + 1][1], acc_o[dt2 * 2 + 1][2], acc_o[dt2 * 2 + 1][3],
                    frag_p[ks][0], frag_p[ks][1], frag_p[ks][2], frag_p[ks][3],
                    frag_v[1][0], frag_v[1][1]);
            }
        }
    }
};

// ============================================================================
// 6. Fused FlashAttention TF32 Residual Building Blocks 
// ============================================================================

__device__ __forceinline__ int swizzle_f32_col(int row, int col) {
    return (((col >> 2) ^ (row & 7)) << 2) + (col & 3);
}

// load from global memory to shared memory with XOR Swizzling, FP32 ver.
template <int TILE_ROWS, int D_PAD>
__device__ __forceinline__ void load_attn_swizzled_f32(
    const void * __restrict__ src, pp_dtype_t dtype,
    int valid_rows, int valid_cols, int64_t ld,
    float smem[TILE_ROWS][D_PAD],
    int tid, int num_threads) {

    if (dtype == PP_FP32 && (valid_rows == TILE_ROWS) && (valid_cols == D_PAD) &&
        (((uintptr_t)src & 15) == 0) && ((ld & 3) == 0)) {
        const float *src_f32 = static_cast<const float *>(src);
        constexpr int VEC_COLS = D_PAD >> 2;
        constexpr int TOTAL_VEC = TILE_ROWS * VEC_COLS;
        for (int idx = tid; idx < TOTAL_VEC; idx += num_threads) {
            int r = idx / VEC_COLS;
            int chunk = idx % VEC_COLS;
            int phys_col = (chunk ^ (r & 7)) << 2;
            *reinterpret_cast<float4 *>(&smem[r][phys_col]) =
                *reinterpret_cast<const float4 *>(src_f32 + (int64_t)r * ld + (chunk << 2));
        }
        return;
    }

    constexpr int TOTAL_ELEMS = TILE_ROWS * D_PAD;
    for (int idx = tid; idx < TOTAL_ELEMS; idx += num_threads) {
        int r = idx / D_PAD;
        int c = idx % D_PAD;
        float val = 0.0f;
        if (r < valid_rows && c < valid_cols) {
            val = load_as_float(src, dtype, (int64_t)r * ld + c);
        }
        int chunk = c >> 2;
        int phys_col = ((chunk ^ (r & 7)) << 2) + (c & 3);
        smem[r][phys_col] = val;
    }
}

template <int D_PAD>
struct PtxTf32ResidualAttnOps {
    static constexpr int D_STEPS = D_PAD / 8; // 8 (D=64) or 16 (D=128)
    static constexpr int D_TILES = D_PAD / 8; // 8 (D=64) or 16 (D=128)

    // $S_{16 \times 64} = Q_{16 \times D} \times K^T_{D \times 64}$
    static __device__ __forceinline__ void gemm_nt_16x64_reg(
        float acc_s[8][4],
        const float smem_q[][D_PAD], int q_row_base,
        const float smem_k[][D_PAD],
        int lane_id) {

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            acc_s[n][0] = acc_s[n][1] = acc_s[n][2] = acc_s[n][3] = 0.0f;
        }

        const int group_id = lane_id >> 2;
        const int tid_in_group = lane_id & 3;
        const int qr0 = q_row_base + group_id;
        const int qr1 = qr0 + 8;

        for (int ds = 0; ds < D_STEPS; ++ds) {
            const int c0 = ds * 8 + tid_in_group;
            const int c1 = c0 + 4;

            uint32_t q_hi[4], q_lo[4];
            split_f32_to_tf32_pair(smem_q[qr0][swizzle_f32_col(qr0, c0)], q_hi[0], q_lo[0]);
            split_f32_to_tf32_pair(smem_q[qr1][swizzle_f32_col(qr1, c0)], q_hi[1], q_lo[1]);
            split_f32_to_tf32_pair(smem_q[qr0][swizzle_f32_col(qr0, c1)], q_hi[2], q_lo[2]);
            split_f32_to_tf32_pair(smem_q[qr1][swizzle_f32_col(qr1, c1)], q_hi[3], q_lo[3]);

            uint32_t k_hi[8][2], k_lo[8][2];
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int kr = n * 8 + group_id;
                split_f32_to_tf32_pair(smem_k[kr][swizzle_f32_col(kr, c0)], k_hi[n][0], k_lo[n][0]);
                split_f32_to_tf32_pair(smem_k[kr][swizzle_f32_col(kr, c1)], k_hi[n][1], k_lo[n][1]);
            }

            // Pass 1: Q_hi * K_hi
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                ptx_mma_m16n8k8_tf32(
                    acc_s[n][0], acc_s[n][1], acc_s[n][2], acc_s[n][3],
                    q_hi[0], q_hi[1], q_hi[2], q_hi[3], k_hi[n][0], k_hi[n][1]);
            }
            // Pass 2: Q_hi * K_lo
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                ptx_mma_m16n8k8_tf32(
                    acc_s[n][0], acc_s[n][1], acc_s[n][2], acc_s[n][3],
                    q_hi[0], q_hi[1], q_hi[2], q_hi[3], k_lo[n][0], k_lo[n][1]);
            }
            // Pass 3: Q_lo * K_hi
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                ptx_mma_m16n8k8_tf32(
                    acc_s[n][0], acc_s[n][1], acc_s[n][2], acc_s[n][3],
                    q_lo[0], q_lo[1], q_lo[2], q_lo[3], k_hi[n][0], k_hi[n][1]);
            }
        }
    }
    
    // $O_{16 \times D} \mathrel{+}= P_{16 \times 64} \times V_{64 \times D}$
    static __device__ __forceinline__ void gemm_nn_16xD_reg(
        float acc_o[D_TILES][4],
        const float p_val[8][4],
        const float smem_v[][D_PAD],
        int lane_id) {

        const int group_id = lane_id >> 2;
        const int tid_in_group = lane_id & 3;
        const int group_base = lane_id & ~3;
        const int src_lo = group_base | (tid_in_group >> 1);
        const int src_hi = group_base | (2 + (tid_in_group >> 1));
        const bool pick_odd = ((tid_in_group & 1) != 0);

        for (int ks = 0; ks < 8; ++ks) {
            float r0_e0 = __shfl_sync(0xffffffffu, p_val[ks][0], src_lo);
            float r0_e1 = __shfl_sync(0xffffffffu, p_val[ks][1], src_lo);
            float r1_e0 = __shfl_sync(0xffffffffu, p_val[ks][2], src_lo);
            float r1_e1 = __shfl_sync(0xffffffffu, p_val[ks][3], src_lo);

            float r0_h0 = __shfl_sync(0xffffffffu, p_val[ks][0], src_hi);
            float r0_h1 = __shfl_sync(0xffffffffu, p_val[ks][1], src_hi);
            float r1_h0 = __shfl_sync(0xffffffffu, p_val[ks][2], src_hi);
            float r1_h1 = __shfl_sync(0xffffffffu, p_val[ks][3], src_hi);

            float a0_f = pick_odd ? r0_e1 : r0_e0;
            float a1_f = pick_odd ? r1_e1 : r1_e0;
            float a2_f = pick_odd ? r0_h1 : r0_h0;
            float a3_f = pick_odd ? r1_h1 : r1_h0;

            uint32_t p_hi[4], p_lo[4];
            split_f32_to_tf32_pair(a0_f, p_hi[0], p_lo[0]);
            split_f32_to_tf32_pair(a1_f, p_hi[1], p_lo[1]);
            split_f32_to_tf32_pair(a2_f, p_hi[2], p_lo[2]);
            split_f32_to_tf32_pair(a3_f, p_hi[3], p_lo[3]);

            const int vr0 = ks * 8 + tid_in_group;
            const int vr1 = vr0 + 4;

            uint32_t v_hi[D_TILES][2], v_lo[D_TILES][2];
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                const int vc = dt * 8 + group_id;
                split_f32_to_tf32_pair(smem_v[vr0][swizzle_f32_col(vr0, vc)], v_hi[dt][0], v_lo[dt][0]);
                split_f32_to_tf32_pair(smem_v[vr1][swizzle_f32_col(vr1, vc)], v_hi[dt][1], v_lo[dt][1]);
            }

            // Pass 1: P_hi * V_hi
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                ptx_mma_m16n8k8_tf32(
                    acc_o[dt][0], acc_o[dt][1], acc_o[dt][2], acc_o[dt][3],
                    p_hi[0], p_hi[1], p_hi[2], p_hi[3], v_hi[dt][0], v_hi[dt][1]);
            }
            // Pass 2: P_hi * V_lo
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                ptx_mma_m16n8k8_tf32(
                    acc_o[dt][0], acc_o[dt][1], acc_o[dt][2], acc_o[dt][3],
                    p_hi[0], p_hi[1], p_hi[2], p_hi[3], v_lo[dt][0], v_lo[dt][1]);
            }
            // Pass 3: P_lo * V_hi
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                ptx_mma_m16n8k8_tf32(
                    acc_o[dt][0], acc_o[dt][1], acc_o[dt][2], acc_o[dt][3],
                    p_lo[0], p_lo[1], p_lo[2], p_lo[3], v_hi[dt][0], v_hi[dt][1]);
            }
        }
    }
};

} // namespace ppg