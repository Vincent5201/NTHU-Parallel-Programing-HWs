// pp_gemm.h -- PP26 HW4 GEMM library interface. Do not modify.
#pragma once
#include <stdint.h>
#include <hip/hip_runtime.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum { PP_FP16 = 0, PP_BF16 = 1, PP_FP32 = 2, PP_FP64 = 3 } pp_dtype_t;
typedef enum { PP_OP_N = 0, PP_OP_T = 1 } pp_op_t;

typedef struct {
    int M, N, K;
    pp_op_t opA, opB;
    pp_dtype_t typeAB;     // data type of A and B (always the same)
    pp_dtype_t typeC;      // data type of C
    int64_t lda, ldb, ldc; // leading dimensions, in elements
    int batch;             // >= 1
    int64_t strideA, strideB, strideC; // in elements, used when batch > 1
    double alpha, beta;
    double tol;            // required accuracy, see Section 3.3
} pp_gemm_desc;

int  pp_gemm_init(void);       // called once before any pp_gemm call (not timed)
int  pp_gemm(const pp_gemm_desc *desc,
             const void *A, const void *B, void *C,
             hipStream_t stream); // A, B, C are device pointers
void pp_gemm_finalize(void);   // called once at the end

#ifdef __cplusplus
}
#endif
