// pp_attn.h -- PP26 HW4 attention interface. Do not modify.
#pragma once
#include "pp_gemm.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int B, Nq, Nkv, D;
    pp_dtype_t dtype;   // type of Q, K, V and O: PP_FP16, PP_BF16 or PP_FP32
    int causal;         // 0 or 1
    double scale;
    double tol;         // required accuracy, see Section 4.5
} pp_attn_desc;

int  pp_attn_init(void);   // called once, not timed; you may call pp_gemm_init here
int  pp_attention(const pp_attn_desc *desc,
                  const void *Q, const void *K, const void *V, void *O,
                  cudaStream_t stream);   // device pointers
void pp_attn_finalize(void);

#ifdef __cplusplus
}
#endif
