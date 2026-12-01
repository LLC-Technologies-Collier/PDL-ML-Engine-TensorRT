#ifndef PDL_TRT_BRIDGE_H
#define PDL_TRT_BRIDGE_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct pdl_trt_ctx pdl_trt_ctx;
pdl_trt_ctx* pdl_trt_load_engine(const char* engine_path, char* errbuf, size_t errlen);
void         pdl_trt_free(pdl_trt_ctx* ctx);
int          pdl_trt_run_f32(pdl_trt_ctx* ctx, const float* in_data, size_t in_nelem, float* out_data, size_t out_nelem, char* errbuf, size_t errlen);
#ifdef __cplusplus
}
#endif
#endif
