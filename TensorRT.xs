#define PERL_NO_GET_CONTEXT
#include "EXTERN.h"
#include "perl.h"
#include "XSUB.h"
#include "trt_bridge.h"

MODULE = PDL::ML::Engine::TensorRT  PACKAGE = PDL::ML::Engine::TensorRT

IV
_xs_load(const char* path)
  CODE:
    char err[512] = {0};
    pdl_trt_ctx* ctx = pdl_trt_load_engine(path, err, sizeof(err));
    if (!ctx) croak("PDL::ML::Engine::TensorRT: %s", err[0] ? err : "load failed");
    RETVAL = PTR2IV(ctx);
  OUTPUT:
    RETVAL

void
_xs_free(IV ptr)
  CODE:
    if (ptr) pdl_trt_free(INT2PTR(pdl_trt_ctx*, ptr));

SV*
_xs_run_f32(IV ptr, SV* in_bytes, UV in_nelem, UV out_nelem)
  CODE:
    if (in_nelem > SIZE_MAX / sizeof(float) || out_nelem > SIZE_MAX / sizeof(float)) {
      croak("PDL::ML::Engine::TensorRT: tensor size overflow");
    }
    size_t in_needed  = (size_t)in_nelem * sizeof(float);
    size_t out_needed = (size_t)out_nelem * sizeof(float);
    STRLEN len = 0;
    const float* in_p = (const float*)SvPVbyte(in_bytes, len);
    if ((size_t)len < in_needed) {
      croak("PDL::ML::Engine::TensorRT: input buffer too small (%zu < %zu)", (size_t)len, in_needed);
    }
    SV* out_sv = newSV(out_needed > 0 ? out_needed : 1);
    SvPOK_only(out_sv);
    SvCUR_set(out_sv, out_needed);
    float* out_p = (float*)SvPVX(out_sv);
    char err[512] = {0};
    if (pdl_trt_run_f32(INT2PTR(pdl_trt_ctx*, ptr), in_p, (size_t)in_nelem, out_p, (size_t)out_nelem, err, sizeof(err)) != 0) {
      SvREFCNT_dec(out_sv);
      croak("PDL::ML::Engine::TensorRT: %s", err[0] ? err : "run failed");
    }
    RETVAL = out_sv;
  OUTPUT:
    RETVAL
