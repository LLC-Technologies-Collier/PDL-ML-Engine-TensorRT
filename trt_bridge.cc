#include "trt_bridge.h"
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

class TrtLogger : public nvinfer1::ILogger {
  void log(Severity s, const char* msg) noexcept override { (void)s; (void)msg; }
};
static TrtLogger gLogger;

struct pdl_trt_ctx {
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> exec;
};

static void set_err(char* buf, size_t len, const char* msg) {
  if (buf && len > 0) { std::strncpy(buf, msg, len - 1); buf[len - 1] = '\0'; }
}

extern "C" {
pdl_trt_ctx* pdl_trt_load_engine(const char* engine_path, char* errbuf, size_t errlen) {
  std::ifstream f(engine_path, std::ios::binary | std::ios::ate);
  if (!f) { set_err(errbuf, errlen, "Cannot open TensorRT engine file"); return nullptr; }
  std::streamsize sz = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<char> buf(static_cast<size_t>(sz));
  if (!f.read(buf.data(), sz)) { set_err(errbuf, errlen, "Failed to read engine file"); return nullptr; }

  auto ctx = std::make_unique<pdl_trt_ctx>();
  ctx->runtime.reset(nvinfer1::createInferRuntime(gLogger));
  if (!ctx->runtime) { set_err(errbuf, errlen, "createInferRuntime failed"); return nullptr; }
  ctx->engine.reset(ctx->runtime->deserializeCudaEngine(buf.data(), buf.size()));
  if (!ctx->engine) { set_err(errbuf, errlen, "deserializeCudaEngine failed"); return nullptr; }
  ctx->exec.reset(ctx->engine->createExecutionContext());
  if (!ctx->exec) { set_err(errbuf, errlen, "createExecutionContext failed"); return nullptr; }
  return ctx.release();
}

void pdl_trt_free(pdl_trt_ctx* ctx) { delete ctx; }

int pdl_trt_run_f32(pdl_trt_ctx* ctx, const float* in_data, size_t in_nelem, float* out_data, size_t out_nelem, char* errbuf, size_t errlen) {
  if (!ctx || !ctx->exec) { set_err(errbuf, errlen, "Null TensorRT context"); return -1; }
  void *d_in = nullptr, *d_out = nullptr;
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cudaMalloc(&d_in,  in_nelem  * sizeof(float));
  cudaMalloc(&d_out, out_nelem * sizeof(float));
  cudaMemcpyAsync(d_in, in_data, in_nelem * sizeof(float), cudaMemcpyHostToDevice, stream);
  ctx->exec->setTensorAddress(ctx->engine->getIOTensorName(0), d_in);
  ctx->exec->setTensorAddress(ctx->engine->getIOTensorName(1), d_out);
  bool ok = ctx->exec->enqueueV3(stream);
  if (ok) cudaMemcpyAsync(out_data, d_out, out_nelem * sizeof(float), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  cudaFree(d_in);
  cudaFree(d_out);
  cudaStreamDestroy(stream);
  if (!ok) { set_err(errbuf, errlen, "TensorRT enqueueV3 failed"); return -1; }
  return 0;
}
}
