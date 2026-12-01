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
  std::streampos sz = f.tellg();
  if (sz <= 0) { set_err(errbuf, errlen, "Empty or unreadable TensorRT engine file"); return nullptr; }
  f.seekg(0, std::ios::beg);
  std::vector<char> buf(static_cast<size_t>(sz));
  if (!f.read(buf.data(), static_cast<std::streamsize>(sz))) { set_err(errbuf, errlen, "Failed to read engine file"); return nullptr; }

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

static bool tensor_nelem_f32(nvinfer1::ICudaEngine* engine, const char* name, size_t* out_nelem) {
  if (!engine || !name) return false;
  if (engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) return false;
  nvinfer1::Dims dims = engine->getTensorShape(name);
  if (dims.nbDims <= 0) return false;
  size_t n = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] <= 0) return false;
    if (n > SIZE_MAX / static_cast<size_t>(dims.d[i])) return false;
    n *= static_cast<size_t>(dims.d[i]);
  }
  *out_nelem = n;
  return true;
}

int pdl_trt_run_f32(pdl_trt_ctx* ctx, const float* in_data, size_t in_nelem, float* out_data, size_t out_nelem, char* errbuf, size_t errlen) {
  if (!ctx || !ctx->exec || !ctx->engine) { set_err(errbuf, errlen, "Null TensorRT context"); return -1; }
  if (!in_data || !out_data) { set_err(errbuf, errlen, "Null data buffer"); return -1; }
  if (ctx->engine->getNbIOTensors() < 2) { set_err(errbuf, errlen, "Engine must have at least 2 IO tensors"); return -1; }
  const char* in_name  = ctx->engine->getIOTensorName(0);
  const char* out_name = ctx->engine->getIOTensorName(1);
  size_t exp_in = 0, exp_out = 0;
  if (!tensor_nelem_f32(ctx->engine.get(), in_name, &exp_in) || in_nelem != exp_in) {
    set_err(errbuf, errlen, "Input tensor shape or dtype mismatch");
    return -1;
  }
  if (!tensor_nelem_f32(ctx->engine.get(), out_name, &exp_out) || out_nelem != exp_out) {
    set_err(errbuf, errlen, "Output tensor shape or dtype mismatch");
    return -1;
  }
  if (in_nelem > SIZE_MAX / sizeof(float) || out_nelem > SIZE_MAX / sizeof(float)) {
    set_err(errbuf, errlen, "Tensor byte size overflow");
    return -1;
  }
  const size_t in_bytes  = in_nelem * sizeof(float);
  const size_t out_bytes = out_nelem * sizeof(float);

  void *d_in = nullptr, *d_out = nullptr;
  cudaStream_t stream = nullptr;
  int rc = -1;
  if (cudaStreamCreate(&stream) != cudaSuccess) {
    set_err(errbuf, errlen, "cudaStreamCreate failed");
    return -1;
  }
  if (cudaMalloc(&d_in, in_bytes) != cudaSuccess || cudaMalloc(&d_out, out_bytes) != cudaSuccess) {
    set_err(errbuf, errlen, "cudaMalloc failed");
    goto cleanup;
  }
  if (cudaMemcpyAsync(d_in, in_data, in_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    set_err(errbuf, errlen, "cudaMemcpyAsync H2D failed");
    goto cleanup;
  }
  ctx->exec->setTensorAddress(in_name, d_in);
  ctx->exec->setTensorAddress(out_name, d_out);
  if (!ctx->exec->enqueueV3(stream)) {
    set_err(errbuf, errlen, "TensorRT enqueueV3 failed");
    goto cleanup;
  }
  if (cudaMemcpyAsync(out_data, d_out, out_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
    set_err(errbuf, errlen, "cudaMemcpyAsync D2H failed");
    goto cleanup;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess) {
    set_err(errbuf, errlen, "cudaStreamSynchronize failed");
    goto cleanup;
  }
  rc = 0;

cleanup:
  if (d_in) cudaFree(d_in);
  if (d_out) cudaFree(d_out);
  if (stream) cudaStreamDestroy(stream);
  return rc;
}
}
