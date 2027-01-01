#include <stdexcept>

#include "../include/mini-llama/model.h"

#ifdef MINI_LLAMA_USE_CUDA
#include "mini-llama/cuda/model.h"
#endif

namespace mini_llama {
namespace {

LayerWeights PrepareCpuLayer(const LayerWeights& src) {
  LayerWeights layer;
  layer.attention_norm = QuantizedTensor{src.attention_norm.Dequantize()};
  layer.wq = QuantizedTensor{src.wq.Dequantize()};
  layer.wk = QuantizedTensor{src.wk.Dequantize()};
  layer.wv = QuantizedTensor{src.wv.Dequantize()};
  layer.bq = QuantizedTensor{src.bq.Dequantize()};
  layer.bk = QuantizedTensor{src.bk.Dequantize()};
  layer.bv = QuantizedTensor{src.bv.Dequantize()};
  layer.wo = QuantizedTensor{src.wo.Dequantize()};
  layer.ffn_norm = QuantizedTensor{src.ffn_norm.Dequantize()};
  layer.w_gate = QuantizedTensor{src.w_gate.Dequantize()};
  layer.w_up = QuantizedTensor{src.w_up.Dequantize()};
  layer.w_down = QuantizedTensor{src.w_down.Dequantize()};
  return layer;
}

MiniLlamaModel PrepareCpuModel(const MiniLlamaModel& src) {
  MiniLlamaModel model;
  model.config = src.config;
  // 输入只查一行。即使输出共享这份映射，也只为输出投影展开一次完整矩阵。
  model.token_embedding = src.token_embedding;
  model.layers.reserve(src.layers.size());
  for (const auto& layer : src.layers) {
    model.layers.push_back(PrepareCpuLayer(layer));
  }
  model.final_norm = QuantizedTensor{src.final_norm.Dequantize()};
  model.lm_head = QuantizedTensor{src.lm_head.Dequantize()};
  return model;
}

}  // namespace

MiniLlamaModel PrepareModel(const MiniLlamaModel& src,
                            MiniLlamaDeviceType device) {
  switch (device) {
    case MiniLlamaDeviceType::kCpu:
      return PrepareCpuModel(src);
    case MiniLlamaDeviceType::kCuda: {
#ifdef MINI_LLAMA_USE_CUDA
      MiniLlamaModel model;
      model.config = src.config;
      model.cuda_weights = std::make_shared<cuda::CudaModel>(src);
      return model;
#else
      throw std::runtime_error("CUDA backend was not built. Set -DMINI_LLAMA_CUDA=ON");
#endif
    }
  }
  throw std::invalid_argument("unsupported model device");
}

}  // namespace mini_llama
