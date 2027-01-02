#include "mini-llama/cpu/model.h"

namespace mini_llama {
namespace {

CpuLayerWeights PrepareCpuLayer(const LayerWeights& src) {
  CpuLayerWeights layer;
  layer.attention_norm = src.attention_norm.Dequantize();
  layer.wq = src.wq.Dequantize();
  layer.wk = src.wk.Dequantize();
  layer.wv = src.wv.Dequantize();
  layer.bq = src.bq.Dequantize();
  layer.bk = src.bk.Dequantize();
  layer.bv = src.bv.Dequantize();
  layer.wo = src.wo.Dequantize();
  layer.ffn_norm = src.ffn_norm.Dequantize();
  layer.w_gate = src.w_gate.Dequantize();
  layer.w_up = src.w_up.Dequantize();
  layer.w_down = src.w_down.Dequantize();
  return layer;
}

}  // namespace

MiniLlamaModel PrepareCpuModel(const ModelWeights& src) {
  MiniLlamaModel model;
  model.config = src.config;
  // 输入只查一行。即使输出共享这份映射，也只为输出投影展开一次完整矩阵。
  model.token_embedding = src.token_embedding;
  model.layers.reserve(src.layers.size());
  for (const auto& layer : src.layers) {
    model.layers.push_back(PrepareCpuLayer(layer));
  }
  model.final_norm = src.final_norm.Dequantize();
  model.lm_head = src.lm_head.Dequantize();
  return model;
}

}  // namespace mini_llama
