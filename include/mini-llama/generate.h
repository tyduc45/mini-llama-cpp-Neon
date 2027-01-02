#pragma once

#include "engine.h"

namespace mini_llama {

// 单次生成使用已准备的模型。跨轮复用 KV 时直接持有 MiniLLamaEngine。
template <class Backend>
std::vector<int> Generate(const typename Backend::Model& model,
                          const std::vector<int>& prompt, int n_predict,
                          const SamplingParams& params = {}, int eos_id = -1) {
  MiniLLamaEngine<Backend> engine(model, params);
  return engine.Generate(prompt, {n_predict, eos_id});
}

template <class Model>
std::vector<int> Generate(const Model& model, const std::vector<int>& prompt,
                          int n_predict, const SamplingParams& params = {},
                          int eos_id = -1) {
  return Generate<typename Model::Backend>(model, prompt, n_predict, params, eos_id);
}

}  // namespace mini_llama
