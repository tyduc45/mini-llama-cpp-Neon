#ifndef INCLUDE_MINI_LLAMA_SAMPLER_H_
#define INCLUDE_MINI_LLAMA_SAMPLER_H_

#include <random>

#include "host_tensor.h"

namespace mini_llama {

struct SamplingParams {
  float temperature = 0.0f;
  int top_k = 0;         // 0 保留整个词表
  unsigned int seed = 0; // 0 使用随机种子
};

class MiniSampler {
public:
  explicit MiniSampler(unsigned int seed = 0);
  explicit MiniSampler(const SamplingParams &params);

  // 构造时只设置一次随机种子，后续各步沿用同一随机序列。
  int Sample(const Tensor &logits, const SamplingParams &params);
  static int SampleGreedy(const Tensor &logits);
  int SampleTemperature(const Tensor &logits, float temperature);
  int SampleTopK(const Tensor &logits, float temperature, int top_k);

private:
  std::mt19937 rng_;
};

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_SAMPLER_H_
