#include "../include/mini-llama/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../include/mini-llama/ops.h"
#include "../include/mini-llama/validation.h"

namespace mini_llama {
namespace {

void ValidateLogits(const Tensor& logits) {
  if (logits.num_dims() != 1 || logits.data.empty()) {
    throw std::runtime_error("sampler: expected nonempty 1D logits");
  }
  logits.ValidateStorage("sampler");
  for (float value : logits.data) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("sampler: logits must be finite");
    }
  }
}

}  // namespace

MiniSampler::MiniSampler(unsigned int seed)
    : rng_(seed == 0 ? std::random_device{}() : seed) {}

MiniSampler::MiniSampler(const SamplingParams& params)
    : MiniSampler(params.seed) {}

int MiniSampler::SampleGreedy(const Tensor& logits) {
  ValidateLogits(logits);
  return ArgMax(logits);
}

int MiniSampler::SampleTemperature(const Tensor& logits, float temperature) {
  return Sample(logits, {temperature, 0});
}

int MiniSampler::SampleTopK(const Tensor& logits, float temperature,
                            int top_k) {
  if (top_k <= 0) {
    throw std::runtime_error("SampleTopK: top_k must be positive");
  }
  return Sample(logits, {temperature, top_k});
}

int MiniSampler::Sample(const Tensor& logits, const SamplingParams& params) {
  if (!validation::IsNonnegativeFinite(params.temperature)) {
    throw std::runtime_error("sampler: invalid temperature");
  }
  if (params.top_k < 0) {
    throw std::runtime_error("sampler: top_k must be non-negative");
  }
  if (params.temperature < 1e-6f || params.top_k == 1) {
    return SampleGreedy(logits);
  }

  ValidateLogits(logits);
  const auto& scores = logits.data;
  std::vector<int> ids(scores.size());
  std::iota(ids.begin(), ids.end(), 0);
  if (params.top_k > 0) {
    const int k = std::min(params.top_k, logits.shape[0]);
    std::partial_sort(
        ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
          return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
    ids.resize(k);
  }

  // 先减最大值再除以温度，避免大分数在缩放时溢出。
  const float peak = *std::max_element(scores.begin(), scores.end());
  std::vector<float> weights;
  weights.reserve(ids.size());
  float sum = 0.0f;
  for (int id : ids) {
    const float weight = std::exp((scores[id] - peak) / params.temperature);
    weights.push_back(weight);
    sum += weight;
  }

  const float draw = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng_);
  float cumulative = 0.0f;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    cumulative += weights[i] / sum;
    if (draw <= cumulative) {
      return ids[i];
    }
  }
  return ids.back();
}

}  // namespace mini_llama
