#include "mini-llama/sampler.h"
#include "test_main.h"

#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using mini_llama::MiniSampler;
using mini_llama::SamplingParams;
using mini_llama::Tensor;

bool GreedySelection() {
  Tensor logits({4});
  logits.data = {-5, -1, -1, -2};
  MiniSampler sampler(42);
  MINI_LLAMA_ASSERT_EQ(sampler.Sample(logits, {}), 1);
  MINI_LLAMA_ASSERT_EQ(sampler.SampleTemperature(logits, 1e-7f), 1);
  MINI_LLAMA_ASSERT_EQ(sampler.SampleTopK(logits, 1.0f, 1), 1);
  return true;
}

bool GreedyAcrossGroups() {
  for (int n = 1; n <= 33; ++n) {
    Tensor scores({n}, -5.0f);
    for (int i = 0; i < n; ++i) {
      scores.data[i] = -1;
      scores.data.back() = -1;
      MINI_LLAMA_ASSERT_EQ(MiniSampler::SampleGreedy(scores), i);
      scores.data[i] = std::numeric_limits<float>::quiet_NaN();
      MINI_LLAMA_ASSERT_THROWS_WITH(MiniSampler::SampleGreedy(scores),
                                    std::runtime_error, "finite");
      scores.data[i] = -5;
    }
  }
  return true;
}

bool CheckSequence(int k, const std::vector<int> &expected) {
  Tensor logits({5});
  logits.data = {1.5f, -0.5f, 2.0f, 1.5f, 0.5f};
  const SamplingParams params{0.8f, k, 42};
  MiniSampler sampler(params);
  for (int id : expected) {
    MINI_LLAMA_ASSERT_EQ(sampler.Sample(logits, params), id);
  }
  return true;
}

bool SeededSamplingMatchesReference() {
  // ref 中 0 和 3 同分，k = 2 时只有较小的 ID 0 与最高分的 ID 2 入选。
  return CheckSequence(0, {2, 3, 4, 0, 3, 3, 2, 2, 0, 2, 0, 0}) &&
         CheckSequence(2, {2, 0, 0, 2, 0, 0, 2, 2, 2, 2, 2, 2}) &&
         CheckSequence(3, {2, 3, 3, 2, 0, 3, 0, 0, 2, 2, 2, 2}) &&
         CheckSequence(10, {2, 3, 4, 2, 3, 3, 0, 0, 2, 0, 2, 2});
}

bool RejectInvalidSamples() {
  MiniSampler sampler(42);
  Tensor scores({2});
  MINI_LLAMA_ASSERT_THROWS_WITH(sampler.Sample(Tensor(), {}),
                                std::runtime_error, "logits");
  MINI_LLAMA_ASSERT_THROWS_WITH(sampler.Sample(scores, {1.0f, -1}),
                                std::runtime_error, "top_k");
  MINI_LLAMA_ASSERT_THROWS_WITH(sampler.SampleTopK(scores, 1.0f, 0),
                                std::runtime_error, "top_k");
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  MINI_LLAMA_ASSERT_THROWS_WITH(sampler.Sample(scores, {nan, 1}),
                                std::runtime_error, "temperature");
  MINI_LLAMA_ASSERT_THROWS_WITH(sampler.Sample(scores, {-1.0f, 0}),
                                std::runtime_error, "temperature");
  scores.data[1] = std::numeric_limits<float>::infinity();
  MINI_LLAMA_ASSERT_THROWS_WITH(sampler.Sample(scores, {}),
                                std::runtime_error, "finite");
  return true;
}

struct SamplerTests {
  SamplerTests() {
    RegistryTest("sampler_greedy", GreedySelection);
    RegistryTest("sampler_greedy_groups", GreedyAcrossGroups);
    RegistryTest("sampler_seeded_reference", SeededSamplingMatchesReference);
    RegistryTest("sampler_invalid_inputs", RejectInvalidSamples);
  }
} sampler_tests;

} // namespace
