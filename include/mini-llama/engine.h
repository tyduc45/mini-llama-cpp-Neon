#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include "inference_stats.h"
#include "radix_tree.h"
#include "sampler.h"
#include "validation.h"

namespace mini_llama {

struct GenerationConfig {
  int n_predict = 32;
  int eos_id = -1;
  std::function<void(int)> on_token = {};
};

// 每个引擎独占一条 KV 序列，借用的模型应比引擎活得更久。
template <class Backend>
class MiniLLamaEngine {
  using Clock = std::chrono::steady_clock;

 public:
  using Model = typename Backend::Model;
  using Cache = typename Backend::Cache;

  explicit MiniLLamaEngine(const Model& model, SamplingParams params = {})
      : model_(model) {
    SetSamplingParams(params);
  }
  MiniLLamaEngine(const Model&&, SamplingParams = {}) = delete;

  std::vector<int> Generate(const std::vector<int>& prompt,
                            const GenerationConfig& config);
  int ContextSize() const { return model_.config.max_seq_len; }
  void Reset();
  void SetSamplingParams(const SamplingParams& params);
  const SamplingParams& GetSamplingParams() const { return sampling_params_; }
  const InferenceStats& GetStats() const { return last_; }
  const InferenceStats& GetTotals() const { return totals_; }
  std::size_t LongestCachedPrefix(const std::vector<int>& tokens) const {
    return prefix_cache_.LongestPrefix(tokens);
  }

 private:
  const Model& model_;
  std::unique_ptr<Cache> cache_;
  RadixTree prefix_cache_;
  SamplingParams sampling_params_;
  InferenceStats last_;
  InferenceStats totals_;

  static double ElapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  void EnsureCache(int length);
  int MatchPrefix(const std::vector<int>& prompt);
  void UpdateHistory(const std::vector<int>& prompt, const std::vector<int>& output);
  void FinishTurn(const InferenceStats& stats);
};

}  // namespace mini_llama

#include "engine.tpp"
