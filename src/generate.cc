#include "../include/mini-llama/generate.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#include "../include/mini-llama/chat.h"
#include "../include/mini-llama/forward.h"
#ifdef MINI_LLAMA_USE_CUDA
#include "mini-llama/cuda/forward.h"
#endif

namespace mini_llama {
namespace {

void ValidateRequest(const ModelConfig& c, const std::vector<int>& prompt,
                     int n_predict) {
  if (prompt.empty() || n_predict < 0) {
    throw std::invalid_argument("Generate: empty prompt or negative n_predict");
  }
  if (n_predict > c.max_seq_len ||
      prompt.size() > static_cast<std::size_t>(c.max_seq_len - n_predict)) {
    throw std::out_of_range("Generate: request exceeds context window");
  }
}

template <class Model, class Cache>
std::vector<int> GenerateFrom(const Model& model,
                              const std::vector<int>& suffix, int start_pos,
                              Cache& cache, int n_predict,
                              const SamplingParams& params, int eos_id,
                              const std::function<void(int)>& on_token = {}) {
  MiniSampler sampler(params);
  Tensor logits = ForwardBatch(model, suffix, start_pos, cache);

  // 提示词末位已经给出首个预测，只有还要继续生成时才回送新 token。
  std::vector<int> generated;
  generated.reserve(n_predict);
  int pos = start_pos + static_cast<int>(suffix.size());
  for (int step = 0; step < n_predict; ++step) {
    const int next = sampler.Sample(logits, params);
    generated.push_back(next);
    if (on_token && next != eos_id) {
      on_token(next);
    }
    if (next == eos_id || step + 1 == n_predict) {
      break;
    }
    logits = ForwardToken(model, next, pos++, cache);
  }
  return generated;
}

template <class Cache>
void ReserveCache(std::unique_ptr<Cache>& cache, const ModelConfig& c, int length) {
  if (!cache) {
    cache = std::make_unique<Cache>(c.n_layers, length, c.n_kv_heads, c.head_dim);
  } else if (length > cache->capacity()) {
    const int old = cache->capacity();
    const int grown = old + std::min(old, c.max_seq_len - old);
    cache->Reserve(std::max(length, grown));
  }
}

}  // namespace

std::vector<int> Generate(const MiniLlamaModel& model,
                          const std::vector<int>& prompt, int n_predict,
                          const SamplingParams& params, int eos_id) {
  const ModelConfig& c = model.config;
  ValidateRequest(c, prompt, n_predict);
  if (n_predict == 0) {
    return {};
  }
  const int length = static_cast<int>(prompt.size()) + n_predict;
#ifdef MINI_LLAMA_USE_CUDA
  if (model.cuda_weights) {
    cuda::CudaKVCache cache(c.n_layers, length, c.n_kv_heads, c.head_dim);
    return GenerateFrom(*model.cuda_weights, prompt, 0, cache, n_predict, params, eos_id);
  }
#endif
  KVCache cache(c.n_layers, length, c.n_kv_heads, c.head_dim);
  return GenerateFrom(model, prompt, 0, cache, n_predict, params, eos_id);
}

std::vector<int> ChatSession::GenerateTurn(
    const MiniLlamaModel& model, const std::vector<int>& prompt,
    int n_predict, int eos_id, const std::function<void(int)>& on_token) {
  const auto& c = model.config;
  ValidateRequest(c, prompt, n_predict);
  last_reused_tokens = 0;
  if (n_predict == 0) {
    return {};
  }
  const auto begin = std::chrono::steady_clock::now();
  const int prompt_size = static_cast<int>(prompt.size());
  const int length = prompt_size + n_predict;
  if (cached_model_ != &model) {
    kv_cache_.reset();
#ifdef MINI_LLAMA_USE_CUDA
    cuda_kv_cache_.reset();
#endif
    cached_model_ = &model;
    prefix_cache.Clear();
  }

  // 手动登记的其他路径没有对应的 KV，索引含多条路径时重新建立缓存。
  const auto matched = prefix_cache.size() == 1 ? LongestCachedPrefix(prompt) : 0;
  // KV 中没有末位的词表分数。完全命中时仍要重算最后一个位置。
  const int start = static_cast<int>(std::min(matched, prompt.size() - 1));
  const std::vector<int> suffix(prompt.begin() + start, prompt.end());

  // 只有一份连续 KV。覆盖分叉后的槽位前先撤销旧索引，异常时也不会误命中。
  prefix_cache.Clear();
  token_history.resize(start);
  const auto generate = [&](const auto& weights, auto& cache) {
    ReserveCache(cache, c, length);
    return GenerateFrom(weights, suffix, start, *cache, n_predict,
                        sampling_params, eos_id, on_token);
  };
  auto output = [&] {
#ifdef MINI_LLAMA_USE_CUDA
    if (model.cuda_weights) {
      return generate(*model.cuda_weights, cuda_kv_cache_);
    }
#endif
    return generate(model, kv_cache_);
  }();
  token_history.insert(token_history.end(), suffix.begin(), suffix.end());
  // 最后一次采样后循环已退出，该 token 尚未写入 KV。
  token_history.insert(token_history.end(), output.begin(), output.end() - 1);
  RecordPrefix(token_history);
  last_reused_tokens = start;
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - begin;
  RecordTurn(prompt_size, static_cast<int>(output.size()), elapsed.count());
  return output;
}

}  // namespace mini_llama
