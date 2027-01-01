// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_CHAT_H_
#define INCLUDE_MINI_LLAMA_CHAT_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#ifdef MINI_LLAMA_USE_CUDA
#include "./cuda/kv_cache.h"
#endif
#include "./kv_cache.h"
#include "./radix_tree.h"
#include "./sampler.h"

namespace mini_llama {

struct MiniLlamaModel;

struct ChatMessage {
  std::string role; // "system", "user", "assistant"
  std::string content;
};

// 文本消息、已计算的 token 序列和累计统计分别更新。
class ChatSession {
public:
  std::vector<ChatMessage> messages;
  std::vector<int> token_history;
  RadixTree prefix_cache; // 只索引 token 序列，不持有 KV 张量。
  SamplingParams sampling_params;

  int total_prompt_tokens = 0;
  int total_generated_tokens = 0;
  double total_time_ms = 0.0;

  int last_reused_tokens = 0;

  ChatSession() = default;

  // prompt 是本轮完整对话的 token。模型在会话期间保持不变。
  std::vector<int> GenerateTurn(const MiniLlamaModel &model,
                                const std::vector<int> &prompt, int n_predict,
                                int eos_id = -1,
                                const std::function<void(int)>& on_token = {});

  // 保留采样参数，清空本轮会话的所有记录。
  void Clear();

  void AddMessage(const std::string &role, const std::string &content);

  void RecordTurn(int prompt_tokens, int generated_tokens, double time_ms);

  void SetTokenHistory(const std::vector<int> &tokens);

  void AppendToken(int token);

  void RecordPrefix(const std::vector<int> &tokens);

  std::size_t LongestCachedPrefix(const std::vector<int> &tokens) const;

private:
  const MiniLlamaModel *cached_model_ = nullptr;
  std::unique_ptr<KVCache> kv_cache_;
#ifdef MINI_LLAMA_USE_CUDA
  std::unique_ptr<cuda::CudaKVCache> cuda_kv_cache_;
#endif
};

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_CHAT_H_
