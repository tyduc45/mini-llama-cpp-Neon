// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_CHAT_H_
#define INCLUDE_MINI_LLAMA_CHAT_H_

#include <cstddef>
#include <string>
#include <vector>

#include "./radix_tree.h"
#include "./sampler.h"

namespace mini_llama {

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

  ChatSession() = default;

  // 保留采样参数，清空本轮会话的所有记录。
  void Clear();

  void AddMessage(const std::string &role, const std::string &content);

  void RecordTurn(int prompt_tokens, int generated_tokens, double time_ms);

  void SetTokenHistory(const std::vector<int> &tokens);

  void AppendToken(int token);

  void RecordPrefix(const std::vector<int> &tokens);

  std::size_t LongestCachedPrefix(const std::vector<int> &tokens) const;
};

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_CHAT_H_
