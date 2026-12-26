// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_PROMPT_BUILDER_H_
#define INCLUDE_MINI_LLAMA_PROMPT_BUILDER_H_

#include <string>
#include <vector>

#include "../mini-llama/chat.h"

namespace mini_llama {

// 默认使用纯文本，也支持 qwen2 和包含消息循环、条件与拼接的模板。
class PromptBuilder {
public:
  PromptBuilder() = default;

  // Set a chat template. If empty, uses plain text mode.
  void SetChatTemplate(const std::string &template_str);

  // Build prompt from messages.
  std::string Build(const std::vector<ChatMessage> &messages) const;

private:
  std::string chat_template_;

  std::string BuildPlain(const std::vector<ChatMessage> &messages) const;
  std::string BuildQwen2(const std::vector<ChatMessage> &messages) const;
};

// Load chat template from a GGUF file. Returns the raw Jinja2 template string
// if present, or "qwen2" as a fallback for known model families.
std::string LoadChatTemplateFromGguf(const std::string &gguf_path);

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_PROMPT_BUILDER_H_
