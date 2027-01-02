// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <vector>

#include "engine.h"

namespace mini_llama {

class ArgumentParser;

void RegisterSamplingArgs(ArgumentParser& parser, SamplingParams& params);
bool ParseSamplingUpdate(const std::string& line, SamplingParams& params);

struct ChatMessage {
  std::string role;
  std::string content;
};

template <class Backend>
class ChatSession {
 public:
  explicit ChatSession(MiniLLamaEngine<Backend>& engine) : engine_(engine) {}

  MiniLLamaEngine<Backend>& engine() { return engine_; }
  const std::vector<ChatMessage>& messages() const { return messages_; }

  void AddMessage(const std::string& role, const std::string& content) {
    messages_.push_back({role, content});
  }

  void DiscardLastMessage() {
    if (!messages_.empty()) {
      messages_.pop_back();
    }
  }

  void Clear() {
    messages_.clear();
    engine_.Reset();
  }

 private:
  MiniLLamaEngine<Backend>& engine_;
  std::vector<ChatMessage> messages_;
};

}  // namespace mini_llama
