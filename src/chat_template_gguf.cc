// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "../include/mini-llama/gguf.h"
#include "../include/mini-llama/prompt_builder.h"

#include <stdexcept>

namespace mini_llama {

std::string LoadChatTemplateFromGguf(const std::string &gguf_path) {
  try {
    GgufReadContext context;
    MapGGufFile(gguf_path, context);
    context.skip_arrays = true;
    GgufHeader header{};
    GetGgufHeader(header, context);

    bool qwen2 = false;
    for (uint64_t i = 0; i < header.metadata_kv_count; ++i) {
      GgufMetadataKv kv{};
      GetGgufMetadataKv(kv, context);
      const auto *text = std::get_if<GgufString>(&kv.value);
      if (!text) {
        continue;
      }
      const auto key = kv.key.View();
      if (key == "tokenizer.chat_template") {
        return std::string(text->View());
      }
      if (key == "general.architecture") {
        qwen2 = text->View() == "qwen2";
      }
    }
    return qwen2 ? "qwen2" : "";
  } catch (const std::runtime_error &) {
    return {};
  }
}

} // namespace mini_llama
