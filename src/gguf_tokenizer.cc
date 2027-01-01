#include <stdexcept>
#include <string_view>

#include "../include/mini-llama/tokenizer.h"
#include "../include/mini-llama/validation.h"
#include "gguf_metadata.h"

namespace mini_llama {
namespace {

const auto& Strings(const GgufContent& file, const std::string& key) {
  const auto& array = Metadata<GgufArray>(file, key);
  if (array.type != static_cast<uint32_t>(GgufValueType::kString)) {
    throw std::runtime_error("expected string array for " + key);
  }
  return array.elements;
}

int TokenId(const GgufContent& file, const std::string& key, int size) {
  const auto id = Metadata<uint32_t>(file, key);
  if (id >= static_cast<uint32_t>(size)) {
    throw std::runtime_error("out-of-range " + key);
  }
  return static_cast<int>(id);
}

}  // namespace

BpeTokenizer BpeTokenizer::FromGguf(const GgufContent& file) {
  if (Metadata<GgufString>(file, "tokenizer.ggml.model").View() != "gpt2" ||
      Metadata<GgufString>(file, "tokenizer.ggml.pre").View() != "qwen2") {
    throw std::runtime_error("expected a Qwen2 byte-level BPE tokenizer");
  }

  BpeTokenizer tokenizer;
  const auto& tokens = Strings(file, "tokenizer.ggml.tokens");
  const int size = validation::PositiveInt(tokens.size(), "vocabulary size");
  tokenizer.vocab_.reserve(size);
  for (int id = 0; id < size; ++id) {
    const auto token = std::get<GgufString>(tokens[id]).View();
    if (!tokenizer.vocab_.emplace(token, id).second) {
      throw std::runtime_error("duplicate GGUF token");
    }
  }
  tokenizer.bos_id_ = TokenId(file, "tokenizer.ggml.bos_token_id", size);
  tokenizer.eos_id_ = TokenId(file, "tokenizer.ggml.eos_token_id", size);
  if (!tokenizer.InitVocabulary()) {
    throw std::runtime_error("invalid GGUF vocabulary");
  }

  const auto& merges = Strings(file, "tokenizer.ggml.merges");
  int rank = 0;
  for (const auto& value : merges) {
    const auto rule = std::get<GgufString>(value).View();
    const auto space = rule.find(' ');
    if (space == std::string_view::npos || space == 0 ||
        space + 1 == rule.size()) {
      throw std::runtime_error("invalid GGUF merge rule");
    }
    tokenizer.merge_ranks_.emplace(
        TokenPair(rule.substr(0, space), rule.substr(space + 1)), rank++);
  }
  return tokenizer;
}

}  // namespace mini_llama
