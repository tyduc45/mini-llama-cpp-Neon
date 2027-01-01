#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "gguf_fixture.h"
#include "mini-llama/tokenizer.h"
#include "test_main.h"

namespace {

using mini_llama::BpeTokenizer;
using mini_llama::GgufFixture;
using mini_llama::GgufValueType;

BpeTokenizer LoadTokenizer(uint32_t eos, std::string_view merge) {
  GgufFixture file(0, 6);
  const auto strings = [&](std::string_view key,
                           std::initializer_list<std::string_view> values) {
    file.String(key);
    file.Write(GgufValueType::kArray);
    file.Write(GgufValueType::kString);
    file.Write<uint64_t>(values.size());
    for (const auto value : values) {
      file.String(value);
    }
  };
  file.String("tokenizer.ggml.model");
  file.Write(GgufValueType::kString);
  file.String("gpt2");
  file.String("tokenizer.ggml.pre");
  file.Write(GgufValueType::kString);
  file.String("qwen2");
  file.String("tokenizer.ggml.bos_token_id");
  file.Write(GgufValueType::kUint32);
  file.Write<uint32_t>(0);
  file.String("tokenizer.ggml.eos_token_id");
  file.Write(GgufValueType::kUint32);
  file.Write(eos);
  strings("tokenizer.ggml.tokens",
          {"<|start|>", "<|end|>", "h", "i", "hi", "Ġ", "Ġhi"});
  strings("tokenizer.ggml.merges", {merge, "Ġ hi"});
  return BpeTokenizer::FromGguf(file.Load());
}

bool EncodeAfterUnmap() {
  const auto tokenizer = LoadTokenizer(1, "h i");
  MINI_LLAMA_ASSERT_EQ(tokenizer.bos_id(), 0);
  MINI_LLAMA_ASSERT_EQ(tokenizer.eos_id(), 1);
  const auto text = "<|start|>hi hi<|end|>";
  const auto ids = tokenizer.Encode(text);
  MINI_LLAMA_ASSERT_EQ(ids, std::vector<int>({0, 4, 6, 1}));
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(ids), text);
  return true;
}

bool RejectBadMetadata() {
  MINI_LLAMA_ASSERT_THROWS_WITH(LoadTokenizer(7, "h i"), std::runtime_error,
                                "eos_token_id");
  MINI_LLAMA_ASSERT_THROWS_WITH(LoadTokenizer(1, "hi"), std::runtime_error,
                                "merge rule");
  return true;
}

struct GgufTokenizerTests {
  GgufTokenizerTests() {
    RegistryTest("gguf_tokenizer_after_unmap", EncodeAfterUnmap);
    RegistryTest("gguf_tokenizer_invalid_metadata", RejectBadMetadata);
  }
} gguf_tokenizer_tests;

}  // namespace
