#include "test_main.h"
#include "test_names.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
bool LoadBpeFixture(BpeTokenizer &tokenizer) {
  namespace fs = std::filesystem;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const auto dir = fs::temp_directory_path() / ("mini_llama_bpe_" + std::to_string(stamp));
  MINI_LLAMA_ASSERT_TRUE(fs::create_directory(dir));

  const auto vocab = dir / "vocab.json";
  const auto merges = dir / "merges.txt";
  const auto special = dir / "special_tokens.json";
  std::ofstream(vocab) << R"({
    "h": 0, "e": 1, "l": 2, "o": 3,
    "he": 4, "hel": 5, "hell": 6, "hello": 7,
    "<|im_start|>": 8, "<unk>": 9, "<bos>": 10, "<eos>": 11
  })";
  std::ofstream(merges) << "h e\nhe l\nhel l\nhell o\n";
  std::ofstream(special) << R"({"bos_id": 10, "eos_id": 11, "unk_id": 9})";

  const bool loaded = tokenizer.Load(vocab.string(), merges.string(), special.string());
  fs::remove_all(dir);
  return loaded;
}

bool TestBpeEncodeDecodeAndSpecialToken() {
  BpeTokenizer tokenizer;
  MINI_LLAMA_ASSERT_TRUE(LoadBpeFixture(tokenizer));
  MINI_LLAMA_ASSERT_EQ(tokenizer.bos_id(), 10);
  MINI_LLAMA_ASSERT_EQ(tokenizer.eos_id(), 11);
  MINI_LLAMA_ASSERT_EQ(tokenizer.unk_id(), 9);

  const auto hello = tokenizer.Encode("hello");
  MINI_LLAMA_ASSERT_EQ(hello, std::vector<int>{7});
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(hello), "hello");

  const auto start = tokenizer.Encode("<|im_start|>");
  MINI_LLAMA_ASSERT_EQ(start, std::vector<int>{8});
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(start), "<|im_start|>");
  return true;
}

bool TestBpeMixedSpecialTokens() {
  BpeTokenizer tokenizer;
  MINI_LLAMA_ASSERT_TRUE(LoadBpeFixture(tokenizer));
  const std::string text = "hello<|im_start|><|im_start|>hello";
  const std::vector<int> expected{7, 8, 8, 7};
  const auto ids = tokenizer.Encode(text);
  MINI_LLAMA_ASSERT_EQ(ids, expected);
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(ids), text);
  return true;
}

struct BpeTokenizerTests {
  BpeTokenizerTests() {
    RegistryTest("bpe_encode_decode_and_special_token", TestBpeEncodeDecodeAndSpecialToken);
    RegistryTest("bpe_mixed_special_tokens", TestBpeMixedSpecialTokens);
  }
} bpe_tokenizer_tests;
}
