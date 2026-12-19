#include "test_main.h"
#include "test_names.h"

#include <string>
#include <vector>

namespace {
bool EncodeEmpty() {
  AsciiTokenizer tokenizer;
  std::string text;
  const std::vector<int> expected{tokenizer.bos_id()};
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(text), expected);
  return true;
}

bool EncodeAscii() {
  AsciiTokenizer tokenizer;
  std::string text = "Hi, 42!\n";
  const std::vector<int> expected{tokenizer.bos_id(), 'H', 'i', ',', ' ', '4', '2', '!', '\n'};
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(text), expected);
  MINI_LLAMA_ASSERT_EQ(text, "Hi, 42!\n");
  return true;
}

bool EncodeEmbeddedNull() {
  AsciiTokenizer tokenizer;
  std::string text("A\0B", 3);
  const std::vector<int> expected{tokenizer.bos_id(), 'A', 0, 'B'};
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(text), expected);
  return true;
}

bool EncodeAllBytes() {
  AsciiTokenizer tokenizer;
  std::string text;
  for (int byte = 0; byte < 256; ++byte) {
    text.push_back(static_cast<char>(byte));
  }

  const auto tokens = tokenizer.Encode(text);
  MINI_LLAMA_ASSERT_EQ(tokens.size(), 1 + 256);
  MINI_LLAMA_ASSERT_EQ(tokens.front(), tokenizer.bos_id());
  for (int byte = 0; byte < 256; ++byte) {
    const int expected = byte < 128 ? byte : tokenizer.unk_id();
    if (tokens[1 + byte] != expected) {
      MINI_LLAMA_ASSERT_FAIL("byte " << byte << " expected " << expected
                                    << ", got " << tokens[1 + byte]);
    }
  }
  return true;
}

bool EncodeMixedUtf8() {
  AsciiTokenizer tokenizer;
  std::string text = "A中B";
  const int unk = tokenizer.unk_id();
  const std::vector<int> expected{tokenizer.bos_id(), 'A', unk, unk, unk, 'B'};
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(text), expected);
  return true;
}

bool EncodeRepeatedCalls() {
  AsciiTokenizer tokenizer;
  std::string first = "aa";
  std::string second = "b";
  const std::vector<int> expected_first{tokenizer.bos_id(), 'a', 'a'};
  const std::vector<int> expected_second{tokenizer.bos_id(), 'b'};
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(first), expected_first);
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(second), expected_second);
  MINI_LLAMA_ASSERT_EQ(tokenizer.Encode(first), expected_first);
  return true;
}

struct TokenizerTests {
  TokenizerTests() {
    RegistryTest("ascii_encode_empty", EncodeEmpty);
    RegistryTest("ascii_encode_ascii", EncodeAscii);
    RegistryTest("ascii_encode_embedded_null", EncodeEmbeddedNull);
    RegistryTest("ascii_encode_all_bytes", EncodeAllBytes);
    RegistryTest("ascii_encode_mixed_utf8", EncodeMixedUtf8);
    RegistryTest("ascii_encode_repeated_calls", EncodeRepeatedCalls);
  }
} tokenizer_tests;
}
