#ifndef MINI_LLAMA_TOKENIZER_H_
#define MINI_LLAMA_TOKENIZER_H_

#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "./tensor.h"

namespace mini_llama {
class ITokenizer {
public:
  ~ITokenizer() = default;
  virtual std::vector<int> Encode(const std::string &text) const = 0;
  virtual std::string DecodeToken(int token) const = 0;
  virtual std::string Decode(const std::vector<int> &tokens) const = 0;

  virtual int vocab_size() const = 0;
  virtual int bos_id() const = 0;
  virtual int eos_id() const = 0;
  virtual int unk_id() const = 0;
};

class AsciiTokenizer : public ITokenizer {
public:
  static constexpr int kVocabSize = 128;
  std::vector<int> Encode(const std::string &text) const override;
  std::string DecodeToken(int token) const override;
  std::string Decode(const std::vector<int> &tokens) const override;

  int vocab_size() const override { return kVocabSize; }
  int bos_id() const override { return 0; }
  int eos_id() const override { return 1; }
  int unk_id() const override { return 2; }
};

struct GgufContent;

class BpeTokenizer : public ITokenizer {
public:
  static BpeTokenizer FromGguf(const GgufContent& file);

  bool Load(const std::string &vocab_path, const std::string &merges_path,
            const std::string &special_path);

  std::vector<int> Encode(const std::string &text) const override;

  std::string DecodeToken(int token) const override;

  std::string Decode(const std::vector<int> &tokens) const override;

  int vocab_size() const override {
    return static_cast<int>(id_to_token_.size());
  }

  int bos_id() const override { return bos_id_; }
  int eos_id() const override { return eos_id_; }
  int unk_id() const override { return unk_id_; }

private:
  bool InitVocabulary();
  using TokenPair = std::pair<std::string, std::string>;

  // Vocabulary
  std::unordered_map<std::string, int> vocab_;
  std::vector<std::string> id_to_token_;

  // Merge Rules
  std::map<TokenPair, int> merge_ranks_;

  // Byte <-> Unicode
  std::vector<std::string> b2u_;
  std::unordered_map<std::string, uint8_t> u2b_;

  // Special Tokens
  std::vector<std::pair<std::string, int>> special_tokens_;

  int bos_id_ = -1;
  int eos_id_ = -1;
  int unk_id_ = -1;
};
class JsonVocabTokenizer : public ITokenizer {};
class GgufTokenizer : public ITokenizer {};
} // namespace mini_llama

#endif