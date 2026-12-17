#ifndef MINI_LLAMA_TOKENIZER_H_
#define MINI_LLAMA_TOKENIZER_H_

#include <string>

#include "./tensor.h"

namespace mini_llama {
class ITokenizer {
public:
  ~ITokenizer();
  virtual std::vector<int> Encode(std::string &text) = 0;
  virtual std::string DecodeToken(int token) const = 0;
  virtual std::string Decode(std::vector<int> &tokens) const = 0;

  virtual int vocab_size() const = 0;
  virtual int bos_id() const = 0;
  virtual int eos_id() const = 0;
  virtual int unk_id() const = 0;
};

class AsciiTokenizer : public ITokenizer {
public:
  static constexpr int kVocabSize = 128;
  std::vector<int> Encode(std::string &text) override;
  std::string DecodeToken(int token) const override;
  std::string Decode(std::vector<int> &tokens) const override;

  int vocab_size() const override { return kVocabSize; }
  int bos_id() const override { return 0; }
  int eos_id() const override { return 1; }
  int unk_id() const override { return 2; }
};
class BpeTokenizer : public ITokenizer {
  static constexpr int kVocabSize = 128;
  std::vector<int> Encode(std::string &text) override;
  std::string DecodeToken(int token) const override;
  std::string Decode(std::vector<int> &tokens) const override;

  int vocab_size() const override { return kVocabSize; }
  int bos_id() const override { return 0; }
  int eos_id() const override { return 1; }
  int unk_id() const override { return 2; }
};
class JsonVocabTokenizer : public ITokenizer {};
class GgufTokenizer : public ITokenizer {};
} // namespace mini_llama

#endif