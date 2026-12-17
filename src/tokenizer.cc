#include "../include/mini-llama/tokenizer.h"
#include <cstddef>

namespace mini_llama {
std::vector<int> AsciiTokenizer::Encode(std::string &text) {
  std::vector<int> tokens;
  tokens.push_back(bos_id());
  for (unsigned char c : text) {
    int id = static_cast<int>(c);
    if (id >= kVocabSize) {
      tokens.push_back(unk_id());
    } else {
      tokens.push_back(id);
    }
  }
  return tokens;
}

std::string AsciiTokenizer::DecodeToken(int token) const {
  if (token == bos_id()) {
    return "<bos>";
  } else if (token == eos_id()) {
    return "<eos>";
  } else if (token == unk_id()) {
    return "<unk>";
  } else if (token >= kVocabSize) {
    return "<unk>";
  } else if (token <= 31 || token >= 127) {
    // Control characters: represent as empty
    return "";
  }
  return std::string(1, static_cast<char>(token));
}

std::string AsciiTokenizer::Decode(std::vector<int> &tokens) const {
  std::string text;
  for (int token : tokens) {
    text += DecodeToken(token);
  }
  return text;
}

std::vector<int> BpeTokenizer::Encode(std::string &text) {
  std::vector<int> tokens;
  tokens.push_back(bos_id());
  for (unsigned char c : text) {
    int id = static_cast<int>(c);
    if (id >= kVocabSize) {
      tokens.push_back(unk_id());
    } else {
      tokens.push_back(id);
    }
  }
  return tokens;
}

std::string BpeTokenizer::DecodeToken(int token) const {
  if (token == bos_id()) {
    return "<bos>";
  } else if (token == eos_id()) {
    return "<eos>";
  } else if (token == unk_id()) {
    return "<unk>";
  } else if (token >= kVocabSize) {
    return "<unk>";
  } else if (token <= 31 || token >= 127) {
    // Control characters: represent as empty
    return "";
  }
  return std::string(1, static_cast<char>(token));
}

std::string BpeTokenizer::Decode(std::vector<int> &tokens) const {
  std::string text;
  for (int token : tokens) {
    text += DecodeToken(token);
  }
  return text;
}

} // namespace mini_llama