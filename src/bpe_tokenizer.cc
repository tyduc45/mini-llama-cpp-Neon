#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../include/mini-llama/tokenizer.h"

namespace mini_llama {

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------

static std::string CodepointToUtf8(char32_t cp) {
  std::string result;
  if (cp <= 0x7F) {
    result += static_cast<char>(cp);
  } else if (cp <= 0x7FF) {
    result += static_cast<char>(0xC0 | (cp >> 6));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp <= 0xFFFF) {
    result += static_cast<char>(0xE0 | (cp >> 12));
    result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    result += static_cast<char>(0xF0 | (cp >> 18));
    result += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return result;
}

// Extract next UTF-8 codepoint as a string; return empty if invalid
static std::string NextUtf8Codepoint(const std::string& s, size_t& pos) {
  if (pos >= s.size()) {
    return "";
  }
  unsigned char first = s[pos];
  size_t len = 1;
  if ((first & 0x80) == 0) {
    len = 1;
  } else if ((first & 0xE0) == 0xC0) {
    len = 2;
  } else if ((first & 0xF0) == 0xE0) {
    len = 3;
  } else if ((first & 0xF8) == 0xF0) {
    len = 4;
  } else {
    // Invalid UTF-8, skip one byte
    ++pos;
    return "";
  }
  if (pos + len > s.size()) {
    ++pos;
    return "";
  }
  std::string result = s.substr(pos, len);
  pos += len;
  return result;
}

// ---------------------------------------------------------------------------
// Simple JSON number parser helper
// ---------------------------------------------------------------------------

static bool ParseJsonInt(const std::string& s, size_t& pos, int& out) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
    ++pos;
  }
  if (pos >= s.size()) {
    return false;
  }
  size_t start = pos;
  if (s[pos] == '-') {
    ++pos;
  }
  while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
    ++pos;
  }
  if (start == pos) {
    return false;
  }
  try {
    out = std::stoi(s.substr(start, pos - start));
    return true;
  } catch (...) {
    return false;
  }
}

static bool ParseJsonString(const std::string& s, size_t& pos,
                            std::string& out) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
    ++pos;
  }
  if (pos >= s.size() || s[pos] != '"') {
    return false;
  }
  ++pos;  // skip opening quote
  out.clear();
  while (pos < s.size() && s[pos] != '"') {
    if (s[pos] == '\\' && pos + 1 < s.size()) {
      char esc = s[pos + 1];
      switch (esc) {
        case '"':
          out += '"';
          break;
        case '\\':
          out += '\\';
          break;
        case '/':
          out += '/';
          break;
        case 'b':
          out += '\b';
          break;
        case 'f':
          out += '\f';
          break;
        case 'n':
          out += '\n';
          break;
        case 'r':
          out += '\r';
          break;
        case 't':
          out += '\t';
          break;
        case 'u': {
          if (pos + 5 < s.size()) {
            std::string hex = s.substr(pos + 2, 4);
            try {
              char32_t cp = static_cast<char32_t>(std::stoul(hex, nullptr, 16));
              out += CodepointToUtf8(cp);
            } catch (...) {
              out += '?';
            }
            pos += 4;
          }
          break;
        }
        default:
          out += esc;
          break;
      }
      pos += 2;
    } else {
      out += s[pos];
      ++pos;
    }
  }
  if (pos < s.size() && s[pos] == '"') {
    ++pos;
  }
  return true;
}

static bool LoadJsonMap(const std::string& path,
                        std::unordered_map<std::string, int>& result) {
  std::ifstream file(path);
  if (!file.is_open()) {
    return false;
  }
  std::stringstream buffer;
  buffer << file.rdbuf();
  std::string content = buffer.str();
  size_t pos = 0;
  auto skip_space = [&]() {
    while (pos < content.size() &&
           std::isspace(static_cast<unsigned char>(content[pos]))) {
      ++pos;
    }
  };
  skip_space();
  if (pos >= content.size() || content[pos] != '{') {
    return false;
  }
  ++pos;
  skip_space();
  result.clear();
  while (pos < content.size() && content[pos] != '}') {
    std::string key;
    int value;
    if (!ParseJsonString(content, pos, key)) {
      return false;
    }
    skip_space();
    if (pos >= content.size() || content[pos] != ':') {
      return false;
    }
    ++pos;
    if (!ParseJsonInt(content, pos, value)) {
      return false;
    }
    result[key] = value;
    skip_space();
    if (pos < content.size() && content[pos] == ',') {
      ++pos;
      skip_space();
    } else {
      break;
    }
  }
  return pos < content.size() && content[pos] == '}';
}

bool BpeTokenizer::Load(const std::string& vocab_path,
                        const std::string& merges_path,
                        const std::string& special_path) {
  if (!LoadJsonMap(vocab_path, vocab_) || vocab_.empty()) {
    return false;
  }

  std::ifstream file(merges_path);
  if (!file.is_open()) {
    return false;
  }
  std::string line;
  int rank = 0;
  while (std::getline(file, line)) {
    if (line.compare(0, 9, "#version:") == 0) {
      continue;
    }
    std::stringstream ss(line);
    std::string a, b;
    if (ss >> a >> b) {
      merge_ranks_[{a, b}] = rank++;
    }
  }
  if (file.bad()) {
    return false;
  }

  std::unordered_map<std::string, int> special;
  if (!LoadJsonMap(special_path, special)) {
    return false;
  }
  auto get_id = [&](const std::string& key) {
    auto it = special.find(key);
    return it == special.end() ? -1 : it->second;
  };
  bos_id_ = get_id("bos_id");
  eos_id_ = get_id("eos_id");
  unk_id_ = get_id("unk_id");

  return InitVocabulary();
}

bool BpeTokenizer::InitVocabulary() {
  int max_id = 0;
  for (const auto& [token, id] : vocab_) {
    if (id < 0 || id == std::numeric_limits<int>::max()) {
      return false;
    }
    max_id = std::max(max_id, id);
    if (token.size() >= 4 && token.compare(0, 2, "<|") == 0 &&
        token.compare(token.size() - 2, 2, "|>") == 0) {
      special_tokens_.emplace_back(token, id);
    }
  }

  id_to_token_.resize(max_id + 1);
  for (const auto& [token, id] : vocab_) {
    id_to_token_[id] = token;
  }
  std::sort(special_tokens_.begin(), special_tokens_.end(),
            [](const auto& a, const auto& b) {
              return a.first.size() > b.first.size();
            });

  // GPT-2 字节映射保留可见字符，其余字节依次映射到 U+0100 起的码点。
  b2u_.resize(256);
  char32_t next = 0x100;
  for (int byte = 0; byte < 256; ++byte) {
    const bool keep = (byte >= '!' && byte <= '~') ||
                      (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
    const char32_t cp = keep ? static_cast<char32_t>(byte) : next++;
    b2u_[byte] = CodepointToUtf8(cp);
    u2b_.emplace(b2u_[byte], static_cast<uint8_t>(byte));
  }
  return true;
}

std::vector<int> BpeTokenizer::Encode(const std::string& text) const {
  if (text.empty()) {
    return {};
  }
  std::vector<int> result;
  // split text with special keys
  std::size_t pos = 0;
  while (pos < text.size()) {
    bool matched = false;
    for (const auto& st : special_tokens_) {
      const std::string& str = st.first;
      if (pos + str.size() <= text.size() &&
          std::memcmp(text.data() + pos, str.data(), str.size()) == 0) {
        result.push_back(st.second);
        pos += str.size();
        matched = true;
        break;
      }
    }
    if (matched) {
      continue;
    }
    // find right endpoint
    std::size_t end = text.size();
    for (const auto& st : special_tokens_) {
      const std::string& str = st.first;
      std::size_t p = text.find(str, pos);
      if (p != std::string::npos && p < end) {
        end = p;
      }
    }
    std::string segment = text.substr(pos, end - pos);
    pos = end;
    // 1. Convert text to initial word pieces (byte -> unicode mapping)
    std::vector<std::string> word;
    for (unsigned char c : segment) {
      if (c >= b2u_.size()) {
        std::cerr << "ERROR: byte " << static_cast<int>(c) << " >= b2u_ size "
                  << b2u_.size() << "\n";
        return {};
      }
      word.push_back(b2u_[c]);
    }
    // find the best way to split input
    while (word.size() > 1) {
      int best_rank = std::numeric_limits<int>::max();
      std::size_t best_idx = word.size();
      for (std::size_t i = 0; i + 1 < word.size(); i++) {
        auto it = merge_ranks_.find({word[i], word[i + 1]});
        if (it != merge_ranks_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_idx = i;
        }
      }
      if (best_idx >= word.size()) {
        break;  // no more merges possible
      }
      // split
      word[best_idx] += word[best_idx + 1];
      word.erase(word.begin() + best_idx + 1);
    }
    // transfer encode result
    // 3. Map to token IDs
    for (const auto& w : word) {
      auto it = vocab_.find(w);
      if (it != vocab_.end()) {
        result.push_back(it->second);
      } else {
        result.push_back(unk_id_);
      }
    }
  }
  return result;
}

std::string BpeTokenizer::DecodeToken(int token) const {
  if (token >= 0 && token < static_cast<int>(id_to_token_.size())) {
    return id_to_token_[token];
  }
  return "";
}

std::string BpeTokenizer::Decode(const std::vector<int>& tokens) const {
  // 1. Concatenate token strings
  std::string text;
  for (int id : tokens) {
    if (id >= 0 && id < static_cast<int>(id_to_token_.size())) {
      text += id_to_token_[id];
    }
  }

  // 2. Convert unicode chars back to bytes
  std::string result;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t start = pos;
    std::string cp = NextUtf8Codepoint(text, pos);
    if (cp.empty()) {
      // Invalid UTF-8, skip
      if (pos == start) {
        ++pos;
      }
      continue;
    }
    auto it = u2b_.find(cp);
    if (it != u2b_.end()) {
      result += static_cast<char>(it->second);
    } else {
      // Not a byte token; pass through as-is (shouldn't happen for standard
      // BPE)
      result += cp;
    }
  }

  return result;
}
}  // namespace mini_llama
