#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace mini_llama {

// A read-only JSON value. Strings and keys outlive the input buffer.
class Json {
 public:
  using Array = std::vector<Json>;
  using Object = std::map<std::string, Json, std::less<>>;

  static Json parse(std::string_view text);
  static Json parse_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      throw std::runtime_error("failed to open JSON: " + path);
    }
    const auto size = in.tellg();
    if (size < 0) {
      throw std::runtime_error("failed to size JSON: " + path);
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    if (!in.seekg(0).read(text.data(), size)) {
      throw std::runtime_error("failed to read JSON: " + path);
    }
    return parse(text);
  }

  bool is_array() const { return std::holds_alternative<Array>(data_); }
  bool is_object() const { return std::holds_alternative<Object>(data_); }
  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
  const Object& items() const { return require<Object>("object"); }
  auto begin() const { return require<Array>("array").begin(); }
  auto end() const { return require<Array>("array").end(); }
  std::size_t size() const {
    if (is_array()) {
      return std::get<Array>(data_).size();
    }
    if (is_object()) {
      return items().size();
    }
    return is_null() ? 0 : 1;
  }

  bool contains(std::string_view key) const {
    return is_object() && items().find(key) != items().end();
  }

  const Json& at(std::string_view key) const {
    const auto& object = items();
    const auto it = object.find(key);
    if (it == object.end()) {
      throw std::runtime_error("missing JSON key: " + std::string(key));
    }
    return it->second;
  }

  const Json& at(std::size_t index) const {
    return require<Array>("array").at(index);
  }

  template <class T>
  T get() const {
    T out{};
    get_to(out);
    return out;
  }

  template <class T>
  T value(std::string_view key, const T& fallback) const {
    const auto& object = items();
    const auto it = object.find(key);
    return it == object.end() ? fallback : it->second.get<T>();
  }

  void get_to(std::string& out) const { out = require<std::string>("string"); }
  void get_to(bool& out) const { out = require<bool>("boolean"); }

  template <class T>
  void get_to(std::vector<T>& out) const {
    const auto& array = require<Array>("array");
    std::vector<T> values;
    values.reserve(array.size());
    for (const auto& element : array) {
      values.push_back(element.get<T>());
    }
    out = std::move(values);
  }

  template <class T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
  void get_to(T& out) const {
    if (const auto* n = std::get_if<std::uint64_t>(&data_)) {
      if constexpr (std::is_integral_v<T>) {
        if (*n > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) {
          throw std::runtime_error("JSON integer out of range");
        }
      }
      out = static_cast<T>(*n);
      return;
    }
    // Only numbers with a minus sign are stored as signed integers.
    if (const auto* n = std::get_if<std::int64_t>(&data_)) {
      if constexpr (std::is_integral_v<T>) {
        if (*n < static_cast<std::int64_t>(std::numeric_limits<T>::min())) {
          throw std::runtime_error("JSON integer out of range");
        }
      }
      out = static_cast<T>(*n);
      return;
    }
    if constexpr (std::is_floating_point_v<T>) {
      const auto number = require<double>("number");
      if (std::abs(number) > std::numeric_limits<T>::max()) {
        throw std::runtime_error("JSON number out of range");
      }
      out = static_cast<T>(number);
      return;
    }
    throw std::runtime_error("expected JSON integer");
  }

 private:
  class Parser;
  std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t, double,
               std::string, Array, Object>
      data_;

  template <class T>
  explicit Json(T value) : data_(std::move(value)) {}

  template <class T>
  const T& require(const char* type) const {
    if (const auto* p = std::get_if<T>(&data_)) {
      return *p;
    }
    throw std::runtime_error(std::string("expected JSON ") + type);
  }
};

class Json::Parser {
 public:
  explicit Parser(std::string_view text) : text_(text) {}

  Json document() {
    Json root = read(0);
    skip_space();
    if (pos_ != text_.size()) {
      fail("trailing input");
    }
    return root;
  }

 private:
  std::string_view text_;
  std::size_t pos_ = 0;

  [[noreturn]] void fail(const char* reason) const {
    throw std::runtime_error("JSON byte " + std::to_string(pos_) + ": " +
                             reason);
  }

  char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
  bool take(char c) {
    if (peek() != c) {
      return false;
    }
    ++pos_;
    return true;
  }

  void skip_space() {
    while (peek() == ' ' || peek() == '\t' || peek() == '\n' ||
           peek() == '\r') {
      ++pos_;
    }
  }

  Json read(unsigned depth) {
    if (depth > 128) {
      fail("nesting limit exceeded");
    }
    skip_space();
    if (take('{')) {
      Object object;
      skip_space();
      if (take('}')) {
        return Json(std::move(object));
      }
      do {
        skip_space();
        auto key = string();
        skip_space();
        if (!take(':')) {
          fail("expected ':'");
        }
        if (!object.emplace(std::move(key), read(depth + 1)).second) {
          fail("duplicate object key");
        }
        skip_space();
      } while (take(','));
      if (!take('}')) {
        fail("expected '}'");
      }
      return Json(std::move(object));
    }
    if (take('[')) {
      Array array;
      skip_space();
      if (take(']')) {
        return Json(std::move(array));
      }
      do {
        array.push_back(read(depth + 1));
        skip_space();
      } while (take(','));
      if (!take(']')) {
        fail("expected ']'");
      }
      return Json(std::move(array));
    }
    if (peek() == '"') {
      return Json(string());
    }
    if (text_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return Json(true);
    }
    if (text_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return Json(false);
    }
    if (text_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return Json(nullptr);
    }
    return number();
  }

  void digits() {
    const auto start = pos_;
    while (peek() >= '0' && peek() <= '9') {
      ++pos_;
    }
    if (pos_ == start) {
      fail("expected digit");
    }
  }

  template <class T>
  Json convert(std::size_t start) {
    T n{};
    const auto* end = text_.data() + pos_;
    const auto result = std::from_chars(text_.data() + start, end, n);
    if (result.ec != std::errc{} || result.ptr != end) {
      fail("number out of range");
    }
    return Json(n);
  }

  Json number() {
    const auto start = pos_;
    const bool negative = take('-');
    if (!take('0')) {
      digits();
    }
    const bool fraction = take('.');
    if (fraction) {
      digits();
    }
    const bool exponent = take('e') || take('E');
    if (exponent) {
      if (!take('+')) {
        take('-');
      }
      digits();
    }
    if (fraction || exponent) {
      return convert<double>(start);
    }
    return negative ? convert<std::int64_t>(start)
                    : convert<std::uint64_t>(start);
  }

  unsigned hex4() {
    unsigned n = 0;
    if (text_.size() - pos_ < 4) {
      fail("short Unicode escape");
    }
    const auto* first = text_.data() + pos_;
    if (std::from_chars(first, first + 4, n, 16).ptr != first + 4) {
      fail("invalid Unicode escape");
    }
    pos_ += 4;
    return n;
  }

  void unicode(std::string& out) {
    unsigned cp = hex4();
    if (cp >= 0xd800 && cp <= 0xdbff) {
      if (!take('\\') || !take('u')) {
        fail("missing low surrogate");
      }
      const unsigned low = hex4();
      if (low < 0xdc00 || low > 0xdfff) {
        fail("invalid low surrogate");
      }
      cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
      fail("unexpected low surrogate");
    }
    if (cp < 0x80) {
      out += static_cast<char>(cp);
      return;
    }
    const int count = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
    const unsigned lead = count == 1 ? 0xc0 : count == 2 ? 0xe0 : 0xf0;
    out += static_cast<char>(lead | (cp >> (6 * count)));
    for (int i = count - 1; i >= 0; --i) {
      out += static_cast<char>(0x80 | ((cp >> (6 * i)) & 0x3f));
    }
  }

  void utf8(unsigned char lead, std::string& out) {
    if (lead < 0xc2 || lead > 0xf4) {
      fail("invalid UTF-8 lead byte");
    }
    const int count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    const auto second = static_cast<unsigned char>(peek());
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) {
      fail("invalid UTF-8 code point");
    }
    out += static_cast<char>(lead);
    for (int i = 0; i < count; ++i) {
      if ((peek() & 0xc0) != 0x80) {
        fail("invalid UTF-8 continuation");
      }
      out += text_[pos_++];
    }
  }

  std::string string() {
    if (!take('"')) {
      fail("expected string");
    }
    std::string out;
    while (pos_ < text_.size()) {
      const unsigned char c = text_[pos_++];
      if (c == '"') {
        return out;
      }
      if (c < 0x20) {
        fail("control character in string");
      }
      if (c >= 0x80) {
        utf8(c, out);
      } else if (c != '\\') {
        out += static_cast<char>(c);
      } else if (take('u')) {
        unicode(out);
      } else {
        constexpr std::string_view escapes = "\"\\/bfnrt";
        constexpr std::string_view decoded = "\"\\/\b\f\n\r\t";
        const auto i = escapes.find(peek());
        if (i == escapes.npos) {
          fail("invalid escape");
        }
        ++pos_;
        out += decoded[i];
      }
    }
    fail("unterminated string");
  }
};

inline Json Json::parse(std::string_view text) {
  return Parser(text).document();
}

}  // namespace mini_llama
