#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace mini_llama {

namespace detail {

// 解析器只处理命令行结构，具体类型负责转换、校验和写回。
struct ArgumentBase {
  virtual ~ArgumentBase() = default;
  virtual void read(std::string_view text) = 0;
  virtual void commit() = 0;

  std::string name;
  std::string alias;
  std::string description;
  std::string choices_text;
  bool positional = false;
  bool mandatory = false;
  bool flag = false;
  bool seen = false;
};

}  // namespace detail

template <class T>
class Argument : public detail::ArgumentBase {
 public:
  explicit Argument(T& target) : target_(target), initial_(target) {}

  Argument& required() {
    mandatory = true;
    return *this;
  }

  Argument& default_value(T value) {
    initial_ = std::move(value);
    return *this;
  }

  Argument& help(std::string text) {
    description = std::move(text);
    return *this;
  }

  Argument& min(T value) {
    lower_ = value;
    return *this;
  }

  Argument& max(T value) {
    upper_ = value;
    return *this;
  }

  Argument& range(T lo, T hi) {
    if (lo > hi) {
      throw std::invalid_argument("invalid range for " + name);
    }
    return min(lo).max(hi);
  }

  Argument& choices(std::initializer_list<T> values) {
    choices_ = values;
    std::ostringstream text;
    const char* separator = "";
    for (const auto& value : values) {
      text << separator << value;
      separator = "|";
    }
    choices_text = text.str();
    return *this;
  }

  Argument& store_true() {
    static_assert(std::is_same_v<T, bool>, "store_true requires a bool");
    flag = true;
    return *this;
  }

 private:
  T convert(std::string_view text) const {
    if constexpr (std::is_same_v<T, std::string>) {
      return std::string(text);
    } else if constexpr (std::is_same_v<T, bool>) {
      if (flag || text == "true") {
        return true;
      }
      if (text == "false") {
        return false;
      }
    } else {
      T value{};
      const auto end = text.data() + text.size();
      const auto [ptr, ec] = std::from_chars(text.data(), end, value);
      if (ec == std::errc{} && ptr == end && std::isfinite(value)) {
        return value;
      }
    }
    throw std::invalid_argument("invalid value for " + name + ": " +
                                std::string(text));
  }

  void read(std::string_view text) override {
    if (text.empty() && !flag) {
      throw std::invalid_argument("missing value for " + name);
    }
    const T value = convert(text);
    if ((lower_ && value < *lower_) || (upper_ && value > *upper_)) {
      throw std::invalid_argument("value out of range for " + name + ": " +
                                  std::string(text));
    }
    if (!choices_.empty() &&
        std::find(choices_.begin(), choices_.end(), value) == choices_.end()) {
      throw std::invalid_argument(name + " expects " + choices_text);
    }
    parsed_ = value;
    seen = true;
  }

  void commit() override { target_ = seen ? parsed_ : initial_; }

  T& target_;
  T initial_;
  T parsed_{};
  std::optional<T> lower_, upper_;
  std::vector<T> choices_;
};

class ArgumentParser {
 public:
  explicit ArgumentParser(std::string name, std::string description = "")
      : name_(std::move(name)), description_(std::move(description)) {}

  template <class T>
  Argument<T>& add_argument(std::string name, T& target) {
    return bind(std::move(name), {}, target, false);
  }

  template <class T>
  Argument<T>& add_argument(std::string alias, std::string name, T& target) {
    return bind(std::move(name), std::move(alias), target, false);
  }

  template <class T>
  Argument<T>& add_positional(std::string name, T& target) {
    return bind(std::move(name), {}, target, true);
  }

  ArgumentParser& add_subcommand(std::string name,
                                 std::string description = "");

  // 绑定的变量需要存活到解析结束。打印帮助时返回 false，不写入任何变量。
  bool parse_args(int argc, const char* const argv[],
                  std::ostream& out = std::cout);
  void print_help(std::ostream& out = std::cout) const;
  const std::string& command() const { return command_; }

 private:
  template <class T>
  Argument<T>& bind(std::string name, std::string alias, T& target,
                    bool positional) {
    check_name(name, positional);
    if (!alias.empty()) {
      check_name(alias, false);
      if (alias == name) {
        throw std::invalid_argument("duplicate option " + name);
      }
    }
    auto arg = std::make_unique<Argument<T>>(target);
    arg->name = std::move(name);
    arg->alias = std::move(alias);
    arg->positional = positional;
    arg->mandatory = positional;
    auto& result = *arg;
    args_.push_back(std::move(arg));
    return result;
  }

  void check_name(const std::string& name, bool positional) const;
  detail::ArgumentBase* find(std::string_view name) const;
  std::string name_, description_, command_, prefix_;
  std::vector<std::unique_ptr<detail::ArgumentBase>> args_;
  std::vector<std::unique_ptr<ArgumentParser>> commands_;
};

}  // namespace mini_llama
