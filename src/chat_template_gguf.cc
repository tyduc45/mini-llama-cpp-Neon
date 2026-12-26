// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "../include/mini-llama/prompt_builder.h"

#include <cstdint>
#include <fstream>
#include <string>

namespace mini_llama {
namespace {

// GGUF v2/v3 的小端元数据。只读模板相关字符串，跳过词表等无关字段。
constexpr std::uint32_t kString = 8;
constexpr std::uint32_t kArray = 9;
constexpr std::uint64_t kMaxStringBytes = 16 * 1024 * 1024;

template <class T> bool Read(std::istream &in, T &value) {
  return static_cast<bool>(
      in.read(reinterpret_cast<char *>(&value), sizeof(value)));
}

bool ReadString(std::istream &in, std::string &out) {
  std::uint64_t length;
  if (!Read(in, length) || length > kMaxStringBytes)
    return false;
  out.resize(length);
  return static_cast<bool>(in.read(out.data(), length));
}

bool Skip(std::istream &in, std::uint32_t type, std::uint64_t count = 1,
          int depth = 0) {
  // 类型编号依次对应 u8/i8/u16/i16/u32/i32/f32/bool/string/array/u64/i64/f64。
  constexpr int widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
  if (type > 12 || count > 10000000 || depth > 16)
    return false;
  if (widths[type])
    return static_cast<bool>(in.seekg(count * widths[type], std::ios::cur));
  for (std::uint64_t i = 0; i < count; ++i) {
    std::uint64_t length;
    if (type == kString) {
      if (!Read(in, length) || length > kMaxStringBytes ||
          !in.seekg(length, std::ios::cur))
        return false;
    } else {
      std::uint32_t element;
      if (!Read(in, element) || !Read(in, length) ||
          !Skip(in, element, length, depth + 1))
        return false;
    }
  }
  return true;
}
} // namespace

std::string LoadChatTemplateFromGguf(const std::string &gguf_path) {
  std::ifstream in(gguf_path, std::ios::binary);
  std::uint32_t magic, version;
  std::uint64_t tensors, entries;
  if (!Read(in, magic) || magic != 0x46554747 || !Read(in, version) ||
      (version != 2 && version != 3) || !Read(in, tensors) ||
      !Read(in, entries) || entries > 1000000)
    return {};

  std::string key, architecture;
  for (std::uint64_t i = 0; i < entries; ++i) {
    std::uint32_t type;
    if (!ReadString(in, key) || !Read(in, type))
      return {};
    if (type == kString && key == "tokenizer.chat_template") {
      std::string text;
      if (!ReadString(in, text))
        return {};
      return text;
    }
    if (type == kString && key == "general.architecture") {
      if (!ReadString(in, architecture))
        return {};
    } else if (!Skip(in, type)) {
      return {};
    }
  }
  return architecture == "qwen2" ? "qwen2" : "";
}
} // namespace mini_llama
