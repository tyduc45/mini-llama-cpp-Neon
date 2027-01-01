#ifndef SRC_GGUF_METADATA_H_
#define SRC_GGUF_METADATA_H_

#include <stdexcept>
#include <string>
#include <string_view>

#include "../include/mini-llama/gguf.h"

namespace mini_llama {

inline const GgufValue* FindMetadata(const GgufContent& file,
                                     std::string_view key) {
  for (const auto& kv : file.metadata) {
    if (kv.key.View() == key) {
      return &kv.value;
    }
  }
  return nullptr;
}

template <class T>
const T& Metadata(const GgufContent& file, const std::string& key) {
  const auto* value = FindMetadata(file, key);
  if (!value) {
    throw std::runtime_error("missing GGUF metadata " + key);
  }
  const auto* result = std::get_if<T>(value);
  if (!result) {
    throw std::runtime_error("wrong GGUF metadata type for " + key);
  }
  return *result;
}

}  // namespace mini_llama

#endif  // SRC_GGUF_METADATA_H_
