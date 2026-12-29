#ifndef TESTS_GGUF_FIXTURE_H_
#define TESTS_GGUF_FIXTURE_H_

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

#include "mini-llama/gguf.h"

namespace mini_llama {

struct GgufFixture {
  char path[64] = "/tmp/mini-llama-gguf-XXXXXX";
  std::ofstream out;

  GgufFixture(std::uint64_t tensors, std::uint64_t entries,
              std::uint32_t version = 3) {
    const int fd = mkstemp(path);
    if (fd < 0) {
      throw std::runtime_error("mkstemp failed");
    }
    close(fd);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    out << "GGUF";
    Write(version);
    Write(tensors);
    Write(entries);
  }

  ~GgufFixture() { std::remove(path); }

  template <class T>
  void Write(T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
  }

  void String(std::string_view value) {
    Write<std::uint64_t>(value.size());
    out << value;
  }

  void TensorInfo(std::string_view name, std::uint64_t width, GgmlType type,
                  std::uint64_t offset) {
    String(name);
    Write<std::uint32_t>(1);
    Write(width);
    Write(type);
    Write(offset);
  }

  GgufContent Load() {
    out.flush();
    GgufContent content;
    MapGGufFile(path, content.context);
    InitGgufContent(content);
    return content;
  }
};

}  // namespace mini_llama

#endif  // TESTS_GGUF_FIXTURE_H_
