#ifndef INCLUDE_MINI_LLAMA_BINARY_READ_H_
#define INCLUDE_MINI_LLAMA_BINARY_READ_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>

namespace mini_llama {

struct BinaryReadContext {
  uint64_t pos = 0;
  std::shared_ptr<const std::byte> base;
  uint64_t size = 0;

  uint64_t Remaining() const;
  const std::byte *Current() const;
};

const std::byte *Take(BinaryReadContext &context, uint64_t bytes);

template <class T> T Read(BinaryReadContext &context) {
  static_assert(std::is_trivially_copyable_v<T>);
  // 变长字段之后的地址不保证满足 T 的对齐要求。
  T value;
  std::memcpy(&value, Take(context, sizeof(T)), sizeof(T));
  return value;
}

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_BINARY_READ_H_
