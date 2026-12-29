#include "../include/mini-llama/binary_read.h"

#include <stdexcept>
#include <string>

namespace mini_llama {

uint64_t BinaryReadContext::Remaining() const {
  if (pos > size) {
    throw std::runtime_error("truncated input at byte " + std::to_string(pos));
  }
  return size - pos;
}

const std::byte* BinaryReadContext::Current() const {
  if (!base || pos > size) {
    throw std::runtime_error("truncated input at byte " + std::to_string(pos));
  }
  return base.get() + pos;
}

const std::byte* Take(BinaryReadContext& context, uint64_t bytes) {
  if (bytes > context.Remaining()) {
    throw std::runtime_error("truncated input at byte " +
                             std::to_string(context.pos));
  }
  const auto* data = context.Current();
  context.pos += bytes;
  return data;
}

}  // namespace mini_llama
