#ifndef INCLUDE_MINI_LLAMA_VALIDATION_H_
#define INCLUDE_MINI_LLAMA_VALIDATION_H_

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mini_llama {
namespace validation {

inline int PositiveInt(uint64_t value, std::string_view field) {
  if (value == 0 || value > std::numeric_limits<int>::max()) {
    throw std::runtime_error("invalid positive integer for " +
                             std::string(field));
  }
  return static_cast<int>(value);
}

inline bool IsPositiveFinite(float value) {
  return std::isfinite(value) && value > 0.0f;
}

inline bool IsNonnegativeFinite(float value) {
  return std::isfinite(value) && value >= 0.0f;
}

inline float PositiveFloat(float value, std::string_view field) {
  if (!IsPositiveFinite(value)) {
    throw std::runtime_error("invalid positive float for " +
                             std::string(field));
  }
  return value;
}

// 张量的维度与块大小必须为正。相乘前先检查结果是否可表示。
inline uint64_t CheckedProduct(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0 || a > std::numeric_limits<uint64_t>::max() / b) {
    throw std::runtime_error("invalid tensor dimensions");
  }
  return a * b;
}

}  // namespace validation
}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_VALIDATION_H_
