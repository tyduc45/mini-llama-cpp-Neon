#include "../include/mini-llama/quantization.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mini_llama {

float Fp16ToFloat(uint16_t bits) {
  const int exponent = (bits >> 10) & 0x1f;
  const int fraction = bits & 0x3ff;
  const float sign = (bits & 0x8000) ? -1.0f : 1.0f;
  if (exponent == 31) {
    return fraction ? std::numeric_limits<float>::quiet_NaN()
                    : sign * std::numeric_limits<float>::infinity();
  }
  // 非正规数没有隐含的最高位，最低有效位的权重是 2^(-14-10)。
  if (exponent == 0) {
    return std::ldexp(sign * fraction, -24);
  }
  return std::ldexp(sign * (1024 + fraction), exponent - 15 - 10);
}

void DequantizeBlock(const BlockQ80& block, float* dst) {
  const float scale = Fp16ToFloat(block.scale);
  for (std::size_t i = 0; i < BlockQ80::kElements; ++i) {
    dst[i] = scale * block.weights[i];
  }
}

void DequantizeRow(GgmlType type, const std::byte* src, float* dst,
                   std::size_t elements) {
  if (!src || !dst) {
    throw std::invalid_argument("null dequantization buffer");
  }
  const auto bytes = RowBytes(type, elements);
  switch (type) {
    case GgmlType::kF32:
      std::memcpy(dst, src, bytes);
      return;
    case GgmlType::kQ8_0:
      for (std::size_t offset = 0; offset < bytes; offset += sizeof(BlockQ80)) {
        BlockQ80 block;
        std::memcpy(&block, src + offset, sizeof(block));
        DequantizeBlock(block, dst);
        dst += BlockQ80::kElements;
      }
      return;
    default:
      throw std::invalid_argument(
          "CPU dequantization supports F32 and Q8_0 only");
  }
}

}  // namespace mini_llama
