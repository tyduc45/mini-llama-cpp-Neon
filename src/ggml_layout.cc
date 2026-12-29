#include "../include/mini-llama/ggml_layout.h"

#include <stdexcept>
#include <string>

#include "../include/mini-llama/quantized_block.h"
#include "../include/mini-llama/validation.h"

namespace mini_llama {
namespace {

using validation::CheckedProduct;

struct BlockLayout {
  uint64_t elements_per_block;
  uint64_t bytes_per_block;

  uint64_t RowBytes(uint64_t elements) const {
    // 量化块不能跨行，每行都要独立容纳整数个块。
    if (elements % elements_per_block != 0) {
      throw std::runtime_error("incomplete GGML block");
    }
    return CheckedProduct(elements / elements_per_block, bytes_per_block);
  }
};

template <class T>
constexpr BlockLayout ScalarLayout() {
  return {1, sizeof(T)};
}

template <class Block>
constexpr BlockLayout QuantizedLayout() {
  return {Block::kElements, sizeof(Block)};
}

BlockLayout GetBlockLayout(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return ScalarLayout<float>();
    case GgmlType::kF16:
      return ScalarLayout<uint16_t>();
    case GgmlType::kQ4_0:
      return QuantizedLayout<BlockQ40>();
    case GgmlType::kQ4_1:
      return QuantizedLayout<BlockQ41>();
    case GgmlType::kQ5_0:
      return QuantizedLayout<BlockQ50>();
    case GgmlType::kQ5_1:
      return QuantizedLayout<BlockQ51>();
    case GgmlType::kQ8_0:
      return QuantizedLayout<BlockQ80>();
    case GgmlType::kQ8_1:
      return QuantizedLayout<BlockQ81>();
    case GgmlType::kQ2_K:
      return QuantizedLayout<BlockQ2K>();
    case GgmlType::kQ3_K:
      return QuantizedLayout<BlockQ3K>();
    case GgmlType::kQ4_K:
      return QuantizedLayout<BlockQ4K>();
    case GgmlType::kQ5_K:
      return QuantizedLayout<BlockQ5K>();
    case GgmlType::kQ6_K:
      return QuantizedLayout<BlockQ6K>();
    case GgmlType::kQ8_K:
      return QuantizedLayout<BlockQ8K>();
    case GgmlType::kIQ2_XXS:
      return QuantizedLayout<BlockIQ2XXS>();
    case GgmlType::kIQ2_XS:
      return QuantizedLayout<BlockIQ2XS>();
    case GgmlType::kIQ3_XXS:
      return QuantizedLayout<BlockIQ3XXS>();
    case GgmlType::kIQ1_S:
      return QuantizedLayout<BlockIQ1S>();
    case GgmlType::kIQ4_NL:
      return QuantizedLayout<BlockIQ4NL>();
    case GgmlType::kIQ3_S:
      return QuantizedLayout<BlockIQ3S>();
    case GgmlType::kIQ2_S:
      return QuantizedLayout<BlockIQ2S>();
    case GgmlType::kIQ4_XS:
      return QuantizedLayout<BlockIQ4XS>();
    case GgmlType::kI8:
      return ScalarLayout<int8_t>();
    case GgmlType::kI16:
      return ScalarLayout<int16_t>();
    case GgmlType::kI32:
      return ScalarLayout<int32_t>();
    case GgmlType::kI64:
      return ScalarLayout<int64_t>();
    case GgmlType::kF64:
      return ScalarLayout<double>();
    case GgmlType::kIQ1_M:
      return QuantizedLayout<BlockIQ1M>();
    case GgmlType::kBF16:
      return ScalarLayout<uint16_t>();
    case GgmlType::kTQ1_0:
      return QuantizedLayout<BlockTQ10>();
    case GgmlType::kTQ2_0:
      return QuantizedLayout<BlockTQ20>();
    case GgmlType::kMXFP4:
      return QuantizedLayout<BlockMXFP4>();
    case GgmlType::kNVFP4:
      return QuantizedLayout<BlockNVFP4>();
    case GgmlType::kQ1_0:
      return QuantizedLayout<BlockQ10>();
    case GgmlType::kQ2_0:
      return QuantizedLayout<BlockQ20>();
    case GgmlType::kF8_E4M3:
      return ScalarLayout<uint8_t>();
    default:
      throw std::runtime_error("unsupported GGML tensor type " +
                               std::to_string(static_cast<uint32_t>(type)));
  }
}

uint64_t TensorRows(const std::vector<uint64_t>& dimensions) {
  uint64_t rows = 1;
  for (std::size_t i = 1; i < dimensions.size(); ++i) {
    rows = CheckedProduct(rows, dimensions[i]);
  }
  return rows;
}

}  // namespace

bool IsQuantized(GgmlType type) {
  return GetBlockLayout(type).elements_per_block > 1;
}

uint64_t RowBytes(GgmlType type, uint64_t elements) {
  return GetBlockLayout(type).RowBytes(elements);
}

uint64_t TensorBytes(GgmlType type, const std::vector<uint64_t>& dimensions) {
  if (dimensions.empty()) {
    throw std::runtime_error("missing tensor dimensions");
  }

  const auto row_bytes = RowBytes(type, dimensions[0]);
  const auto rows = TensorRows(dimensions);
  return CheckedProduct(rows, row_bytes);
}

}  // namespace mini_llama
