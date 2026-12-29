#ifndef INCLUDE_MINI_LLAMA_GGML_LAYOUT_H_
#define INCLUDE_MINI_LLAMA_GGML_LAYOUT_H_

#include <cstdint>
#include <vector>

namespace mini_llama {

// 张量的存储格式使用 GGML 编号，显式保留文件中的编号间隔。
enum class GgmlType : uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kIQ2_XXS = 16,
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  kIQ1_S = 19,
  kIQ4_NL = 20,
  kIQ3_S = 21,
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kI8 = 24,
  kI16 = 25,
  kI32 = 26,
  kI64 = 27,
  kF64 = 28,
  kIQ1_M = 29,
  kBF16 = 30,
  kTQ1_0 = 34,
  kTQ2_0 = 35,
  kMXFP4 = 39,
  kNVFP4 = 40,
  kQ1_0 = 41,
  kQ2_0 = 42,
  kF8_E4M3 = 43,
};

bool IsQuantized(GgmlType type);
uint64_t RowBytes(GgmlType type, uint64_t elements);

// dimensions[0] 是每行的元素数，返回紧密存储时的总字节数。
uint64_t TensorBytes(GgmlType type, const std::vector<uint64_t>& dimensions);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GGML_LAYOUT_H_
