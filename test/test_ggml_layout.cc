#include "mini-llama/ggml_layout.h"
#include "test_main.h"

#include <stdexcept>

namespace mini_llama {
namespace {

bool TensorStorageSize() {
  MINI_LLAMA_ASSERT_EQ(TensorBytes(GgmlType::kF32, {7}), 7 * sizeof(float));
  MINI_LLAMA_ASSERT_EQ(TensorBytes(GgmlType::kQ3_K, {512, 2, 3}),
                       (512 / 256) * (32 + 64 + 12 + 2) * (2 * 3));
  MINI_LLAMA_ASSERT_EQ(TensorBytes(GgmlType::kQ8_0, {64, 128}),
                       (64 / 32) * (2 + 32) * 128);
  return true;
}

bool InvalidLayout() {
  MINI_LLAMA_ASSERT_THROWS_WITH(TensorBytes(GgmlType::kF16, {}),
                               std::runtime_error, "dimensions");
  MINI_LLAMA_ASSERT_THROWS_WITH(TensorBytes(GgmlType::kQ8_0, {16, 2}),
                               std::runtime_error, "incomplete GGML block");
  MINI_LLAMA_ASSERT_THROWS_WITH(TensorBytes(GgmlType::kF32, {1, UINT64_MAX}),
                               std::runtime_error, "dimensions");
  return true;
}

struct LayoutTests {
  LayoutTests() {
    RegistryTest("ggml_storage_size", TensorStorageSize);
    RegistryTest("ggml_invalid_layout", InvalidLayout);
  }
} layout_tests;

} // namespace
} // namespace mini_llama
