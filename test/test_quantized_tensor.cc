#include <stdexcept>

#include "mini-llama/quantized_block.h"
#include "mini-llama/quantized_tensor.h"
#include "test_main.h"

namespace mini_llama {
namespace {

bool OwnedWeights() {
  QuantizedTensor weight;
  MINI_LLAMA_ASSERT_TRUE(weight.Empty());
  MINI_LLAMA_ASSERT_EQ(weight.NumElements(), 0u);
  weight = QuantizedTensor{Tensor({2, 3}, 1.0f)};
  MINI_LLAMA_ASSERT_TRUE(!weight.IsMapped() && !weight.IsQuantized());
  MINI_LLAMA_ASSERT_EQ(weight.Type(), GgmlType::kF32);
  MINI_LLAMA_ASSERT_EQ(weight.NumElements(), 6u);
  MINI_LLAMA_ASSERT_EQ(weight.RowData(1), weight.Data() + 3 * sizeof(float));
  weight.OwnedTensor().data.pop_back();
  MINI_LLAMA_ASSERT_THROWS_WITH(weight.ValidateStorage(), std::runtime_error,
                                "storage");
  return true;
}

bool MappedRows() {
  auto bytes = std::make_shared<std::vector<std::byte>>(2 * sizeof(BlockQ4K));
  std::shared_ptr<const std::byte> ptr(bytes, bytes->data());
  auto w = QuantizedTensor::FromMapped(GgmlType::kQ4_K, {2, 256}, ptr,
                                       bytes->size());
  MINI_LLAMA_ASSERT_TRUE(w.IsMapped() && w.IsQuantized());
  MINI_LLAMA_ASSERT_EQ(w.Data(), ptr.get());
  MINI_LLAMA_ASSERT_EQ(w.NumElements(), 512u);
  MINI_LLAMA_ASSERT_EQ(w.RowData(1), ptr.get() + sizeof(BlockQ4K));
  MINI_LLAMA_ASSERT_THROWS_WITH(w.RowData(2), std::out_of_range, "row");
  MINI_LLAMA_ASSERT_THROWS_WITH(w.OwnedTensor(), std::logic_error, "read-only");

  auto f16 = QuantizedTensor::FromMapped(GgmlType::kF16, {3, 8}, ptr, 48);
  MINI_LLAMA_ASSERT_TRUE(f16.IsMapped() && !f16.IsQuantized());
  MINI_LLAMA_ASSERT_EQ(f16.RowData(2), ptr.get() + 32);
  return true;
}

bool RejectInvalidStorage() {
  auto bytes = std::make_shared<std::vector<std::byte>>(sizeof(BlockQ80));
  std::shared_ptr<const std::byte> ptr(bytes, bytes->data());
  using Q = QuantizedTensor;
  constexpr auto type = GgmlType::kQ8_0;
  MINI_LLAMA_ASSERT_THROWS_WITH(Q::FromMapped(type, {32}, nullptr, 34),
                                std::runtime_error, "missing");
  MINI_LLAMA_ASSERT_THROWS_WITH(Q::FromMapped(type, {32}, ptr, 33),
                                std::runtime_error, "byte size");
  MINI_LLAMA_ASSERT_THROWS_WITH(Q::FromMapped(type, {2, 16}, ptr, 34),
                                std::runtime_error, "incomplete");
  MINI_LLAMA_ASSERT_THROWS_WITH(Q::FromMapped(type, {-1, 32}, ptr, 34),
                                std::runtime_error, "dimensions");
  return true;
}

struct TensorTests {
  TensorTests() {
    RegistryTest("quantized_tensor_owned", OwnedWeights);
    RegistryTest("quantized_tensor_rows", MappedRows);
    RegistryTest("quantized_tensor_invalid", RejectInvalidStorage);
  }
} tensor_tests;

}  // namespace
}  // namespace mini_llama
