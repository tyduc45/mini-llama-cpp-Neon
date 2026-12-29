#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "mini-llama/quantization.h"
#include "test_main.h"

namespace mini_llama {
namespace {

bool HalfConversion() {
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0x0000), 0.0f);
  MINI_LLAMA_ASSERT_TRUE(std::signbit(Fp16ToFloat(0x8000)));
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0x3c00), 1.0f);
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0xbc00), -1.0f);
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0x0001), 0x1p-24f);
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0x03ff), 1023 * 0x1p-24f);
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0x0400), 0x1p-14f);
  MINI_LLAMA_ASSERT_EQ(Fp16ToFloat(0x7bff), 65504.0f);
  MINI_LLAMA_ASSERT_TRUE(std::isinf(Fp16ToFloat(0x7c00)));
  MINI_LLAMA_ASSERT_TRUE(std::isnan(Fp16ToFloat(0x7e01)));
  return true;
}

bool DecodeQ80() {
  BlockQ80 blocks[2]{};
  blocks[0].scale = 0x3800;  // 0.5
  blocks[0].weights[0] = -128;
  blocks[0].weights[31] = 127;
  blocks[1].scale = 0xb400;  // -0.25
  blocks[1].weights[0] = 8;
  blocks[1].weights[31] = -4;

  // 使用非对齐的地址验证按字节读取块的路径。
  std::array<std::byte, sizeof(blocks) + 1> bytes;
  std::memcpy(bytes.data() + 1, blocks, sizeof(blocks));
  std::array<float, 64> values;
  DequantizeRow(GgmlType::kQ8_0, bytes.data() + 1, values.data(),
                values.size());
  MINI_LLAMA_ASSERT_EQ(values[0], -64.0f);
  MINI_LLAMA_ASSERT_EQ(values[31], 63.5f);
  MINI_LLAMA_ASSERT_EQ(values[32], -2.0f);
  MINI_LLAMA_ASSERT_EQ(values[63], 1.0f);
  MINI_LLAMA_ASSERT_THROWS_WITH(
      DequantizeRow(GgmlType::kQ8_0, bytes.data(), values.data(), 33),
      std::runtime_error, "incomplete");
  MINI_LLAMA_ASSERT_THROWS_WITH(
      DequantizeRow(GgmlType::kQ4_0, bytes.data(), values.data(), 32),
      std::invalid_argument, "supports");
  return true;
}

struct QuantizationTests {
  QuantizationTests() {
    RegistryTest("quantization_fp16", HalfConversion);
    RegistryTest("quantization_q80", DecodeQ80);
  }
} quantization_tests;

}  // namespace
}  // namespace mini_llama
