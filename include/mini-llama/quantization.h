#ifndef INCLUDE_MINI_LLAMA_QUANTIZATION_H_
#define INCLUDE_MINI_LLAMA_QUANTIZATION_H_

#include <cstddef>
#include <cstdint>

#include "ggml_layout.h"
#include "quantized_block.h"

namespace mini_llama {

float Fp16ToFloat(uint16_t bits);
void DequantizeBlock(const BlockQ80& block, float* dst);

// src 指向一整行编码数据，dst 至少容纳 elements 个 float。
void DequantizeRow(GgmlType type, const std::byte* src, float* dst,
                   std::size_t elements);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_QUANTIZATION_H_
