#include "../include/mini-llama/quantized_tensor.h"

#include <stdexcept>
#include <utility>

#include "../include/mini-llama/quantization.h"
#include "../include/mini-llama/validation.h"

namespace mini_llama {

QuantizedTensor::QuantizedTensor(Tensor tensor) : storage_(std::move(tensor)) {}

QuantizedTensor QuantizedTensor::FromMapped(
    GgmlType type, std::vector<int> shape,
    std::shared_ptr<const std::byte> data, std::size_t byte_size) {
  QuantizedTensor result;
  result.storage_ =
      MappedTensor{type, std::move(shape), std::move(data), byte_size};
  result.ValidateStorage();
  return result;
}

GgmlType QuantizedTensor::Type() const {
  if (const auto* mapped = std::get_if<MappedTensor>(&storage_)) {
    return mapped->type;
  }
  return GgmlType::kF32;
}

const std::vector<int>& QuantizedTensor::Shape() const {
  if (const auto* mapped = std::get_if<MappedTensor>(&storage_)) {
    return mapped->shape;
  }
  return OwnedTensor().shape;
}

std::size_t QuantizedTensor::NumElements() const {
  if (Empty()) {
    return 0;
  }
  std::size_t count = 1;
  for (int dim : Shape()) {
    if (dim <= 0) {
      throw std::runtime_error("invalid weight dimensions");
    }
    count = validation::CheckedProduct(count, dim);
  }
  return count;
}

std::size_t QuantizedTensor::ByteSize() const {
  if (const auto* mapped = std::get_if<MappedTensor>(&storage_)) {
    return mapped->byte_size;
  }
  return OwnedTensor().size() * sizeof(float);
}

const std::byte* QuantizedTensor::Data() const {
  if (const auto* mapped = std::get_if<MappedTensor>(&storage_)) {
    return mapped->data.get();
  }
  return reinterpret_cast<const std::byte*>(OwnedTensor().data.data());
}

const std::byte* QuantizedTensor::RowData(std::size_t row) const {
  if (Shape().empty()) {
    throw std::out_of_range("weight has no rows");
  }
  if (!IsMapped()) {
    ValidateStorage();
  }
  const auto stride = RowBytes(Type(), Shape().back());
  if (row >= ByteSize() / stride) {
    throw std::out_of_range("weight row out of range");
  }
  return Data() + row * stride;
}

Tensor QuantizedTensor::ReadRow(std::size_t row) const {
  const auto* src = RowData(row);
  Tensor result({Shape().back()});
  DequantizeRow(Type(), src, result.data.data(), result.size());
  return result;
}

Tensor QuantizedTensor::Dequantize() const {
  ValidateStorage();
  if (!IsMapped()) {
    return OwnedTensor();
  }
  const std::size_t width = Shape().back();
  Tensor result(Shape());
  for (std::size_t row = 0; row < result.size() / width; ++row) {
    DequantizeRow(Type(), RowData(row), result.data.data() + row * width,
                  width);
  }
  return result;
}

bool QuantizedTensor::Empty() const {
  return !IsMapped() && OwnedTensor().shape.empty() &&
         OwnedTensor().data.empty();
}

bool QuantizedTensor::IsMapped() const {
  return std::holds_alternative<MappedTensor>(storage_);
}

bool QuantizedTensor::IsQuantized() const {
  return mini_llama::IsQuantized(Type());
}

void QuantizedTensor::ValidateStorage() const {
  if (!IsMapped()) {
    if (!Empty()) {
      OwnedTensor().ValidateStorage("QuantizedTensor");
    }
    return;
  }

  if (!Data() || Shape().empty()) {
    throw std::runtime_error("missing mapped weight data or shape");
  }
  // 压缩后的字节数能表示时，逻辑元素数仍可能溢出。
  NumElements();
  const std::vector<uint64_t> dimensions(Shape().rbegin(), Shape().rend());
  if (TensorBytes(Type(), dimensions) != ByteSize()) {
    throw std::runtime_error("mapped weight byte size mismatch");
  }
}

const Tensor& QuantizedTensor::OwnedTensor() const {
  if (IsMapped()) {
    throw std::logic_error("FP32 operator cannot use mapped weights");
  }
  return std::get<Tensor>(storage_);
}

Tensor& QuantizedTensor::OwnedTensor() {
  if (IsMapped()) {
    throw std::logic_error("mapped weights are read-only");
  }
  return std::get<Tensor>(storage_);
}

}  // namespace mini_llama
