#pragma once

#include "device_buffer.h"
#include "mini-llama/quantized_tensor.h"

namespace mini_llama::cuda {

class CudaQuantizedTensor {
 public:
  explicit CudaQuantizedTensor(const QuantizedTensor& src);

  GgmlType Type() const { return type_; }
  const std::vector<int>& Shape() const { return shape_; }
  std::size_t ByteSize() const { return buffer_.bytes(); }
  const void* Data() const { return buffer_.data(); }

 private:
  GgmlType type_;
  std::vector<int> shape_;
  CudaDeviceBuffer buffer_;
};

}  // namespace mini_llama::cuda
