#include "mini-llama/cuda/quantized_tensor.h"

#include <stdexcept>

namespace mini_llama::cuda {

CudaQuantizedTensor::CudaQuantizedTensor(const QuantizedTensor& src)
    : type_(src.Type()), shape_(src.Shape()) {
  src.ValidateStorage();
  if (src.Empty()) {
    throw std::invalid_argument("empty CUDA weight");
  }
  buffer_ = CudaDeviceBuffer(src.ByteSize());
  buffer_.Upload(src.Data(), src.ByteSize());
}

}  // namespace mini_llama::cuda
