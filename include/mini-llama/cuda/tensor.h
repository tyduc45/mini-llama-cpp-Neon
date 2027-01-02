#pragma once

#include "device_buffer.h"
#include "mini-llama/host_tensor.h"

namespace mini_llama::cuda {

class CudaTensor {
 public:
  CudaTensor() = default;
  explicit CudaTensor(std::vector<int> shape);
  static CudaTensor Upload(const Tensor& src);
  Tensor Download() const;

  float* data() { return static_cast<float*>(buffer_.data()); }
  const float* data() const { return static_cast<const float*>(buffer_.data()); }
  std::size_t size() const { return buffer_.bytes() / sizeof(float); }
  const std::vector<int>& shape() const { return shape_; }
  void Reshape(std::vector<int> shape);
  void CopyFrom(const CudaTensor& src, std::size_t from, std::size_t to,
                std::size_t elements);

 private:
  CudaDeviceBuffer buffer_;
  std::vector<int> shape_;
};

}  // namespace mini_llama::cuda
