#include "mini-llama/cuda/tensor.h"

#include <utility>

#include "mini-llama/validation.h"

namespace mini_llama::cuda {
namespace {

std::size_t Elements(const std::vector<int>& shape) {
  if (shape.empty()) {
    throw std::invalid_argument("empty CUDA shape");
  }
  std::size_t size = 1;
  for (int dim : shape) {
    if (dim <= 0) {
      throw std::invalid_argument("invalid CUDA dimension");
    }
    size = validation::CheckedProduct(size, dim);
  }
  return size;
}

}  // namespace

CudaTensor::CudaTensor(std::vector<int> shape)
    : buffer_(validation::CheckedProduct(Elements(shape), sizeof(float))),
      shape_(std::move(shape)) {}

CudaTensor CudaTensor::Upload(const Tensor& src) {
  src.ValidateStorage("CudaTensor::Upload");
  CudaTensor out(src.shape);
  out.buffer_.Upload(src.data.data(), out.buffer_.bytes());
  return out;
}

Tensor CudaTensor::Download() const {
  Tensor out(shape_);
  buffer_.Download(out.data.data(), buffer_.bytes());
  return out;
}

void CudaTensor::Reshape(std::vector<int> shape) {
  if (Elements(shape) != size()) {
    throw std::invalid_argument("CUDA reshape changes element count");
  }
  shape_ = std::move(shape);
}

void CudaTensor::CopyFrom(const CudaTensor& src, std::size_t from, std::size_t to,
                          std::size_t elements) {
  if (from > src.size() || to > size() || elements > size() - to) {
    throw std::out_of_range("invalid CUDA tensor copy");
  }
  buffer_.CopyFrom(src.buffer_, from * sizeof(float), to * sizeof(float),
                   elements * sizeof(float));
}

}  // namespace mini_llama::cuda
