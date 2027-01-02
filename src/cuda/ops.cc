#include "mini-llama/cuda/ops.h"

#include <stdexcept>

#include "mini-llama/cuda/quant_registry.h"

namespace mini_llama::cuda {

CudaTensor Linear(const CudaTensor& x, const CudaQuantizedTensor& weight,
                  const CudaTensor* add) {
  const auto& shape = weight.Shape();
  if (shape.size() != 2 || x.shape().size() != 1 || x.shape()[0] != shape[1]) {
    throw std::invalid_argument("CUDA Linear expects [in] and [out, in]");
  }
  if (add && (add->shape().size() != 1 || add->shape()[0] != shape[0])) {
    throw std::invalid_argument("CUDA Linear addend shape mismatch");
  }
  return GetQuantOps(weight.Type()).linear(x, weight, add ? add->data() : nullptr);
}

CudaTensor ReadRow(const CudaQuantizedTensor& weight, int row) {
  const auto& shape = weight.Shape();
  const int rows = shape.size() == 1 ? 1 : shape.at(0);
  if (shape.size() > 2 || row < 0 || row >= rows) {
    throw std::out_of_range("CUDA embedding token id out of range");
  }
  return GetQuantOps(weight.Type()).read_row(weight, row);
}

}  // namespace mini_llama::cuda
