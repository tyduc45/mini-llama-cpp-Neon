#pragma once

#include "quantized_tensor.h"
#include "tensor.h"

namespace mini_llama::cuda {

struct QuantOps {
  GgmlType type;
  CudaTensor (*linear)(const CudaTensor&, const CudaQuantizedTensor&, const float*);
  CudaTensor (*read_row)(const CudaQuantizedTensor&, int);
};

const QuantOps& GetQuantOps(GgmlType type);

}  // namespace mini_llama::cuda
