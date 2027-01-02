#pragma once

#include "mini-llama/host_tensor.h"

namespace mini_llama {

Tensor MakeTensor1D(int i, float fill = 0.0);
Tensor MakeTensor2D(int i, int j, float fill = 0.0f);
Tensor MakeTensor3D(int i, int j, int k, float fill = 0.0f);
Tensor MakeTensor4D(int i, int j, int k, int w, float fill = 0.0f);
}  // namespace mini_llama
