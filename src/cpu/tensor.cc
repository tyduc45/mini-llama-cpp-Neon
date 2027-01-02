#include "mini-llama/cpu/tensor.h"

namespace mini_llama {

Tensor MakeTensor1D(int i, float fill) { return Tensor({i}, fill); }
Tensor MakeTensor2D(int i, int j, float fill) { return Tensor({i, j}, fill); }
Tensor MakeTensor3D(int i, int j, int k, float fill) {
  return Tensor({i, j, k}, fill);
}
Tensor MakeTensor4D(int i, int j, int k, int w, float fill) {
  return Tensor({i, j, k, w}, fill);
}
}  // namespace mini_llama
