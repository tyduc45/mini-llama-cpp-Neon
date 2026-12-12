#include "../include/mini-llama/ops.h"

#include <stdexcept>
#include <string>
#include <math.h>

#include "../include/mini-llama/ops_dispatch.h"

namespace mini_llama {

// Matrix multiplication: c = a * b
// a: [m, k], b: [k, n], c: [m, n]
Tensor Matmul(const Tensor &a, const Tensor &b) {
  return MatmulDispatch(a, b, DefaultMatmulMode());
}

// Linear projection: y = x * weight^T
// x: [in_features] or [1, in_features]
// weight: [out_features, in_features]
// result keeps x rank: [out_features] or [1, out_features]
Tensor Linear(const Tensor &x, const Tensor &weight) {
  return LinearDispatch(x, weight, DefaultMatmulMode());
}

// RMSNorm: y = x / sqrt(mean(x^2) + eps) * weight
// x: [dim], weight: [dim], result: [dim]
Tensor RmsNorm(const Tensor &x, const Tensor &weight, float eps) {
  int dim = x.shape[0];
  float x2_mean = 0.0f;
  Tensor y({dim}, 0.0f);
  for (int i = 0; i < dim; i++) {
    float x_i = x.at1(i);
    x2_mean += x_i * x_i;
  }
  x2_mean = x2_mean / dim + eps;
  float inv_rms = 1.0f / std::sqrt(x2_mean);
  for (int i = 0; i < dim; i++) {
    y.at1(i) = x.at1(i) * inv_rms * weight.at1(i);
  }
  return y;
}

// Softmax over a 1D tensor
// x: [n], result: [n]
Tensor Softmax(const Tensor &x) {
  float inv_exp_sum = 0.0f;
  int dim = x.shape[0];
  Tensor result({dim}, 0.0f);
  float max = x.data[0];
  for (int i = 0; i < dim; i++) {
    max = std::fmaxf(max, x.data[i]);
  }
  for (int i = 0; i < dim; i++) {
    inv_exp_sum += std::exp(x.data[i] - max);
  }
  inv_exp_sum = 1.0f / inv_exp_sum;
  for (int i = 0; i < dim; i++) {
    result.at1(i) = std::exp(x.at1(i) - max) * inv_exp_sum;
  }
  return result;
}

// SiLU activation: Silu(x) = x * sigmoid(x)
Tensor Silu(const Tensor &x) {
  int dim = x.shape[0];
  Tensor result({dim}, 0.0f);
  for (int i = 0; i < dim; i++) {
    float val = x.at1(i);
    result.at1(i) = val / (1.0f + std::exp(-val));
  }
  return result;
}

// Element-wise multiplication
Tensor ElementwiseMul(const Tensor &a, const Tensor &b) {
  std::vector<int> shape = a.shape;
  int size = a.data.size();
  Tensor result(shape, 0.0f);
  for (int i = 0; i < size; i++) {
    result.data[i] = a.data[i] * b.data[i];
  }
  return result;
}

// SwiGLU: SwiGlu(gate, up) = Silu(gate) * up
Tensor SwiGlu(const Tensor &gate, const Tensor &up) {
  return ElementwiseMul(Silu(gate), up);
}

// Argmax: return FlatIndex of maximum value
int ArgMax(const Tensor &x) {
  float max = x.data[0];
  int idx = 0;
  for (int i = 0; i < x.data.size(); i++) {
    if (x.data[i] > max) {
      max = x.data[i];
      idx = static_cast<int>(i);
    }
  }
  return idx;
}

} // namespace mini_llama
