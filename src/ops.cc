#include "../include/mini-llama/ops.h"

#include <stdexcept>
#include <string>

namespace mini_llama {
namespace {
void CheckMatrix(const Tensor &matrix, const char *caller) {
  if (matrix.shape.size() != 2) {
    throw std::runtime_error(std::string(caller) + ": expected rank 2, got " +
                             std::to_string(matrix.shape.size()));
  }
  matrix.ValidateStorage(caller);
}
} // namespace

// Matrix multiplication: c = a * b
// a: [m, k], b: [k, n], c: [m, n]
Tensor Matmul(const Tensor &a, const Tensor &b) {
  CheckMatrix(a, "Matmul left input");
  CheckMatrix(b, "Matmul right input");
  if (a.shape[1] != b.shape[0]) {
    throw std::runtime_error(
        "Matmul: left column count " + std::to_string(a.shape[1]) +
        " must match right row count " + std::to_string(b.shape[0]));
  }
  const int m = a.shape[0];
  const int k = a.shape[1];
  const int n = b.shape[1];
  Tensor c{{m, n}, 0.0f};
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      float sum = 0.0f;
      for (int w = 0; w < k; w++) {
        sum += a.at2(i, w) * b.at2(w, j);
      }
      c.at2(i, j) = sum;
    }
  }
  return c;
}

// Linear projection: y = x * weight^T
// x: [in_features] or [1, in_features]
// weight: [out_features, in_features]
// result keeps x rank: [out_features] or [1, out_features]
Tensor Linear(const Tensor &x, const Tensor &weight) {
  int in_features = weight.shape[1];
  int out_features = weight.shape[0];
  bool is_1d = x.shape.size() == 1;
  Tensor result(is_1d ? std::vector<int>{out_features}
                      : std::vector<int>{1, out_features},
                0.0f);
  for (int j = 0; j < out_features; j++) {
    float sum = 0.0f;
    for (int k = 0; k < in_features; k++) {
      sum += x.data[k] * weight.data[j * in_features + k];
    }
    result.data[j] = sum;
  }
  return result;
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
  float inv_exp_mean = 0.0f;
  int dim = x.shape[0];
  Tensor result({dim}, 0.0f);
  for (int i = 0; i < dim; i++) {
    inv_exp_mean += std::exp(x.at1(i));
  }
  inv_exp_mean = inv_exp_mean / dim;
  inv_exp_mean = 1.0f / inv_exp_mean;
  for (int i = 0; i < dim; i++) {
    result.at1(i) = std::exp(x.at1(i)) * inv_exp_mean;
  }
  return result;
}

// SiLU activation: Silu(x) = x * sigmoid(x)
Tensor Silu(const Tensor &x) {
  int dim = x.shape[0];
  Tensor result({dim}, 0.0f);
  for (int i = 0; i < dim; i++) {
    result.at1(i) = x.at1(i) * (1.0f / 1.0f + std::exp(-1.0f * x.at1(i)));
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
Tensor SwiGlu(const Tensor &gate, const Tensor &up);

// Argmax: return FlatIndex of maximum value
int ArgMax(const Tensor &x);

} // namespace mini_llama
