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
    throw std::runtime_error("Matmul: left column count " +
                             std::to_string(a.shape[1]) +
                             " must match right row count " +
                             std::to_string(b.shape[0]));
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
Tensor Linear(const Tensor &x, const Tensor &weight);

// RMSNorm: y = x / sqrt(mean(x^2) + eps) * weight
// x: [dim], weight: [dim], result: [dim]
Tensor RmsNorm(const Tensor &x, const Tensor &weight, float eps);

// Softmax over a 1D tensor
// x: [n], result: [n]
Tensor Softmax(const Tensor &x);

// SiLU activation: Silu(x) = x * sigmoid(x)
Tensor Silu(const Tensor &x);

// Element-wise multiplication
Tensor ElementwiseMul(const Tensor &a, const Tensor &b);

// SwiGLU: SwiGlu(gate, up) = Silu(gate) * up
Tensor SwiGlu(const Tensor &gate, const Tensor &up);

// Argmax: return FlatIndex of maximum value
int ArgMax(const Tensor &x);

} // namespace mini_llama
