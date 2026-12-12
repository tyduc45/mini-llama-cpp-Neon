#include "../include/mini-llama/ops_dispatch.h"
#include "../include/mini-llama/ops_optimized.h"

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

// Default mode used by the main inference path.
MatmulMode DefaultMatmulMode() { return MatmulMode::kThreadedSimd; }

// F32 matrix multiplication [m,k] x [k,n] -> [m,n]
Tensor MatmulDispatch(const Tensor &a, const Tensor &b, MatmulMode mode) {
  CheckMatrix(a, "Matmul left input");
  CheckMatrix(b, "Matmul right input");
  if (a.shape[1] != b.shape[0]) {
    throw std::runtime_error(
        "Matmul: left column count " + std::to_string(a.shape[1]) +
        " must match right row count " + std::to_string(b.shape[0]));
  }
  switch (mode) {
  case MatmulMode::kNaive:
    return MatmulNaive(a, b);
  case MatmulMode::kSimd:
    return MatmulSimd(a, b);
  case MatmulMode::kThreaded:
    return MatmulThreaded(a, b);
  case MatmulMode::kThreadedSimd:
    return MatmulThreadedSimd(a, b);
  }
  return MatmulThreadedSimd(a, b);
}

MatmulMode DefaultLinearMode() { return MatmulMode::kThreadedSimd; }

// F32 Linear: x @ weight^T
// Supports x: [in_features] or [1, in_features]
// weight: [out_features, in_features]
// result rank matches input rank.
Tensor LinearDispatch(const Tensor &x, const Tensor &weight, MatmulMode mode) {
  if (weight.num_dims() != 2) {
    throw std::runtime_error(
        "LinearDispatch: expected weight shape [out_features, in_features]");
  }
  int in_features;
  if (x.num_dims() == 1) {
    in_features = x.shape[0];
  } else if (x.num_dims() == 2 && x.shape[0] == 1) {
    in_features = x.shape[1];
  } else {
    throw std::runtime_error(
        "LinearDispatch: expected x shape [in_features] or [1, in_features]");
  }
  if (weight.shape[1] != in_features) {
    throw std::runtime_error("LinearDispatch: dimension mismatch");
  }
  switch (mode) {
  case MatmulMode::kNaive:
    return LinearNaive(x, weight);
  case MatmulMode::kThreaded:
    return LinearThreaded(x, weight);
  case MatmulMode::kSimd:
    return LinearSimd(x, weight);
  case MatmulMode::kThreadedSimd:
    return LinearThreadedSimd(x, weight);
  }
  return LinearThreadedSimd(x, weight);
}
} // namespace mini_llama
