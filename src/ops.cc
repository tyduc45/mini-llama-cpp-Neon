#include "../include/mini-llama/ops.h"

#include <cmath>
#include <stdexcept>
#include <string>

#include "../include/mini-llama/ops_dispatch.h"
#include "../include/mini-llama/validation.h"

namespace mini_llama {

// Matrix multiplication: c = a * b
// a: [m, k], b: [k, n], c: [m, n]
Tensor Matmul(const Tensor& a, const Tensor& b) {
  return MatmulDispatch(a, b, DefaultMatmulMode());
}

// Linear projection: y = x * weight^T
// x: [in_features] or [1, in_features]
// weight: [out_features, in_features]
// result keeps x rank: [out_features] or [1, out_features]
Tensor Linear(const Tensor& x, const Tensor& weight) {
  return LinearDispatch(x, weight, DefaultMatmulMode());
}

// RMSNorm: y = x / sqrt(mean(x^2) + eps) * weight
// x: [dim], weight: [dim], result: [dim]
Tensor RmsNorm(const Tensor& x, const Tensor& weight, float eps) {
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
Tensor Softmax(const Tensor& x) {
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
Tensor Silu(const Tensor& x) {
  int dim = x.shape[0];
  Tensor result({dim}, 0.0f);
  for (int i = 0; i < dim; i++) {
    float val = x.at1(i);
    result.at1(i) = val / (1.0f + std::exp(-val));
  }
  return result;
}

// Element-wise multiplication
Tensor ElementwiseMul(const Tensor& a, const Tensor& b) {
  std::vector<int> shape = a.shape;
  int size = a.data.size();
  Tensor result(shape, 0.0f);
  for (int i = 0; i < size; i++) {
    result.data[i] = a.data[i] * b.data[i];
  }
  return result;
}

// SwiGLU: SwiGlu(gate, up) = Silu(gate) * up
Tensor SwiGlu(const Tensor& gate, const Tensor& up) {
  return ElementwiseMul(Silu(gate), up);
}

void Rope(Tensor& q, Tensor& k, int pos, float theta, RopeType rope_type) {
  if (pos < 0) {
    throw std::out_of_range("Rope: negative position");
  }
  if (!validation::IsPositiveFinite(theta)) {
    throw std::invalid_argument("Rope: theta must be finite and positive");
  }
  if (rope_type != RopeType::kNormal && rope_type != RopeType::kNeoX) {
    throw std::invalid_argument("Rope: unknown rope_type");
  }
  if (q.num_dims() != 2 || k.num_dims() != 2 || q.shape[1] != k.shape[1] ||
      q.shape[1] <= 0 || q.shape[1] % 2 != 0) {
    throw std::invalid_argument("Rope: Q and K need the same even head_dim");
  }
  q.ValidateStorage("Rope Q");
  k.ValidateStorage("Rope K");
  if (pos == 0) {
    return;
  }

  const int head_dim = q.shape[1];
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    // 同一频率在所有 Q、K 头上复用，两种模式只改变配对下标。
    const int a = rope_type == RopeType::kNormal ? 2 * i : i;
    const int b = rope_type == RopeType::kNormal ? a + 1 : i + half;
    const float freq = 1.0f / std::pow(theta, 2.0f * i / head_dim);
    const float cosine = std::cos(pos * freq);
    const float sine = std::sin(pos * freq);
    for (Tensor* heads : {&q, &k}) {
      for (std::size_t base = 0; base < heads->size(); base += head_dim) {
        float* head = heads->data.data() + base;
        const float x = head[a];
        const float y = head[b];
        head[a] = x * cosine - y * sine;
        head[b] = x * sine + y * cosine;
      }
    }
  }
}

// Argmax: return FlatIndex of maximum value
int ArgMax(const Tensor& x) {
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

}  // namespace mini_llama
