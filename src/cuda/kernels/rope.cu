#include "mini-llama/cuda/ops.h"

#include <stdexcept>

#include "../check.h"
#include "mini-llama/validation.h"

namespace mini_llama::cuda {
namespace {

__global__ void Rotate(float* q, float* k, int q_heads, int dim, int pos,
                       float theta, bool neox) {
  const int h = blockIdx.x;
  float* head = h < q_heads ? q + h * dim : k + (h - q_heads) * dim;
  for (int i = threadIdx.x; i < dim / 2; i += blockDim.x) {
    const int a = neox ? i : 2 * i;
    const int b = neox ? i + dim / 2 : a + 1;
    const float angle = pos * (1.0f / powf(theta, 2.0f * i / dim));
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    const float x = head[a];
    const float y = head[b];
    head[a] = x * cosine - y * sine;
    head[b] = x * sine + y * cosine;
  }
}

}  // namespace

void Rope(CudaTensor& q, CudaTensor& k, int pos, float theta, RopeType type) {
  if (q.shape().size() != 2 || k.shape().size() != 2 || q.shape()[1] != k.shape()[1] ||
      q.shape()[1] % 2 || pos < 0 || !validation::IsPositiveFinite(theta) ||
      (type != RopeType::kNormal && type != RopeType::kNeoX)) {
    throw std::invalid_argument("invalid CUDA RoPE inputs");
  }
  if (pos) {
    Rotate<<<q.shape()[0] + k.shape()[0], 64>>>(
        q.data(), k.data(), q.shape()[0], q.shape()[1], pos, theta, type == RopeType::kNeoX);
    Check(cudaGetLastError(), "Rotate");
  }
}

}  // namespace mini_llama::cuda
