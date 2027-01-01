#include "mini-llama/cuda/ops.h"

#include <stdexcept>

#include "../check.h"

namespace mini_llama::cuda {
namespace {

__global__ void Add(float* x, const float* delta, std::size_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    x[i] += delta[i];
  }
}

__global__ void GatedSilu(const float* gate, const float* up, float* out, std::size_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
  }
}

}  // namespace

void AddInPlace(CudaTensor& x, const CudaTensor& delta) {
  if (x.shape() != delta.shape() || !x.size()) {
    throw std::invalid_argument("CUDA Add shape mismatch");
  }
  Add<<<(x.size() + 127) / 128, 128>>>(x.data(), delta.data(), x.size());
  Check(cudaGetLastError(), "Add");
}

CudaTensor SwiGlu(const CudaTensor& gate, const CudaTensor& up) {
  if (gate.shape() != up.shape() || !gate.size()) {
    throw std::invalid_argument("CUDA SwiGLU shape mismatch");
  }
  CudaTensor out(gate.shape());
  GatedSilu<<<(gate.size() + 127) / 128, 128>>>(gate.data(), up.data(), out.data(), gate.size());
  Check(cudaGetLastError(), "GatedSilu");
  return out;
}

}  // namespace mini_llama::cuda
