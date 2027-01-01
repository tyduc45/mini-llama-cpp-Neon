#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace mini_llama::cuda {

inline void Check(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
  }
}

}  // namespace mini_llama::cuda
