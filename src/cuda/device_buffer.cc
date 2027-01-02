#include "mini-llama/cuda/device_buffer.h"

#include "check.h"

namespace mini_llama::cuda {

void CudaDeleter::operator()(void* ptr) const noexcept {
  cudaFreeAsync(ptr, nullptr);
}

CudaDeviceBuffer::CudaDeviceBuffer(std::size_t bytes) : bytes_(bytes) {
  if (bytes) {
    void* ptr = nullptr;
    Check(cudaMallocAsync(&ptr, bytes, nullptr), "cudaMallocAsync");
    data_.reset(ptr);
  }
}

void CudaDeviceBuffer::Upload(const void* src, std::size_t count) {
  if (count > bytes() || (count && !src)) {
    throw std::invalid_argument("invalid CUDA upload");
  }
  if (count) {
    Check(cudaMemcpy(data(), src, count, cudaMemcpyHostToDevice), "upload");
  }
}

void CudaDeviceBuffer::Download(void* dst, std::size_t count) const {
  if (count > bytes() || (count && !dst)) {
    throw std::invalid_argument("invalid CUDA download");
  }
  if (count) {
    Check(cudaMemcpy(dst, data(), count, cudaMemcpyDeviceToHost), "download");
  }
}

void CudaDeviceBuffer::CopyFrom(const CudaDeviceBuffer& src, std::size_t from,
                                std::size_t to, std::size_t count) {
  if (from > src.bytes() || count > src.bytes() - from || to > bytes() ||
      count > bytes() - to) {
    throw std::out_of_range("CUDA copy exceeds buffer");
  }
  if (count) {
    auto* dst = static_cast<std::byte*>(data()) + to;
    const auto* input = static_cast<const std::byte*>(src.data()) + from;
    Check(cudaMemcpyAsync(dst, input, count, cudaMemcpyDeviceToDevice),
          "device copy");
  }
}

}  // namespace mini_llama::cuda
