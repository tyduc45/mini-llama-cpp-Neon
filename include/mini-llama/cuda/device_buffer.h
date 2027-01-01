#pragma once

#include <cstddef>
#include <memory>

namespace mini_llama::cuda {

struct CudaDeleter {
  void operator()(void* ptr) const noexcept;
};

// 同一设备上分配、计算和释放都使用默认流。
class CudaDeviceBuffer {
 public:
  CudaDeviceBuffer() = default;
  explicit CudaDeviceBuffer(std::size_t bytes);

  void* data() { return data_.get(); }
  const void* data() const { return data_.get(); }
  std::size_t bytes() const { return data_ ? bytes_ : 0; }

  void Upload(const void* src, std::size_t bytes);
  void Download(void* dst, std::size_t bytes) const;
  void CopyFrom(const CudaDeviceBuffer& src, std::size_t src_offset,
                std::size_t dst_offset, std::size_t bytes);

 private:
  std::unique_ptr<void, CudaDeleter> data_;
  std::size_t bytes_ = 0;
};

}  // namespace mini_llama::cuda
