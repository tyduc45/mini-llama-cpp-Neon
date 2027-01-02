#ifndef INCLUDE_MINI_LLAMA_QUANTIZED_TENSOR_H_
#define INCLUDE_MINI_LLAMA_QUANTIZED_TENSOR_H_

#include <memory>
#include <variant>

#include "ggml_layout.h"
#include "host_tensor.h"

namespace mini_llama {

// 模型权重按行存放，shape 的最后一维是行宽。映射权重保留文件中的编码。
class QuantizedTensor {
 public:
  QuantizedTensor() = default;
  explicit QuantizedTensor(Tensor tensor);

  static QuantizedTensor FromMapped(GgmlType type, std::vector<int> shape,
                                    std::shared_ptr<const std::byte> data,
                                    std::size_t byte_size);

  GgmlType Type() const;
  const std::vector<int>& Shape() const;
  std::size_t NumElements() const;
  std::size_t ByteSize() const;
  const std::byte* Data() const;
  const std::byte* RowData(std::size_t row) const;

  Tensor ReadRow(std::size_t row) const;
  Tensor Dequantize() const;

  bool Empty() const;
  bool IsMapped() const;
  bool IsQuantized() const;
  void ValidateStorage() const;

  // 原有 FP32 算子只接受由 Tensor 持有的权重。
  const Tensor& OwnedTensor() const;
  Tensor& OwnedTensor();

 private:
  struct MappedTensor {
    GgmlType type;
    std::vector<int> shape;
    std::shared_ptr<const std::byte> data;
    std::size_t byte_size;
  };

  std::variant<Tensor, MappedTensor> storage_;
};

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_QUANTIZED_TENSOR_H_
