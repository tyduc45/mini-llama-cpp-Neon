#include "mini-llama/cuda/quant_registry.h"

#include <stdexcept>
#include <string>

namespace mini_llama::cuda {

// CMake 按文件名生成工厂声明和显式调用，静态链接时保留每个实现。
#include "quant_factories.inc"

const QuantOps& GetQuantOps(GgmlType type) {
  for (const auto& ops : RegisteredFormats()) {
    if (ops.type == type) {
      return ops;
    }
  }
  throw std::invalid_argument("unsupported CUDA GGML weight type " +
                              std::to_string(static_cast<unsigned>(type)));
}

}  // namespace mini_llama::cuda
