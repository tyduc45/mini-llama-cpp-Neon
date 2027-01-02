#ifndef INCLUDE_MINI_LLAMA_GGUF_LOADER_H_
#define INCLUDE_MINI_LLAMA_GGUF_LOADER_H_

#include <string>

#include "model_weights.h"

namespace mini_llama {

struct GgufContent;

// 每个权重共享只读映射的所有权，保留 GGUF 文件中的存储格式。
ModelWeights LoadGgufModel(const std::string& path);
ModelWeights LoadGgufModel(const GgufContent& file);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GGUF_LOADER_H_
