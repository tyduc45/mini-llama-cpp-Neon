#ifndef INCLUDE_MINI_LLAMA_GENERATE_H_
#define INCLUDE_MINI_LLAMA_GENERATE_H_

#include <vector>

#include "model.h"
#include "sampler.h"

namespace mini_llama {

// 只返回新生成的 token，包含触发停止的 EOS。eos_id = -1 时按长度停止。
std::vector<int> Generate(const MiniLlamaModel &model,
                          const std::vector<int> &prompt, int n_predict,
                          const SamplingParams &params = {}, int eos_id = -1);

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_GENERATE_H_
