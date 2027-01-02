#ifndef INCLUDE_MINI_LLAMA_FORWARD_H_
#define INCLUDE_MINI_LLAMA_FORWARD_H_

#include <vector>

#include "kv_cache.h"
#include "model.h"

namespace mini_llama {

// 单层、单个 token 的 CPU 注意力。Q、K 已应用 RoPE。
// Q 和输出为 [n_heads, head_dim]，K、V 为 [n_kv_heads, head_dim]。
// 调用前缓存中应有本层 [0, pos) 的历史，函数写入并使用当前位置的 K、V。
Tensor AttentionForward(const Tensor &q, const Tensor &k, const Tensor &v,
                        int pos, int layer, KVCache &kv_cache);

// 输入、输出均为 [dim]。同一 token 的所有层使用相同的 pos。
Tensor ForwardLayer(const Tensor &x, const CpuLayerWeights &weights,
                    const ModelConfig &config, int pos, int layer,
                    KVCache &kv_cache);

// 处理位置 pos 的 token，返回下一个 token 的词表分数 [vocab_size]。
Tensor ForwardToken(const MiniLlamaModel &model, int token, int pos,
                    KVCache &kv_cache);

// 从 start_pos 起连续写入 KV，只返回最后一个位置的词表分数。
Tensor ForwardBatch(const MiniLlamaModel &model, const std::vector<int> &tokens,
                    int start_pos, KVCache &kv_cache);

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_FORWARD_H_
