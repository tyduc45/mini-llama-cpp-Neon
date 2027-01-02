#pragma once

#include "mini-llama/cpu/model.h"
#include "mini-llama/tokenizer.h"

namespace mini_llama {

inline MiniLlamaModel AlphabetModel() {
  MiniLlamaModel model;
  auto &c = model.config;
  c.dim = c.hidden_dim = c.head_dim = 2;
  c.n_layers = c.n_heads = c.n_kv_heads = 1;
  c.max_seq_len = 8;
  c.vocab_size = AsciiTokenizer::kVocabSize;

  // 两个残差分支都输出零，让词表投影直接决定 a -> b -> c -> EOS。
  CpuLayerWeights w;
  w.attention_norm = w.ffn_norm = Tensor({2}, 1.0f);
  w.wq = w.wk = w.wv = w.wo = Tensor({2, 2});
  w.w_gate = w.w_up = w.w_down = Tensor({2, 2});
  model.layers = {w};
  model.final_norm = Tensor({2}, 1.0f);
  model.token_embedding = QuantizedTensor{Tensor({c.vocab_size, 2})};
  model.token_embedding.OwnedTensor().at2('a', 0) = 1;
  model.token_embedding.OwnedTensor().at2('b', 1) = 1;
  model.token_embedding.OwnedTensor().at2('c', 0) = -1;
  model.lm_head = Tensor({c.vocab_size, 2});
  model.lm_head.at2('b', 0) = 1;
  model.lm_head.at2('c', 1) = 1;
  model.lm_head.at2(AsciiTokenizer().eos_id(), 0) = -1;
  return model;
}

}  // namespace mini_llama
