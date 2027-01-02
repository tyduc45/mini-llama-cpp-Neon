#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>

#include "mini-llama/gguf.h"
#include "mini-llama/gguf_loader.h"

namespace mini_llama {
namespace {

using Weights = std::map<std::string, const QuantizedTensor*>;

// 从模型字段反查文件名，独立于 Loader 的查找和绑定过程。
Weights CollectWeights(const ModelWeights& model, bool tied) {
  Weights weights{{"token_embd.weight", &model.token_embedding},
                  {"output_norm.weight", &model.final_norm}};
  if (tied) {
    if (model.lm_head.Data() != model.token_embedding.Data() ||
        model.lm_head.Shape() != model.token_embedding.Shape() ||
        model.lm_head.Type() != model.token_embedding.Type() ||
        model.lm_head.ByteSize() != model.token_embedding.ByteSize()) {
      throw std::runtime_error("output does not share the embedding");
    }
  } else {
    weights["output.weight"] = &model.lm_head;
  }

  for (std::size_t i = 0; i < model.layers.size(); ++i) {
    const auto prefix = "blk." + std::to_string(i) + ".";
    const auto& w = model.layers[i];
    weights[prefix + "attn_norm.weight"] = &w.attention_norm;
    weights[prefix + "attn_q.weight"] = &w.wq;
    weights[prefix + "attn_k.weight"] = &w.wk;
    weights[prefix + "attn_v.weight"] = &w.wv;
    weights[prefix + "attn_output.weight"] = &w.wo;
    weights[prefix + "ffn_norm.weight"] = &w.ffn_norm;
    weights[prefix + "ffn_up.weight"] = &w.w_up;
    weights[prefix + "ffn_gate.weight"] = &w.w_gate;
    weights[prefix + "ffn_down.weight"] = &w.w_down;
    if (!w.bq.Empty()) {
      weights[prefix + "attn_q.bias"] = &w.bq;
    }
    if (!w.bk.Empty()) {
      weights[prefix + "attn_k.bias"] = &w.bk;
    }
    if (!w.bv.Empty()) {
      weights[prefix + "attn_v.bias"] = &w.bv;
    }
  }
  return weights;
}

void VerifyWeight(const QuantizedTensor& weight, const GgufTensorInfo& info,
                  const std::byte* expected) {
  const auto name = std::string(info.key.View());
  weight.ValidateStorage();
  if (!weight.IsMapped() || weight.Type() != static_cast<GgmlType>(info.type) ||
      weight.ByteSize() != info.byte_size) {
    throw std::runtime_error("storage mismatch for " + name);
  }

  const auto& shape = weight.Shape();
  const std::vector<uint64_t> dims(shape.rbegin(), shape.rend());
  if (dims != info.dimensions) {
    throw std::runtime_error("shape mismatch for " + name);
  }

  const auto rows = weight.NumElements() / dims.front();
  const auto stride = info.byte_size / rows;
  if (weight.RowData(0) != weight.Data() ||
      weight.RowData(rows - 1) != weight.Data() + (rows - 1) * stride) {
    throw std::runtime_error("row offset mismatch for " + name);
  }
  if (std::memcmp(weight.Data(), expected, info.byte_size) != 0) {
    throw std::runtime_error("byte mismatch for " + name);
  }
}

void VerifyModel(const std::string& path, bool dump_q8) {
  // Loader 的局部读上下文已销毁，再映射一次原文件作为对照。
  const auto model = LoadGgufModel(path);
  GgufContent file;
  MapGGufFile(path, file.context);
  InitGgufContent(file);

  const auto& infos = file.tensors_info;
  const bool tied = std::none_of(infos.begin(), infos.end(), [](const auto& t) {
    return t.key.View() == "output.weight";
  });
  auto weights = CollectWeights(model, tied);
  uint64_t bytes = 0, elements = 0;
  std::size_t quantized = 0;
  std::uintptr_t base = 0;
  for (const auto& info : infos) {
    const std::string name(info.key.View());
    auto it = weights.find(name);
    if (it == weights.end()) {
      throw std::runtime_error("unbound GGUF weight " + name);
    }
    const auto& weight = *it->second;
    VerifyWeight(weight, info, file.raw_data + info.offset);
    const auto address = reinterpret_cast<std::uintptr_t>(weight.Data());
    if (!base) {
      base = address - info.offset;
    }
    if (address != base + info.offset) {
      throw std::runtime_error("mapping offset mismatch for " + name);
    }
    bytes += weight.ByteSize();
    elements += weight.NumElements();
    quantized += weight.IsQuantized();
    if (dump_q8 && weight.Type() == GgmlType::kQ8_0) {
      const Tensor decoded = weight.Dequantize();
      std::cout.write(reinterpret_cast<const char*>(decoded.data.data()),
                      decoded.size() * sizeof(float));
      if (!std::cout) {
        throw std::runtime_error("failed to write decoded weights");
      }
    }
    weights.erase(it);
  }
  if (!weights.empty()) {
    throw std::runtime_error("unexpected model weight " +
                             weights.begin()->first);
  }

  const auto& c = model.config;
  auto& report = dump_q8 ? std::cerr : std::cout;
  report << "Layers: " << model.layers.size() << "  dim: " << c.dim
         << "  hidden: " << c.hidden_dim << "  vocab: " << c.vocab_size
         << "\nHeads: " << c.n_heads << "  KV heads: " << c.n_kv_heads
         << "  head dim: " << c.head_dim << "  context: " << c.max_seq_len
         << "\nOutput: " << (tied ? "shared with token embedding" : "separate")
         << "\nVerified " << infos.size() << " weights (" << quantized
         << " quantized, " << infos.size() - quantized << " scalar), "
         << elements << " elements, " << bytes << " bytes\n";
}

}  // namespace
}  // namespace mini_llama

int main(int argc, char** argv) {
  const bool dump_q8 = argc == 3 && std::string(argv[2]) == "--dump-q8";
  if (argc != 2 && !dump_q8) {
    std::cerr << "Usage: verify_gguf_weights <model.gguf> [--dump-q8]\n";
    return 2;
  }
  try {
    mini_llama::VerifyModel(argv[1], dump_q8);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
