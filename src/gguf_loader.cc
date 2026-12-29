#include "../include/mini-llama/gguf_loader.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "../include/mini-llama/gguf.h"
#include "../include/mini-llama/validation.h"

namespace mini_llama {
namespace {

const GgufValue* FindMetadata(const GgufContent& file, std::string_view key) {
  for (const auto& kv : file.metadata) {
    if (kv.key.View() == key) {
      return &kv.value;
    }
  }
  return nullptr;
}

template <class T>
const T& Metadata(const GgufContent& file, const std::string& key) {
  const auto* value = FindMetadata(file, key);
  if (!value) {
    throw std::runtime_error("missing GGUF metadata " + key);
  }
  const auto* result = std::get_if<T>(value);
  if (!result) {
    throw std::runtime_error("wrong GGUF metadata type for " + key);
  }
  return *result;
}

int ReadSize(const GgufContent& file, const std::string& key) {
  return validation::PositiveInt(Metadata<uint32_t>(file, key), key);
}

float ReadPositiveFloat(const GgufContent& file, const std::string& key) {
  return validation::PositiveFloat(Metadata<float>(file, key), key);
}

int VocabSize(const GgufContent& file, const std::string& prefix) {
  const auto key = prefix + "vocab_size";
  if (FindMetadata(file, key)) {
    return ReadSize(file, key);
  }

  // Qwen2 的词表大小由词嵌入矩阵的行数给出。
  for (const auto& info : file.tensors_info) {
    if (info.key.View() == "token_embd.weight" && info.dimensions.size() == 2) {
      return validation::PositiveInt(info.dimensions[1], "token_embd.weight");
    }
  }
  throw std::runtime_error("missing or invalid token_embd.weight");
}

ModelConfig LoadModelConfig(const GgufContent& file) {
  const auto arch = Metadata<GgufString>(file, "general.architecture").View();
  if (arch != "qwen2" && arch != "llama") {
    throw std::runtime_error("unsupported GGUF architecture " +
                             std::string(arch));
  }

  const auto prefix = std::string(arch) + ".";
  ModelConfig c;
  c.vocab_size = VocabSize(file, prefix);
  c.dim = ReadSize(file, prefix + "embedding_length");
  c.hidden_dim = ReadSize(file, prefix + "feed_forward_length");
  c.n_layers = ReadSize(file, prefix + "block_count");
  c.n_heads = ReadSize(file, prefix + "attention.head_count");
  c.n_kv_heads = ReadSize(file, prefix + "attention.head_count_kv");
  c.max_seq_len = ReadSize(file, prefix + "context_length");
  c.rope_theta = ReadPositiveFloat(file, prefix + "rope.freq_base");
  c.rms_norm_eps =
      ReadPositiveFloat(file, prefix + "attention.layer_norm_rms_epsilon");
  c.rope_type = arch == "qwen2" ? RopeType::kNeoX : RopeType::kNormal;
  if (c.dim % c.n_heads || c.n_heads % c.n_kv_heads) {
    throw std::runtime_error("inconsistent GGUF attention head counts");
  }
  c.head_dim = c.dim / c.n_heads;
  if (c.head_dim % 2) {
    throw std::runtime_error("odd GGUF rotary head dimension");
  }
  return c;
}

class GgufWeightLoader {
 public:
  explicit GgufWeightLoader(const GgufContent& file) : file_(file) {
    for (const auto& info : file.tensors_info) {
      tensors_.emplace(info.key.View(), &info);
    }
  }

  QuantizedTensor Load(const std::string& name, std::vector<int> shape) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      throw std::runtime_error("missing GGUF weight " + name);
    }
    return Bind(*it->second, std::move(shape));
  }

  QuantizedTensor LoadOptional(const std::string& name,
                               std::vector<int> shape) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
      return {};
    }
    return Bind(*it->second, std::move(shape));
  }

 private:
  QuantizedTensor Bind(const GgufTensorInfo& info,
                       std::vector<int> shape) const {
    // GGUF 把行宽放在第一维。反向核对模型形状，权重字节保持原序。
    const auto& dims = info.dimensions;
    if (!std::equal(
            dims.begin(), dims.end(), shape.rbegin(), shape.rend(),
            [](uint64_t a, int b) { return a == static_cast<uint64_t>(b); })) {
      throw std::runtime_error("wrong GGUF shape for " +
                               std::string(info.key.View()));
    }

    // Reader 已检查数据区边界。别名指针指向权重起点，共享整份映射。
    std::shared_ptr<const std::byte> data(file_.context.base,
                                          file_.raw_data + info.offset);
    return QuantizedTensor::FromMapped(static_cast<GgmlType>(info.type),
                                       std::move(shape), std::move(data),
                                       info.byte_size);
  }

  const GgufContent& file_;
  std::unordered_map<std::string_view, const GgufTensorInfo*> tensors_;
};

LayerWeights LoadLayer(const GgufWeightLoader& weights, const ModelConfig& c,
                       int index) {
  const auto prefix = "blk." + std::to_string(index) + ".";
  const int q_dim = c.n_heads * c.head_dim;
  const int kv_dim = c.n_kv_heads * c.head_dim;

  LayerWeights w;
  w.attention_norm = weights.Load(prefix + "attn_norm.weight", {c.dim});
  w.wq = weights.Load(prefix + "attn_q.weight", {q_dim, c.dim});
  w.wk = weights.Load(prefix + "attn_k.weight", {kv_dim, c.dim});
  w.wv = weights.Load(prefix + "attn_v.weight", {kv_dim, c.dim});
  w.bq = weights.LoadOptional(prefix + "attn_q.bias", {q_dim});
  w.bk = weights.LoadOptional(prefix + "attn_k.bias", {kv_dim});
  w.bv = weights.LoadOptional(prefix + "attn_v.bias", {kv_dim});
  w.wo = weights.Load(prefix + "attn_output.weight", {c.dim, q_dim});

  w.ffn_norm = weights.Load(prefix + "ffn_norm.weight", {c.dim});
  w.w_gate = weights.Load(prefix + "ffn_gate.weight", {c.hidden_dim, c.dim});
  w.w_up = weights.Load(prefix + "ffn_up.weight", {c.hidden_dim, c.dim});
  w.w_down = weights.Load(prefix + "ffn_down.weight", {c.dim, c.hidden_dim});
  return w;
}

MiniLlamaModel BuildModel(const GgufContent& file) {
  MiniLlamaModel model;
  model.config = LoadModelConfig(file);
  const auto& c = model.config;
  const GgufWeightLoader weights(file);

  model.token_embedding =
      weights.Load("token_embd.weight", {c.vocab_size, c.dim});
  for (int i = 0; i < c.n_layers; ++i) {
    model.layers.push_back(LoadLayer(weights, c, i));
  }
  model.final_norm = weights.Load("output_norm.weight", {c.dim});
  model.lm_head = weights.LoadOptional("output.weight", {c.vocab_size, c.dim});
  if (model.lm_head.Empty()) {
    model.lm_head = model.token_embedding;
  }
  return model;
}

}  // namespace

MiniLlamaModel LoadGgufModel(const std::string& path) {
  GgufContent file;
  MapGGufFile(path, file.context);
  InitGgufContent(file);
  return BuildModel(file);
}

}  // namespace mini_llama
