#include "../include/mini-llama/loader.h"
#include "../include/mini-llama/json.hpp"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace mini_llama {
namespace {

ModelConfig ParseConfigJson(const Json &config) {
  ModelConfig c;
  config.at("vocab_size").get_to(c.vocab_size);
  config.at("dim").get_to(c.dim);
  config.at("hidden_dim").get_to(c.hidden_dim);
  config.at("n_layers").get_to(c.n_layers);
  config.at("n_heads").get_to(c.n_heads);
  config.at("n_kv_heads").get_to(c.n_kv_heads);
  config.at("max_seq_len").get_to(c.max_seq_len);
  config.at("rope_theta").get_to(c.rope_theta);
  config.at("rms_norm_eps").get_to(c.rms_norm_eps);

  if (c.n_heads <= 0 || c.dim % c.n_heads != 0) {
    throw std::runtime_error("invalid n_heads for dim");
  }
  c.head_dim = c.dim / c.n_heads;
  return c;
}

TokenizerInfo ParseTokenizerJson(const Json &tokenizer) {
  TokenizerInfo info;
  tokenizer.at("path").get_to(info.path);
  tokenizer.at("type").get_to(info.type);
  tokenizer.at("bos_id").get_to(info.bos_id);
  tokenizer.at("eos_id").get_to(info.eos_id);
  tokenizer.at("unk_id").get_to(info.unk_id);
  return info;
}

std::vector<TensorInfo> ParseTensorJson(const Json &tensors) {
  if (!tensors.is_array()) {
    throw std::runtime_error("expected tensors array");
  }

  std::vector<TensorInfo> result;
  result.reserve(tensors.size());
  for (const auto &item : tensors) {
    auto &info = result.emplace_back();
    item.at("name").get_to(info.name);
    item.at("dtype").get_to(info.dtype);
    item.at("offset").get_to(info.offset);
    item.at("byte_size").get_to(info.byte_size);
    item.at("shape").get_to(info.shape);

    const auto &shape = info.shape;
    if (shape.empty() ||
        std::any_of(shape.begin(), shape.end(), [](int d) { return d <= 0; })) {
      throw std::runtime_error("invalid shape for " + info.name);
    }
  }
  return result;
}

} // namespace

ModelManifest ParseManifest(const std::string &config_path) {
  const auto root = Json::parse_file(config_path);
  ModelManifest manifest;
  manifest.config = ParseConfigJson(root.at("config"));
  manifest.tokenizer = ParseTokenizerJson(root.at("tokenizer"));
  manifest.tensors = ParseTensorJson(root.at("tensors"));
  if (manifest.tensors.empty()) {
    throw std::runtime_error("empty tensors array");
  }
  return manifest;
}

bool InspectModel(const std::string &config_path) {
  ModelManifest manifest;
  try {
    manifest = ParseManifest(config_path);
  } catch (const std::exception &e) {
    std::cerr << "Failed to inspect model: " << e.what() << std::endl;
    return false;
  }

  const ModelConfig &c = manifest.config;
  std::cout << "=== Model Config ===" << std::endl;
  std::cout << "  vocab_size:    " << c.vocab_size << std::endl;
  std::cout << "  dim:           " << c.dim << std::endl;
  std::cout << "  hidden_dim:    " << c.hidden_dim << std::endl;
  std::cout << "  n_layers:      " << c.n_layers << std::endl;
  std::cout << "  n_heads:       " << c.n_heads << std::endl;
  std::cout << "  n_kv_heads:    " << c.n_kv_heads << std::endl;
  std::cout << "  head_dim:      " << c.head_dim << std::endl;
  std::cout << "  max_seq_len:   " << c.max_seq_len << std::endl;
  std::cout << "  rope_theta:    " << c.rope_theta << std::endl;
  std::cout << "  rms_norm_eps:  " << c.rms_norm_eps << std::endl;

  std::cout << std::endl;
  std::cout << "=== Tensors (" << manifest.tensors.size()
            << ") ===" << std::endl;

  size_t total_bytes = 0;
  for (const auto &t : manifest.tensors) {
    std::cout << "  " << t.name << std::endl;
    std::cout << "    shape:     [";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i > 0) {
        std::cout << ", ";
      }
      std::cout << t.shape[i];
    }
    std::cout << "]" << std::endl;
    std::cout << "    dtype:     " << t.dtype << std::endl;
    std::cout << "    offset:    " << t.offset << std::endl;
    std::cout << "    byte_size: " << t.byte_size << std::endl;
    total_bytes += t.byte_size;
  }

  std::cout << std::endl;
  std::cout << "=== Tokenizer ===" << std::endl;
  std::cout << "  type: " << manifest.tokenizer.type << std::endl;
  std::cout << "  path: "
            << (manifest.tokenizer.path.empty() ? "<none>"
                                                : manifest.tokenizer.path)
            << std::endl;
  std::cout << "  bos_id: " << manifest.tokenizer.bos_id << std::endl;
  std::cout << "  eos_id: " << manifest.tokenizer.eos_id << std::endl;
  std::cout << "  unk_id: " << manifest.tokenizer.unk_id << std::endl;
  std::cout << std::endl;
  std::cout << "Total tensor bytes: " << total_bytes << std::endl;
  return true;
}
} // namespace mini_llama
