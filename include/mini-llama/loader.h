// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_LOADER_H_
#define INCLUDE_MINI_LLAMA_LOADER_H_

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include "model_weights.h"

namespace mini_llama {
struct TensorInfo {
  std::string name;
  std::vector<int> shape;
  std::string dtype;
  std::size_t offset;
  std::size_t byte_size;
};

struct TokenizerInfo {
  std::string type = "ascii";
  std::string path;
  int bos_id = 1;
  int eos_id = 2;
  int unk_id = 0;
};

struct ModelManifest {
  ModelConfig config;
  TokenizerInfo tokenizer;
  std::vector<TensorInfo> tensors;
};

// Parse model.json into a manifest (config + tensor metadata).
// Throws std::runtime_error when the manifest is incomplete or inconsistent.
ModelManifest ParseManifest(const std::string &config_path);

// Load model weights by looking up tensors in the manifest by name.
ModelWeights LoadModel(const std::string &config_path,
                         const std::string &weights_path);

// Inspect and print model metadata without loading weights.
bool InspectModel(const std::string &config_path);

} // namespace mini_llama

#endif