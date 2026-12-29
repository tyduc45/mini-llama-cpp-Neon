#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "mini-llama/forward.h"
#include "mini-llama/gguf_loader.h"
#include "mini-llama/ops.h"

namespace mini_llama {
namespace {

std::vector<int> ParseTokens(int argc, char** argv) {
  std::vector<int> tokens;
  for (int i = 3; i < argc; ++i) {
    std::string_view text(argv[i]);
    int id;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, id);
    if (result.ec != std::errc{} || result.ptr != end || id < 0) {
      throw std::invalid_argument("invalid token id " + std::string(text));
    }
    tokens.push_back(id);
  }
  return tokens;
}

void DumpLogits(const Tensor& logits, const std::filesystem::path& dir,
                int pos) {
  const auto path = dir / ("logits_step" + std::to_string(pos) + ".bin");
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(logits.data.data()),
            logits.size() * sizeof(float));
  out.close();
  if (!out) {
    throw std::runtime_error("failed to write " + path.string());
  }
}

void RunForward(const std::string& path, const std::filesystem::path& dir,
                const std::vector<int>& tokens) {
  const auto model = LoadGgufModel(path);
  const auto device = MiniLlamaDeviceType::kCpu;
  const auto cpu_model = PrepareModel(model, device);
  const auto& c = cpu_model.config;
  if (tokens.size() > static_cast<std::size_t>(c.max_seq_len)) {
    throw std::invalid_argument("input exceeds context length");
  }

  std::filesystem::create_directories(dir);
  const int length = static_cast<int>(tokens.size());
  KVCache cache(c.n_layers, length, c.n_kv_heads, c.head_dim);
  for (int pos = 0; pos < length; ++pos) {
    const Tensor logits = ForwardToken(cpu_model, tokens[pos], pos, cache);
    DumpLogits(logits, dir, pos);
    std::cout << "step " << pos << " token " << tokens[pos] << " next "
              << ArgMax(logits) << '\n';
  }
}

}  // namespace
}  // namespace mini_llama

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: verify_qwen2_forward <model.gguf> <output-dir> <id> "
                 "[id ...]\n";
    return 2;
  }
  try {
    mini_llama::RunForward(argv[1], argv[2],
                           mini_llama::ParseTokens(argc, argv));
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
