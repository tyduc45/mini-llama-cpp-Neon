#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "mini-llama/cuda/forward.h"
#include "mini-llama/forward.h"
#include "mini-llama/gguf_loader.h"
#include "mini-llama/ops.h"

int main(int argc, char** argv) {
  using namespace mini_llama;
  if (argc < 3) {
    std::cerr << "Usage: verify_cuda_forward <model.gguf> <token> [token ...]\n";
    return 2;
  }
  try {
    const auto weights = LoadGgufModel(argv[1]);
    const auto cpu = PrepareModel(weights, MiniLlamaDeviceType::kCpu);
    const auto gpu = PrepareModel(weights, MiniLlamaDeviceType::kCuda);
    const auto& c = cpu.config;
    KVCache host(c.n_layers, argc - 2, c.n_kv_heads, c.head_dim);
    cuda::CudaKVCache device(c.n_layers, argc - 2, c.n_kv_heads, c.head_dim);
    for (int pos = 0; pos < argc - 2; ++pos) {
      const int token = std::stoi(argv[pos + 2]);
      const auto a = ForwardToken(cpu, token, pos, host);
      const auto b = cuda::ForwardToken(*gpu.cuda_weights, token, pos, device);
      if (a.shape != b.shape) {
        throw std::runtime_error("logit shape mismatch");
      }
      double sum = 0, max_error = 0, ab = 0, aa = 0, bb = 0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a.data[i], y = b.data[i];
        sum += std::abs(x - y);
        max_error = std::max(max_error, std::abs(x - y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
      }
      const double mean = sum / a.size();
      const double cosine = ab / std::sqrt(aa * bb);
      std::cout << "pos=" << pos << " top1=" << ArgMax(a) << "/" << ArgMax(b)
                << " max=" << max_error << " mean=" << mean << " cosine=" << cosine << '\n';
      if (!std::isfinite(mean) || !std::isfinite(cosine) || ArgMax(a) != ArgMax(b) ||
          max_error > 1e-3 || mean > 1e-4 || cosine < 0.999999) {
        return 1;
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
