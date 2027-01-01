#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "mini-llama/chat.h"
#include "mini-llama/cuda/forward.h"
#include "mini-llama/cuda/ops.h"
#include "mini-llama/cuda/quant_registry.h"
#include "mini-llama/forward.h"
#include "mini-llama/generate.h"
#include "mini-llama/ops.h"
#include "mini-llama/quantized_block.h"
#include "test_main.h"

namespace {
using namespace mini_llama;
namespace gpu = mini_llama::cuda;
using gpu::CudaTensor;

bool Close(const Tensor& a, const Tensor& b) {
  MINI_LLAMA_ASSERT_EQ(a.shape, b.shape);
  for (std::size_t i = 0; i < a.size(); ++i) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(a.data[i]) && std::isfinite(b.data[i]));
    MINI_LLAMA_ASSERT_NEAR(a.data[i], b.data[i], 1e-5f);
  }
  return true;
}

Tensor Sample(const std::vector<int>& shape, int seed) {
  Tensor out(shape);
  for (float& x : out.data) {
    seed = (seed * 17 + 3) % 101;
    x = (seed - 50) / 100.0f;
  }
  return out;
}

bool BufferAndTensor() {
  static_assert(!std::is_copy_constructible_v<gpu::CudaDeviceBuffer>);
  static_assert(std::is_nothrow_move_assignable_v<gpu::CudaDeviceBuffer>);
  gpu::CudaDeviceBuffer src(sizeof(int));
  int n = 42;
  src.Upload(&n, sizeof(n));
  gpu::CudaDeviceBuffer dst(16);
  dst = std::move(src);
  MINI_LLAMA_ASSERT_EQ(src.bytes(), 0u);
  n = 0;
  dst.Download(&n, sizeof(n));
  MINI_LLAMA_ASSERT_EQ(n, 42);
  MINI_LLAMA_ASSERT_THROWS_WITH(dst.Upload(&n, 8), std::invalid_argument, "upload");
  auto x = Sample({3, 7}, 11);
  auto tensor = CudaTensor::Upload(x);
  MINI_LLAMA_ASSERT_THROWS_WITH(tensor.Reshape({20}), std::invalid_argument, "reshape");
  tensor.Reshape({21});
  x.shape = {21};
  return Close(tensor.Download(), x);
}

bool QuantizedOps() {
  auto blocks = std::make_shared<std::vector<BlockQ80>>(6);
  for (int i = 0; i < 6; ++i) {
    auto& block = (*blocks)[i];
    block.scale = i % 2 ? 0x3000 : 0x3400;
    for (int j = 0; j < 32; ++j) {
      block.weights[j] = (j * 3 + i) % 13 - 6;
    }
  }
  std::shared_ptr<const std::byte> bytes(
      blocks, reinterpret_cast<const std::byte*>(blocks->data()));
  auto weight = QuantizedTensor::FromMapped(GgmlType::kQ8_0, {3, 64}, bytes,
                                             blocks->size() * sizeof(BlockQ80));
  auto vector = QuantizedTensor::FromMapped(GgmlType::kQ8_0, {64}, bytes,
                                             2 * sizeof(BlockQ80));
  auto decoded = gpu::ReadRow(gpu::CudaQuantizedTensor(vector), 0);
  MINI_LLAMA_ASSERT_TRUE(Close(decoded.Download(), weight.ReadRow(0)));
  gpu::CudaQuantizedTensor device(weight);
  MINI_LLAMA_ASSERT_EQ(device.ByteSize(), 6 * sizeof(BlockQ80));
  MINI_LLAMA_ASSERT_TRUE(Close(gpu::ReadRow(device, 2).Download(), weight.ReadRow(2)));
  MINI_LLAMA_ASSERT_THROWS_WITH(gpu::ReadRow(device, 3), std::out_of_range, "token");
  MINI_LLAMA_ASSERT_THROWS_WITH(gpu::GetQuantOps(static_cast<GgmlType>(999)),
                                std::invalid_argument, "unsupported");
  auto x = Sample({64}, 55);
  return Close(gpu::Linear(CudaTensor::Upload(x), device).Download(),
               Linear(x, weight.Dequantize()));
}

bool AttentionAndGrowth() {
  KVCache host(2, 37, 2, 6);
  gpu::CudaKVCache cache(2, 2, 2, 6);
  for (int pos = 0; pos < 37; ++pos) {
    if (pos == 2) {
      cache.Reserve(37);
    }
    for (int layer = 0; layer < 2; ++layer) {
      auto q = Sample({4, 6}, pos + layer);
      auto k = Sample({2, 6}, pos + 5 + layer);
      auto v = Sample({2, 6}, pos + 10 + layer);
      cache.Write(layer, pos, CudaTensor::Upload(k), CudaTensor::Upload(v));
      auto result = gpu::Attention(CudaTensor::Upload(q), cache, layer, pos);
      MINI_LLAMA_ASSERT_TRUE(Close(result.Download(),
                                   AttentionForward(q, k, v, pos, layer, host)));
    }
  }
  MINI_LLAMA_ASSERT_TRUE(Close(host.keys, cache.keys().Download()));
  MINI_LLAMA_ASSERT_TRUE(Close(host.values, cache.values().Download()));
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.Offset(0, 37), std::out_of_range, "position");
  return true;
}

MiniLlamaModel Tiny(RopeType type) {
  MiniLlamaModel m;
  m.config = {11, 8, 13, 2, 2, 1, 4, 64, 10000.0f, 1e-5f, type};
  m.token_embedding = QuantizedTensor(Sample({11, 8}, 1));
  m.lm_head = QuantizedTensor(Sample({11, 8}, 2));
  m.final_norm = QuantizedTensor(Tensor({8}, 1));
  for (int layer = 0; layer < 2; ++layer) {
    LayerWeights w;
    w.attention_norm = w.ffn_norm = m.final_norm;
    w.wq = QuantizedTensor(Sample({8, 8}, 3 + layer));
    w.wk = QuantizedTensor(Sample({4, 8}, 4));
    w.wv = QuantizedTensor(Sample({4, 8}, 5));
    w.wo = QuantizedTensor(Sample({8, 8}, 6));
    w.w_gate = QuantizedTensor(Sample({13, 8}, 7));
    w.w_up = QuantizedTensor(Sample({13, 8}, 8));
    w.w_down = QuantizedTensor(Sample({8, 13}, 9));
    if (layer) {
      w.bq = QuantizedTensor(Sample({8}, 10));
      w.bk = QuantizedTensor(Sample({4}, 11));
      w.bv = QuantizedTensor(Sample({4}, 12));
    }
    m.layers.push_back(std::move(w));
  }
  return m;
}

bool ForwardAndChat() {
  for (auto type : {RopeType::kNeoX, RopeType::kNormal}) {
    const auto host = Tiny(type);
    const auto device = PrepareModel(host, MiniLlamaDeviceType::kCuda);
    KVCache cpu(2, 6, 1, 4);
    gpu::CudaKVCache gpu_cache(2, 6, 1, 4);
    const std::vector<int> prompt{1, 2, 3, 4};
    auto expected = ForwardBatch(host, prompt, 0, cpu);
    auto actual = gpu::ForwardBatch(*device.cuda_weights, prompt, 0, gpu_cache);
    MINI_LLAMA_ASSERT_TRUE(Close(expected, actual));
    ChatSession session;
    std::vector<int> streamed;
    const auto first = session.GenerateTurn(device, {1, 2}, 2, -1,
                                             [&](int token) { streamed.push_back(token); });
    MINI_LLAMA_ASSERT_EQ(first, streamed);
    const std::vector<int> next{1, 2, first[0], first[1], 7};
    MINI_LLAMA_ASSERT_EQ(session.GenerateTurn(device, next, 3), Generate(host, next, 3));
    MINI_LLAMA_ASSERT_EQ(session.last_reused_tokens, 3);
    MINI_LLAMA_ASSERT_EQ(session.GenerateTurn(device, prompt, 3), Generate(device, prompt, 3));
    session.Clear();
    session.GenerateTurn(device, prompt, 1);
    MINI_LLAMA_ASSERT_EQ(session.last_reused_tokens, 0);
  }
  return true;
}

struct CudaTests {
  CudaTests() {
    RegistryTest("cuda_buffer_tensor", BufferAndTensor);
    RegistryTest("cuda_quantized_ops", QuantizedOps);
    RegistryTest("cuda_attention_growth", AttentionAndGrowth);
    RegistryTest("cuda_forward_chat", ForwardAndChat);
  }
} tests;
}  // namespace
