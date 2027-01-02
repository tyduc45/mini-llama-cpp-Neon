#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include "mini-llama/chat.h"
#include "mini-llama/cuda/backend.h"
#include "mini-llama/cpu/backend.h"
#include "mini-llama/cuda/ops.h"
#include "mini-llama/cuda/quant_registry.h"
#include "mini-llama/cpu/forward.h"
#include "mini-llama/generate.h"
#include "mini-llama/cpu/ops.h"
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
  auto expected = Linear(x, weight.Dequantize());
  const auto input = CudaTensor::Upload(x);
  MINI_LLAMA_ASSERT_TRUE(Close(gpu::Linear(input, device).Download(), expected));
  const auto add = Sample({3}, 41);
  const auto bias = CudaTensor::Upload(add);
  for (int j = 0; j < 3; ++j) {
    expected.data[j] += add.data[j];
  }
  MINI_LLAMA_ASSERT_THROWS_WITH(gpu::Linear(input, device, &input),
                                std::invalid_argument, "shape");
  return Close(gpu::Linear(input, device, &bias).Download(), expected);
}

bool WriteWideKV() {
  // 每行 3 * 64 = 192 个元素，覆盖写入循环的第二次迭代。
  KVCache host(2, 2, 3, 64);
  gpu::CudaKVCache cache(2, 2, 3, 64);
  for (int layer = 0; layer < 2; ++layer) {
    for (int pos = 0; pos < 2; ++pos) {
      const auto k = Sample({3, 64}, layer * 2 + pos + 1);
      const auto v = Sample({3, 64}, layer * 2 + pos + 5);
      host.Write(layer, pos, k, v);
      cache.Write(layer, pos, CudaTensor::Upload(k), CudaTensor::Upload(v));
    }
  }
  const auto wrong = CudaTensor::Upload(Sample({2, 64}, 1));
  MINI_LLAMA_ASSERT_THROWS_WITH(cache.Write(0, 0, wrong, wrong),
                                std::invalid_argument, "shape");
  MINI_LLAMA_ASSERT_EQ(host.keys.data, cache.keys().Download().data);
  MINI_LLAMA_ASSERT_EQ(host.values.data, cache.values().Download().data);
  return true;
}

bool AttentionCrossesSharedLimit() {
  constexpr int length = 129;
  constexpr int dim = 160;
  KVCache host(1, length, 2, dim);
  gpu::CudaKVCache device(1, length, 2, dim);
  for (int pos = 0; pos < length; ++pos) {
    const auto k = Sample({2, dim}, pos + 2);
    const auto v = Sample({2, dim}, pos + 3);
    device.Write(0, pos, CudaTensor::Upload(k), CudaTensor::Upload(v));
    if (pos < 126) {
      host.Write(0, pos, k, v);
      continue;
    }
    const auto q = Sample({4, dim}, pos + 1);
    const auto actual = gpu::Attention(CudaTensor::Upload(q), device, 0, pos);
    MINI_LLAMA_ASSERT_TRUE(Close(actual.Download(),
                                 AttentionForward(q, k, v, pos, 0, host)));
  }
  return true;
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

ModelWeights Tiny(RopeType type) {
  ModelWeights m;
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
    const auto weights = Tiny(type);
    const auto host = CpuBackend::Prepare(weights);
    const auto device = CudaBackend::Prepare(weights);
    static_assert(!std::is_constructible_v<MiniLLamaEngine<CpuBackend>,
                                           const gpu::CudaModel&>);
    static_assert(!std::is_constructible_v<MiniLLamaEngine<CudaBackend>,
                                           const MiniLlamaModel&>);
    KVCache cpu(2, 6, 1, 4);
    gpu::CudaKVCache gpu_cache(2, 6, 1, 4);
    const std::vector<int> prompt{1, 2, 3, 4};
    auto expected = ForwardBatch(host, prompt, 0, cpu);
    auto actual = gpu::ForwardBatch(device, prompt, 0, gpu_cache);
    MINI_LLAMA_ASSERT_TRUE(Close(expected, actual));
    MiniLLamaEngine<CudaBackend> engine(device);
    ChatSession<CudaBackend> session(engine);
    std::vector<int> streamed;
    const auto first = engine.Generate(
        {1, 2}, {2, -1, [&](int token) { streamed.push_back(token); }});
    MINI_LLAMA_ASSERT_EQ(first, streamed);
    const std::vector<int> next{1, 2, first[0], first[1], 7};
    MINI_LLAMA_ASSERT_EQ(engine.Generate(next, {3}), Generate(host, next, 3));
    MINI_LLAMA_ASSERT_EQ(engine.GetStats().decode_tokens, 2);
    MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 3);
    MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 5);
    MINI_LLAMA_ASSERT_EQ(engine.Generate(prompt, {3}), Generate(device, prompt, 3));
    session.Clear();
    engine.Generate(prompt, {1});
    MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 0);
  }
  return true;
}

bool GenerateOnBothBackends() {
  const auto weights = Tiny(RopeType::kNeoX);
  const auto cpu = CpuBackend::Prepare(weights);
  const auto gpu = CudaBackend::Prepare(weights);
  const std::vector<int> prompt{1, 2, 3};
  const auto expected = Generate<CpuBackend>(cpu, prompt, 3);
  MINI_LLAMA_ASSERT_EQ(Generate<CudaBackend>(gpu, prompt, 3), expected);
  MINI_LLAMA_ASSERT_EQ(Generate(gpu, prompt, 3, {}, expected.front()).size(), 1u);
  const SamplingParams params{0.7f, 3, 42};
  MiniLLamaEngine<CudaBackend> engine(gpu, params);
  MINI_LLAMA_ASSERT_EQ(Generate(gpu, prompt, 3, params), engine.Generate(prompt, {3}));
  return true;
}

struct CudaTests {
  CudaTests() {
    RegistryTest("cuda_buffer_tensor", BufferAndTensor);
    RegistryTest("cuda_quantized_ops", QuantizedOps);
    RegistryTest("cuda_write_wide_kv", WriteWideKV);
    RegistryTest("cuda_attention_growth", AttentionAndGrowth);
    RegistryTest("cuda_attention_shared_limit", AttentionCrossesSharedLimit);
    RegistryTest("cuda_forward_chat", ForwardAndChat);
    RegistryTest("cuda_generate", GenerateOnBothBackends);
  }
} tests;
}  // namespace
