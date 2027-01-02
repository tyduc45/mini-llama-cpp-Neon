#include "gguf_fixture.h"
#include "mini-llama/cpu/backend.h"
#include "mini-llama/gguf_loader.h"
#include "test_main.h"

namespace mini_llama {
namespace {

void WriteConfig(GgufFixture& f, uint32_t heads) {
  f.String("general.architecture");
  f.Write(GgufValueType::kString);
  f.String("qwen2");
  auto size = [&](std::string_view key, uint32_t value) {
    f.String(key);
    f.Write(GgufValueType::kUint32);
    f.Write(value);
  };
  size("qwen2.block_count", 1);
  size("qwen2.embedding_length", 32);
  size("qwen2.feed_forward_length", 64);
  size("qwen2.attention.head_count", heads);
  size("qwen2.attention.head_count_kv", 1);
  size("qwen2.context_length", 128);
  f.String("qwen2.rope.freq_base");
  f.Write(GgufValueType::kFloat32);
  f.Write(1000000.0f);
  f.String("qwen2.attention.layer_norm_rms_epsilon");
  f.Write(GgufValueType::kFloat32);
  f.Write(1e-6f);
}

// 文件离开作用域即删除，返回的模型必须能独立保留映射。
ModelWeights LoadFixture(bool tied, uint32_t heads = 2,
                           std::string_view norm = "output_norm.weight") {
  GgufFixture f(tied ? 12 : 13, 9);
  WriteConfig(f, heads);
  uint64_t offset = 0;
  auto weight = [&](std::string_view name, std::vector<uint64_t> dims,
                    GgmlType type = GgmlType::kQ8_0) {
    f.String(name);
    f.Write(static_cast<uint32_t>(dims.size()));
    for (auto dim : dims) {
      f.Write(dim);
    }
    f.Write(type);
    f.Write(offset);
    offset = GetDataOffset(offset + TensorBytes(type, dims), 32);
  };
  weight("token_embd.weight", {32, 3});
  weight("blk.0.attn_q.weight", {32, 32});
  weight("blk.0.attn_k.weight", {32, 16});
  weight("blk.0.attn_v.weight", {32, 16});
  weight("blk.0.attn_k.bias", {16}, GgmlType::kF32);
  weight("blk.0.attn_output.weight", {32, 32});
  weight("blk.0.attn_norm.weight", {32}, GgmlType::kF32);
  weight("blk.0.ffn_gate.weight", {32, 64});
  weight("blk.0.ffn_up.weight", {32, 64});
  weight("blk.0.ffn_down.weight", {64, 32});
  weight("blk.0.ffn_norm.weight", {32}, GgmlType::kF32);
  weight(norm, {32}, GgmlType::kF32);
  if (!tied) {
    weight("output.weight", {32, 3});
  }

  const auto data = GetDataOffset(f.out.tellp(), 32);
  f.out.seekp(data);
  f.Write<uint8_t>(42);
  f.out.seekp(data + 34);
  f.Write<uint16_t>(0x3800);
  f.Write<int8_t>(-8);
  f.out.seekp(data + offset - 1);
  f.Write<uint8_t>(0);
  f.out.close();
  return LoadGgufModel(f.path);
}

bool LoadMappedModel() {
  const auto model = LoadFixture(true);
  const auto& c = model.config;
  MINI_LLAMA_ASSERT_EQ(c.rope_type, RopeType::kNeoX);
  MINI_LLAMA_ASSERT_EQ(c.rope_theta, 1000000.0f);
  MINI_LLAMA_ASSERT_EQ(c.rms_norm_eps, 1e-6f);
  MINI_LLAMA_ASSERT_EQ(c.head_dim, 16);
  MINI_LLAMA_ASSERT_EQ(c.vocab_size, 3);
  MINI_LLAMA_ASSERT_EQ(model.layers.size(), 1u);
  const auto& w = model.layers.front();
  MINI_LLAMA_ASSERT_EQ(w.wk.Shape(), std::vector<int>({16, 32}));
  MINI_LLAMA_ASSERT_EQ(w.wk.Type(), GgmlType::kQ8_0);
  MINI_LLAMA_ASSERT_EQ(w.wk.ByteSize(), 16u * 34);
  MINI_LLAMA_ASSERT_EQ(w.bk.Type(), GgmlType::kF32);
  MINI_LLAMA_ASSERT_TRUE(w.bk.IsMapped() && w.bv.Empty() && w.bq.Empty());
  MINI_LLAMA_ASSERT_EQ(model.lm_head.Data(), model.token_embedding.Data());
  MINI_LLAMA_ASSERT_EQ(model.lm_head.Data()[0], std::byte{42});
  return true;
}

bool PrepareMappedWeights() {
  const auto src = LoadFixture(true);
  const auto cpu = CpuBackend::Prepare(src);
  MINI_LLAMA_ASSERT_TRUE(src.lm_head.IsQuantized());
  MINI_LLAMA_ASSERT_EQ(cpu.token_embedding.Data(), src.token_embedding.Data());
  MINI_LLAMA_ASSERT_EQ(cpu.lm_head.shape, src.lm_head.Shape());
  MINI_LLAMA_ASSERT_TRUE(cpu.layers.at(0).bq.data.empty());
  MINI_LLAMA_ASSERT_EQ(cpu.layers.at(0).bk.data, src.layers.at(0).bk.Dequantize().data);
  MINI_LLAMA_ASSERT_EQ(cpu.token_embedding.ReadRow(1).at1(0), -4.0f);
  for (int i = 0; i < cpu.config.vocab_size; ++i) {
    const auto input = cpu.token_embedding.ReadRow(i);
    for (int j = 0; j < cpu.config.dim; ++j) {
      MINI_LLAMA_ASSERT_EQ(input.at1(j), cpu.lm_head.at2(i, j));
    }
  }
  return true;
}

bool SeparateOutput() {
  auto model = LoadFixture(false);
  MINI_LLAMA_ASSERT_TRUE(model.lm_head.Data() != model.token_embedding.Data());
  auto embedding = model.token_embedding;
  model = ModelWeights{};
  MINI_LLAMA_ASSERT_EQ(embedding.Data()[0], std::byte{42});
  return true;
}

bool RejectInvalidModel() {
  MINI_LLAMA_ASSERT_THROWS_WITH(LoadFixture(true, 0), std::runtime_error,
                                "head_count");
  MINI_LLAMA_ASSERT_THROWS_WITH(LoadFixture(true, 3), std::runtime_error,
                                "inconsistent");
  MINI_LLAMA_ASSERT_THROWS_WITH(LoadFixture(true, 4), std::runtime_error,
                                "attn_k.weight");
  MINI_LLAMA_ASSERT_THROWS_WITH(LoadFixture(true, 2, "missing"),
                                std::runtime_error, "output_norm.weight");
  return true;
}

struct LoaderTests {
  LoaderTests() {
    RegistryTest("gguf_loader_mapped_model", LoadMappedModel);
    RegistryTest("gguf_loader_prepare_cpu", PrepareMappedWeights);
    RegistryTest("gguf_loader_separate_output", SeparateOutput);
    RegistryTest("gguf_loader_invalid_model", RejectInvalidModel);
  }
} loader_tests;

}  // namespace
}  // namespace mini_llama
