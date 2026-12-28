#include "test_main.h"
#include "test_names.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string_view>
#include <unistd.h>

namespace mini_llama {
namespace {

struct Fixture {
  char path[64] = "/tmp/mini-llama-gguf-XXXXXX";
  std::ofstream out;

  Fixture(std::uint64_t tensors, std::uint64_t entries, std::uint32_t version = 3) {
    const int fd = mkstemp(path);
    if (fd < 0)
      throw std::runtime_error("mkstemp failed");
    close(fd);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    out << "GGUF";
    Write(version);
    Write(tensors);
    Write(entries);
  }

  ~Fixture() { std::remove(path); }

  template <class T> void Write(T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
  }

  void String(std::string_view value) {
    Write<std::uint64_t>(value.size());
    out << value;
  }

  void TensorInfo(std::string_view name, std::uint64_t width,
                  GgmlType type, std::uint64_t offset) {
    String(name);
    Write<std::uint32_t>(1);
    Write(width);
    Write(type);
    Write(offset);
  }

  GgufContent Load() {
    out.flush();
    GgufContent content;
    MapGGufFile(path, content.context);
    InitGgufContent(content);
    return content;
  }
};

bool ReadMappedWeights() {
  Fixture f(2, 2);
  f.String("general.alignment");
  f.Write(GgufValueType::kUint32);
  f.Write(64u);
  f.String("tokenizer.ggml.tokens");
  f.Write(GgufValueType::kArray);
  f.Write(GgufValueType::kString);
  f.Write<std::uint64_t>(2);
  f.String("cat");
  f.String(std::string_view("a\0b", 3));
  f.String("embedding");
  f.Write(2u);
  f.Write<std::uint64_t>(32);
  f.Write<std::uint64_t>(2);
  f.Write(GgmlType::kQ8_0);
  f.Write<std::uint64_t>(0);
  f.TensorInfo("scale", 1, GgmlType::kF32, 128);
  const auto end = static_cast<std::size_t>(f.out.tellp());
  const auto base = (end + 63) / 64 * 64;
  f.out.seekp(base + 67);
  f.Write<std::uint8_t>(42);
  f.out.seekp(base + 128);
  f.Write(1.25f);

  const auto file = f.Load();
  MINI_LLAMA_ASSERT_EQ(file.header.tensor_count, 2u);
  MINI_LLAMA_ASSERT_EQ(file.header.metadata_kv_count, 2u);
  MINI_LLAMA_ASSERT_EQ(file.alignment, 64u);
  MINI_LLAMA_ASSERT_EQ(file.padding, base - end);
  MINI_LLAMA_ASSERT_EQ(file.context.pos, base);
  MINI_LLAMA_ASSERT_EQ(file.raw_data, file.context.base.get() + base);
  MINI_LLAMA_ASSERT_EQ(file.data_size, 128 + sizeof(float));
  MINI_LLAMA_ASSERT_EQ(file.metadata.size(), 2u);
  const auto &tokens = file.metadata[1];
  MINI_LLAMA_ASSERT_EQ(tokens.key.View(), "tokenizer.ggml.tokens");
  MINI_LLAMA_ASSERT_EQ(static_cast<GgufValueType>(tokens.type), GgufValueType::kArray);
  const auto &array = std::get<GgufArray>(tokens.value);
  MINI_LLAMA_ASSERT_EQ(static_cast<GgufValueType>(array.type), GgufValueType::kString);
  MINI_LLAMA_ASSERT_EQ(array.elements.size(), 2u);
  MINI_LLAMA_ASSERT_EQ(std::get<GgufString>(array.elements[1]).View(),
                       std::string_view("a\0b", 3));
  MINI_LLAMA_ASSERT_EQ(file.tensors_info.size(), 2u);
  const auto &embedding = file.tensors_info[0];
  MINI_LLAMA_ASSERT_EQ(embedding.key.View(), "embedding");
  MINI_LLAMA_ASSERT_EQ(embedding.n_dimensions, 2u);
  MINI_LLAMA_ASSERT_EQ(embedding.dimensions, (std::vector<uint64_t>{32, 2}));
  MINI_LLAMA_ASSERT_EQ(embedding.byte_size, 2u * (2 + 32));
  MINI_LLAMA_ASSERT_EQ(file.raw_data[embedding.offset + 67], std::byte{42});
  const auto &scale = file.tensors_info[1];
  MINI_LLAMA_ASSERT_EQ(scale.key.View(), "scale");
  MINI_LLAMA_ASSERT_EQ(scale.offset, 128u);
  float value = 0;
  std::memcpy(&value, file.raw_data + scale.offset, sizeof(value));
  MINI_LLAMA_ASSERT_EQ(value, 1.25f);
  return true;
}

bool LargeOffset() {
  Fixture f(1, 0, 2);
  constexpr auto offset = std::uint64_t{1} << 32;
  f.TensorInfo("x", 1, GgmlType::kF32, offset);
  // 目录结束位置为 24 + (8 + 1) + 4 + 8 + 4 + 8 = 57。用稀疏文件跨过 4 GiB。
  f.out.seekp(64 + offset);
  f.Write(2.0f);
  const auto file = f.Load();
  MINI_LLAMA_ASSERT_EQ(file.alignment, 32u);
  MINI_LLAMA_ASSERT_EQ(file.padding, 64u - 57);
  const auto &x = file.tensors_info.at(0);
  MINI_LLAMA_ASSERT_EQ(x.offset, offset);
  float value = 0;
  std::memcpy(&value, file.raw_data + x.offset, sizeof(value));
  MINI_LLAMA_ASSERT_EQ(value, 2.0f);
  return true;
}

bool ReadStepByStep() {
  Fixture f(1, 1);
  f.String("key");
  f.Write(GgufValueType::kString);
  f.String("llama");
  f.TensorInfo("x", 1, GgmlType::kF32, 0);
  f.out.flush();

  GgufReadContext context;
  MapGGufFile(f.path, context);
  MINI_LLAMA_ASSERT_EQ(context.pos, 0u);
  GgufHeader header{};
  GetGgufHeader(header, context);
  MINI_LLAMA_ASSERT_EQ(context.pos, 4u + 4 + 8 + 8);
  GgufMetadataKv kv{};
  GetGgufMetadataKv(kv, context);
  MINI_LLAMA_ASSERT_EQ(context.pos, 24u + 8 + 3 + 4 + 8 + 5);
  MINI_LLAMA_ASSERT_EQ(kv.key.View(), "key");
  MINI_LLAMA_ASSERT_EQ(std::get<GgufString>(kv.value).View(), "llama");
  GgufTensorInfo info{};
  GetGgufTensorInfo(info, context);
  MINI_LLAMA_ASSERT_EQ(context.pos, 52u + 8 + 1 + 4 + 8 + 4 + 8);
  MINI_LLAMA_ASSERT_EQ(info.key.View(), "x");
  MINI_LLAMA_ASSERT_EQ(info.dimensions.size(), info.n_dimensions);
  MINI_LLAMA_ASSERT_EQ(GetDataOffset(context.pos, 32), 96u);
  MINI_LLAMA_ASSERT_EQ(GetDataOffset(96, 32), 96u);
  MINI_LLAMA_ASSERT_THROWS_WITH(GetDataOffset(UINT64_MAX, 32),
                               std::runtime_error, "overflow");
  MINI_LLAMA_ASSERT_THROWS_WITH(f.Load(), std::runtime_error, "truncated");
  return true;
}

bool ReloadAfterSkippingArrays() {
  Fixture f(0, 2);
  f.String("nested");
  f.Write(GgufValueType::kArray);
  f.Write(GgufValueType::kArray);
  f.Write<uint64_t>(1);
  f.Write(GgufValueType::kUint32);
  f.Write<uint64_t>(2);
  f.Write(11u);
  f.Write(22u);
  f.String("general.alignment");
  f.Write(GgufValueType::kUint32);
  f.Write(64u);
  f.out.flush();

  GgufContent content;
  auto &context = content.context;
  MapGGufFile(f.path, context);
  context.skip_arrays = true;
  GetGgufHeader(content.header, context);
  GgufMetadataKv kv{};
  GetGgufMetadataKv(kv, context);
  MINI_LLAMA_ASSERT_TRUE(std::get<GgufArray>(kv.value).elements.empty());
  GetGgufMetadataKv(kv, context);
  MINI_LLAMA_ASSERT_EQ(kv.key.View(), "general.alignment");
  MINI_LLAMA_ASSERT_EQ(context.pos, context.size);

  InitGgufContent(content);
  MINI_LLAMA_ASSERT_EQ(content.metadata.size(), 2u);
  MINI_LLAMA_ASSERT_EQ(content.alignment, 64u);
  MINI_LLAMA_ASSERT_TRUE(!content.raw_data);
  const auto &outer = std::get<GgufArray>(content.metadata[0].value);
  const auto &inner = std::get<GgufArray>(outer.elements.at(0));
  MINI_LLAMA_ASSERT_EQ(std::get<uint32_t>(inner.elements.at(1)), 22u);
  return true;
}

bool PreserveContentOnFailure() {
  Fixture f(1, 0);
  f.TensorInfo("x", 1, GgmlType::kF32, 0);
  f.out.seekp(64);
  f.Write(1.0f);
  auto content = f.Load();
  const auto *data = content.raw_data;
  const auto pos = content.context.pos;

  // 只缩短解析器可见的范围，文件映射和原权重仍然有效。
  content.context.size = pos;
  MINI_LLAMA_ASSERT_THROWS_WITH(InitGgufContent(content), std::runtime_error, "range");
  MINI_LLAMA_ASSERT_EQ(content.raw_data, data);
  MINI_LLAMA_ASSERT_EQ(content.data_size, sizeof(float));
  MINI_LLAMA_ASSERT_EQ(content.context.pos, pos);
  MINI_LLAMA_ASSERT_EQ(content.tensors_info.at(0).key.View(), "x");
  return true;
}

bool RejectDuplicateNames() {
  Fixture metadata(0, 2);
  for (int i = 0; i < 2; ++i) {
    metadata.String("key");
    metadata.Write(GgufValueType::kUint32);
    metadata.Write(1u);
  }
  MINI_LLAMA_ASSERT_THROWS_WITH(metadata.Load(), std::runtime_error, "duplicate GGUF metadata");

  Fixture tensors(2, 0);
  tensors.TensorInfo("x", 1, GgmlType::kF32, 0);
  tensors.TensorInfo("x", 1, GgmlType::kF32, 32);
  MINI_LLAMA_ASSERT_THROWS_WITH(tensors.Load(), std::runtime_error, "duplicate GGUF tensor");
  return true;
}

uint64_t ReadTensorBytes(GgmlType type, std::initializer_list<uint64_t> dimensions) {
  Fixture f(1, 0);
  f.String("weights");
  f.Write(static_cast<uint32_t>(dimensions.size()));
  for (const auto dim : dimensions)
    f.Write(dim);
  f.Write(type);
  f.Write<uint64_t>(0);
  f.out.flush();

  GgufReadContext context;
  MapGGufFile(f.path, context);
  GgufHeader header{};
  GetGgufHeader(header, context);
  GgufTensorInfo info{};
  GetGgufTensorInfo(info, context);
  return info.byte_size;
}

bool QuantizedRows() {
  MINI_LLAMA_ASSERT_EQ(ReadTensorBytes(GgmlType::kQ4_0, {32}), 2u + 16);
  MINI_LLAMA_ASSERT_EQ(ReadTensorBytes(GgmlType::kQ4_1, {64, 3}),
                       3u * (64 / 32) * (2 + 2 + 16));
  MINI_LLAMA_ASSERT_EQ(ReadTensorBytes(GgmlType::kQ8_0, {64, 3, 2}),
                       (3u * 2) * (64 / 32) * (2 + 32));
  MINI_LLAMA_ASSERT_EQ(ReadTensorBytes(GgmlType::kQ4_K, {512, 2, 3, 4}),
                       (2u * 3 * 4) * (512 / 256) * 144);
  return true;
}

bool InvalidTensorRows() {
  // 总数 16 × 2 = 32，但每行只有 16 个权重，不能把两行拼成一块。
  MINI_LLAMA_ASSERT_THROWS_WITH(ReadTensorBytes(GgmlType::kQ8_0, {16, 2}),
                               std::runtime_error, "incomplete GGML block in weights");
  MINI_LLAMA_ASSERT_THROWS_WITH(ReadTensorBytes(GgmlType::kQ4_0, {0}),
                               std::runtime_error, "dimensions");
  MINI_LLAMA_ASSERT_THROWS_WITH(ReadTensorBytes(GgmlType::kF32, {1, 0}),
                               std::runtime_error, "dimensions");
  MINI_LLAMA_ASSERT_THROWS_WITH(ReadTensorBytes(GgmlType::kI8, {1, UINT64_MAX, 2}),
                               std::runtime_error, "dimensions");
  MINI_LLAMA_ASSERT_THROWS_WITH(ReadTensorBytes(GgmlType::kQ8_0, {32, UINT64_MAX}),
                               std::runtime_error, "dimensions");
  return true;
}

bool RejectUnknownTypes() {
  Fixture metadata(0, 1);
  metadata.String("unknown");
  metadata.Write(UINT32_MAX);
  MINI_LLAMA_ASSERT_THROWS_WITH(metadata.Load(), std::runtime_error, "unknown GGUF metadata");

  Fixture array(0, 1);
  array.String("unknown");
  array.Write(GgufValueType::kArray);
  array.Write(UINT32_MAX);
  array.Write<uint64_t>(0);
  MINI_LLAMA_ASSERT_THROWS_WITH(array.Load(), std::runtime_error, "unknown GGUF array");

  Fixture tensor(1, 0);
  // GGML 编号 4 已移除，不能把它解释成下一种有效类型。
  tensor.TensorInfo("x", 32, static_cast<GgmlType>(4), 0);
  MINI_LLAMA_ASSERT_THROWS_WITH(tensor.Load(), std::runtime_error, "unsupported GGML");
  return true;
}

bool BadMetadata() {
  Fixture version(0, 0, 1);
  MINI_LLAMA_ASSERT_THROWS_WITH(version.Load(), std::runtime_error, "version");
  Fixture truncated(0, 1);
  truncated.Write(UINT64_MAX);
  MINI_LLAMA_ASSERT_THROWS_WITH(truncated.Load(), std::runtime_error, "truncated");
  Fixture alignment(0, 1);
  alignment.String("general.alignment");
  alignment.Write(GgufValueType::kUint32);
  alignment.Write(0u);
  MINI_LLAMA_ASSERT_THROWS_WITH(alignment.Load(), std::runtime_error, "alignment");
  Fixture array(0, 1);
  array.String("tokens");
  array.Write(GgufValueType::kArray);
  array.Write(GgufValueType::kString);
  array.Write(UINT64_MAX);
  MINI_LLAMA_ASSERT_THROWS_WITH(array.Load(), std::runtime_error, "array length");
  return true;
}

bool BadTensors() {
  Fixture overlap(2, 0);
  overlap.TensorInfo("x", 1, GgmlType::kF32, 0);
  overlap.TensorInfo("y", 1, GgmlType::kF32, 0);
  overlap.out.seekp(96);
  overlap.Write(1.0f);
  MINI_LLAMA_ASSERT_THROWS_WITH(overlap.Load(), std::runtime_error, "overlapping");
  Fixture block(1, 0);
  block.TensorInfo("x", 31, GgmlType::kQ8_0, 0);
  MINI_LLAMA_ASSERT_THROWS_WITH(block.Load(), std::runtime_error, "block");
  Fixture overflow(1, 0);
  overflow.TensorInfo("x", UINT64_MAX, GgmlType::kF32, 0);
  MINI_LLAMA_ASSERT_THROWS_WITH(overflow.Load(), std::runtime_error, "dimensions");
  Fixture truncated(1, 0);
  truncated.TensorInfo("x", 2, GgmlType::kF32, 0);
  truncated.out.seekp(64);
  truncated.Write(1.0f);
  MINI_LLAMA_ASSERT_THROWS_WITH(truncated.Load(), std::runtime_error, "range");
  Fixture offset(1, 0);
  offset.TensorInfo("x", 1, GgmlType::kF32, UINT64_MAX - 31);
  offset.out.seekp(64);
  offset.Write(1.0f);
  MINI_LLAMA_ASSERT_THROWS_WITH(offset.Load(), std::runtime_error, "range");
  return true;
}

struct GgufTests {
  GgufTests() {
    RegistryTest("gguf_mapped_weights", ReadMappedWeights);
    RegistryTest("gguf_large_offset", LargeOffset);
    RegistryTest("gguf_step_by_step", ReadStepByStep);
    RegistryTest("gguf_reload_after_skip", ReloadAfterSkippingArrays);
    RegistryTest("gguf_preserve_on_failure", PreserveContentOnFailure);
    RegistryTest("gguf_duplicate_names", RejectDuplicateNames);
    RegistryTest("gguf_quantized_rows", QuantizedRows);
    RegistryTest("gguf_invalid_tensor_rows", InvalidTensorRows);
    RegistryTest("gguf_unknown_types", RejectUnknownTypes);
    RegistryTest("gguf_bad_metadata", BadMetadata);
    RegistryTest("gguf_bad_tensors", BadTensors);
  }
} gguf_tests;

} // namespace

} // namespace mini_llama
