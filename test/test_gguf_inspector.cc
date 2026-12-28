#include "mini-llama/gguf.h"
#include "mini-llama/gguf_inspector.h"
#include "test_main.h"

#include <sstream>
#include <string_view>

namespace mini_llama {
namespace {

GgufString Text(std::string_view text) { return {text.size(), text.data()}; }

bool MetadataPreview() {
  GgufContent content;
  using Type = GgufValueType;
  GgufArray tokens{static_cast<uint32_t>(Type::kString), {Text("hello"), Text("world")}};
  content.metadata = {
      {Text("tokens"), static_cast<uint32_t>(Type::kArray), tokens},
      {Text("template"), static_cast<uint32_t>(Type::kString), Text("a\nb\\c")},
      {Text("flag"), static_cast<uint32_t>(Type::kBool), false},
      {Text("byte"), static_cast<uint32_t>(Type::kUint8), uint8_t{65}},
  };
  content.header.metadata_kv_count = content.metadata.size();

  std::ostringstream out;
  InspectGguf(content, out);
  const auto text = out.str();
  MINI_LLAMA_ASSERT_TRUE(text.find("tokens (array): [2 x string]") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("hello") == std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("template (string): a\\nb\\\\c\n") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("flag (bool): false") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("byte (uint8): 65") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("Data offset:") == std::string::npos);
  return true;
}

bool TensorPreviewAndFullList() {
  GgufContent content;
  const auto f32 = static_cast<uint32_t>(GgmlType::kF32);
  const auto q8 = static_cast<uint32_t>(GgmlType::kQ8_0);
  for (auto name : {"a", "b", "c", "d", "e", "f"}) {
    const auto offset = content.tensors_info.size() * 32;
    content.tensors_info.push_back({Text(name), 1, {8}, f32, offset, 32});
  }
  content.tensors_info.push_back({Text("weight"), 2, {32, 2}, q8, 192, 68});
  content.header.tensor_count = content.tensors_info.size();
  content.context.pos = 384;
  content.data_size = 260;
  content.context.size = content.context.pos + content.data_size;

  std::ostringstream preview;
  InspectGguf(content, preview);
  const auto text = preview.str();
  MINI_LLAMA_ASSERT_TRUE(text.find("Stored elements: 112") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("Tensor bytes: 260") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("F32 x 6  Q8_0 x 1") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("weight") == std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(text.find("use --tensors") != std::string::npos);

  std::ostringstream full;
  InspectGguf(content, full, true);
  const auto last = "weight  Q8_0  [32, 2]  offset=192  bytes=68";
  MINI_LLAMA_ASSERT_TRUE(full.str().find(last) != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(full.str().find("use --tensors") == std::string::npos);
  return true;
}

struct GgufInspectorTests {
  GgufInspectorTests() {
    RegistryTest("gguf_inspector_metadata", MetadataPreview);
    RegistryTest("gguf_inspector_tensors", TensorPreviewAndFullList);
  }
} gguf_inspector_tests;

} // namespace
} // namespace mini_llama
