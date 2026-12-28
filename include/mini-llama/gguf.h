#ifndef INCLUDE_MINI_LLAMA_GGUF_H_
#define INCLUDE_MINI_LLAMA_GGUF_H_

#include "binary_read.h"
#include "ggml_layout.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace mini_llama {

struct GgufHeader {
  uint32_t magic;
  uint32_t version;
  uint64_t tensor_count;
  uint64_t metadata_kv_count;
};

struct GgufString {
  uint64_t len;
  const char *str;

  // 文件里的字符串没有结尾的空字符。
  std::string_view View() const { return {str, len}; }
};

// 元数据的值类型和数组的元素类型共用这套编号。
enum class GgufValueType : uint32_t {
  kUint8 = 0,
  kInt8 = 1,
  kUint16 = 2,
  kInt16 = 3,
  kUint32 = 4,
  kInt32 = 5,
  kFloat32 = 6,
  kBool = 7,
  kString = 8,
  kArray = 9,
  kUint64 = 10,
  kInt64 = 11,
  kFloat64 = 12,
};

struct GgufArray;
using GgufValue = std::variant<uint8_t, int8_t, uint16_t, int16_t, uint32_t,
                               int32_t, float, bool, GgufString, GgufArray,
                               uint64_t, int64_t, double>;

struct GgufArray {
  uint32_t type; // 元素的 GgufValueType 编号。
  std::vector<GgufValue> elements;
};

struct GgufMetadataKv {
  GgufString key;
  uint32_t type; // GgufValueType
  GgufValue value;
};

struct GgufTensorInfo {
  GgufString key;
  uint32_t n_dimensions;
  std::vector<uint64_t> dimensions;
  uint32_t type; // GgmlType
  uint64_t offset; // 相对于数据区开头的字节偏移。
  uint64_t byte_size;
};

struct GgufReadContext : BinaryReadContext {
  bool skip_arrays = false;
};

struct GgufContent {
  GgufHeader header{};
  std::vector<GgufMetadataKv> metadata;
  std::vector<GgufTensorInfo> tensors_info;
  uint32_t padding = 0;
  uint32_t alignment = 32;
  const std::byte *raw_data = nullptr;
  uint64_t data_size = 0;
  GgufReadContext context; // 持有映射，保证字符串和权重在使用期间有效。
};

uint64_t GetDataOffset(uint64_t current_pos, uint64_t alignment);
void MapGGufFile(const std::string &path, GgufReadContext &context);
void GetGgufHeader(GgufHeader &header, GgufReadContext &context);
void GetGgufMetadataKv(GgufMetadataKv &metadata, GgufReadContext &context);
void GetGgufTensorInfo(GgufTensorInfo &info, GgufReadContext &context);

// 先调用 MapGGufFile(path, content.context)，再从文件开头解析。
void InitGgufContent(GgufContent &content);

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_GGUF_H_
