#include "../include/mini-llama/gguf_inspector.h"
#include "../include/mini-llama/gguf.h"

#include <algorithm>
#include <map>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace mini_llama {
namespace {

const char *ValueTypeName(GgufValueType type) {
  switch (type) {
  case GgufValueType::kUint8:
    return "uint8";
  case GgufValueType::kInt8:
    return "int8";
  case GgufValueType::kUint16:
    return "uint16";
  case GgufValueType::kInt16:
    return "int16";
  case GgufValueType::kUint32:
    return "uint32";
  case GgufValueType::kInt32:
    return "int32";
  case GgufValueType::kFloat32:
    return "float32";
  case GgufValueType::kBool:
    return "bool";
  case GgufValueType::kString:
    return "string";
  case GgufValueType::kArray:
    return "array";
  case GgufValueType::kUint64:
    return "uint64";
  case GgufValueType::kInt64:
    return "int64";
  case GgufValueType::kFloat64:
    return "float64";
  }
  return "unknown";
}

const char *TensorTypeName(GgmlType type) {
  switch (type) {
  case GgmlType::kF32:
    return "F32";
  case GgmlType::kF16:
    return "F16";
  case GgmlType::kQ4_0:
    return "Q4_0";
  case GgmlType::kQ4_1:
    return "Q4_1";
  case GgmlType::kQ5_0:
    return "Q5_0";
  case GgmlType::kQ5_1:
    return "Q5_1";
  case GgmlType::kQ8_0:
    return "Q8_0";
  case GgmlType::kQ8_1:
    return "Q8_1";
  case GgmlType::kQ2_K:
    return "Q2_K";
  case GgmlType::kQ3_K:
    return "Q3_K";
  case GgmlType::kQ4_K:
    return "Q4_K";
  case GgmlType::kQ5_K:
    return "Q5_K";
  case GgmlType::kQ6_K:
    return "Q6_K";
  case GgmlType::kQ8_K:
    return "Q8_K";
  case GgmlType::kIQ2_XXS:
    return "IQ2_XXS";
  case GgmlType::kIQ2_XS:
    return "IQ2_XS";
  case GgmlType::kIQ3_XXS:
    return "IQ3_XXS";
  case GgmlType::kIQ1_S:
    return "IQ1_S";
  case GgmlType::kIQ4_NL:
    return "IQ4_NL";
  case GgmlType::kIQ3_S:
    return "IQ3_S";
  case GgmlType::kIQ2_S:
    return "IQ2_S";
  case GgmlType::kIQ4_XS:
    return "IQ4_XS";
  case GgmlType::kI8:
    return "I8";
  case GgmlType::kI16:
    return "I16";
  case GgmlType::kI32:
    return "I32";
  case GgmlType::kI64:
    return "I64";
  case GgmlType::kF64:
    return "F64";
  case GgmlType::kIQ1_M:
    return "IQ1_M";
  case GgmlType::kBF16:
    return "BF16";
  case GgmlType::kTQ1_0:
    return "TQ1_0";
  case GgmlType::kTQ2_0:
    return "TQ2_0";
  case GgmlType::kMXFP4:
    return "MXFP4";
  case GgmlType::kNVFP4:
    return "NVFP4";
  case GgmlType::kQ1_0:
    return "Q1_0";
  case GgmlType::kQ2_0:
    return "Q2_0";
  case GgmlType::kF8_E4M3:
    return "F8_E4M3";
  }
  return "unknown";
}

// 聊天模板常包含换行，转义控制字符让每个字段只占一行。
void PrintText(std::ostream &out, std::string_view text) {
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char ch : text) {
    switch (ch) {
    case '\n':
      out << "\\n";
      break;
    case '\r':
      out << "\\r";
      break;
    case '\t':
      out << "\\t";
      break;
    case '\\':
      out << "\\\\";
      break;
    default:
      if (ch < 32 || ch == 127) {
        out << "\\x" << hex[ch >> 4] << hex[ch & 15];
      } else {
        out.put(static_cast<char>(ch));
      }
    }
  }
}

void PrintValue(std::ostream &out, const GgufValue &value) {
  std::visit(
      [&out](const auto &v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, GgufArray>) {
          const auto type = static_cast<GgufValueType>(v.type);
          out << '[' << v.elements.size() << " x " << ValueTypeName(type)
              << ']';
        } else if constexpr (std::is_same_v<T, GgufString>) {
          PrintText(out, v.View());
        } else if constexpr (std::is_same_v<T, bool>) {
          out << (v ? "true" : "false");
        } else {
          // 一元 + 把 int8_t 和 uint8_t 提升为整数，避免按字符输出。
          out << +v;
        }
      },
      value);
}

void PrintMetadata(const GgufContent &content, std::ostream &out) {
  out << "\nMetadata\n";
  for (const auto &kv : content.metadata) {
    PrintText(out, kv.key.View());
    out << " (" << ValueTypeName(static_cast<GgufValueType>(kv.type)) << "): ";
    PrintValue(out, kv.value);
    out << '\n';
  }
}

uint64_t ElementCount(const GgufTensorInfo &tensor) {
  uint64_t count = 1;
  for (const auto dim : tensor.dimensions) {
    if (dim == 0 || count > UINT64_MAX / dim) {
      throw std::runtime_error("invalid tensor element count");
    }
    count *= dim;
  }
  return count;
}

struct TensorStats {
  std::map<GgmlType, std::size_t> counts;
  uint64_t elements = 0;
  uint64_t bytes = 0;
};

TensorStats SummarizeTensors(const std::vector<GgufTensorInfo> &tensors) {
  TensorStats stats;
  for (const auto &tensor : tensors) {
    ++stats.counts[static_cast<GgmlType>(tensor.type)];
    const auto count = ElementCount(tensor);
    if (count > UINT64_MAX - stats.elements) {
      throw std::runtime_error("total tensor element count overflow");
    }
    stats.elements += count;
    stats.bytes += tensor.byte_size;
  }
  return stats;
}

void PrintSummary(const GgufContent &content, std::ostream &out) {
  const auto stats = SummarizeTensors(content.tensors_info);
  out << "GGUF v" << content.header.version << "  |  " << content.context.size
      << " bytes\n"
      << "Metadata entries: " << content.header.metadata_kv_count << '\n'
      << "Tensors: " << content.header.tensor_count << '\n'
      << "Stored elements: " << stats.elements << '\n'
      << "Tensor bytes: " << stats.bytes << '\n'
      << "Alignment: " << content.alignment
      << "  |  Padding: " << content.padding << '\n';
  if (content.tensors_info.empty()) {
    return;
  }
  out << "Data offset: " << content.context.size - content.data_size << '\n'
      << "Data bytes: " << content.data_size << '\n'
      << "Tensor types:";
  for (const auto &[type, count] : stats.counts) {
    out << "  " << TensorTypeName(type) << " x " << count;
  }
  out << '\n';
}

void PrintTensor(const GgufTensorInfo &tensor, std::ostream &out) {
  PrintText(out, tensor.key.View());
  out << "  " << TensorTypeName(static_cast<GgmlType>(tensor.type)) << "  [";
  for (std::size_t i = 0; i < tensor.dimensions.size(); ++i) {
    if (i != 0) {
      out << ", ";
    }
    out << tensor.dimensions[i];
  }
  out << "]  offset=" << tensor.offset << "  bytes=" << tensor.byte_size
      << '\n';
}

void PrintTensors(const GgufContent &content, std::ostream &out, bool all) {
  const auto &tensors = content.tensors_info;
  if (tensors.empty()) {
    return;
  }
  constexpr std::size_t preview = 6;
  const auto limit = all ? tensors.size() : std::min(preview, tensors.size());
  out << "\nTensors (GGUF dimensions, byte offsets relative to data start)\n";
  for (std::size_t i = 0; i < limit; ++i) {
    PrintTensor(tensors[i], out);
  }
  if (limit < tensors.size()) {
    out << "... " << tensors.size() - limit
        << " more tensors (use --tensors)\n";
  }
}

} // namespace

void InspectGguf(const GgufContent &content, std::ostream &out,
                 bool all_tensors) {
  PrintSummary(content, out);
  PrintMetadata(content, out);
  PrintTensors(content, out, all_tensors);
}

} // namespace mini_llama
