#include "../include/mini-llama/gguf.h"

#include <stdexcept>

namespace mini_llama {
namespace {

uint32_t ReadMagic(GgufReadContext &context) {
  const auto magic = Read<uint32_t>(context);
  if (magic != 0x46554747) {
    throw std::runtime_error("invalid GGUF magic");
  }
  return magic;
}

uint32_t ReadVersion(GgufReadContext &context) {
  const auto version = Read<uint32_t>(context);
  if (version != 2 && version != 3) {
    throw std::runtime_error("unsupported GGUF version");
  }
  return version;
}

GgufString ReadString(GgufReadContext &context) {
  const auto len = Read<uint64_t>(context);
  const auto *str = reinterpret_cast<const char *>(Take(context, len));
  return {len, str};
}

bool ReadBool(GgufReadContext &context) {
  const auto value = Read<uint8_t>(context);
  if (value > 1) {
    throw std::runtime_error("invalid GGUF bool");
  }
  return value != 0;
}

uint64_t MinElementBytes(GgufValueType type) {
  switch (type) {
  case GgufValueType::kUint8:
  case GgufValueType::kInt8:
  case GgufValueType::kBool:
    return 1;
  case GgufValueType::kUint16:
  case GgufValueType::kInt16:
    return 2;
  case GgufValueType::kUint32:
  case GgufValueType::kInt32:
  case GgufValueType::kFloat32:
    return 4;
  case GgufValueType::kUint64:
  case GgufValueType::kInt64:
  case GgufValueType::kFloat64:
    return 8;
  case GgufValueType::kString:
    return sizeof(uint64_t); // 空字符串也有长度字段。
  case GgufValueType::kArray:
    return sizeof(uint32_t) + sizeof(uint64_t); // 元素类型和元素个数。
  default:
    throw std::runtime_error("unknown GGUF array type");
  }
}

GgufValue ReadValue(GgufValueType type, GgufReadContext &context,
                    unsigned depth = 0);

void SkipArrayElements(GgufReadContext &context, GgufValueType type,
                       uint64_t count, unsigned depth) {
  // 只有定长元素可以整段跳过。
  if (type != GgufValueType::kString && type != GgufValueType::kArray) {
    Take(context, count * MinElementBytes(type));
    return;
  }
  for (uint64_t i = 0; i < count; ++i) {
    ReadValue(type, context, depth);
  }
}

GgufArray ReadArray(GgufReadContext &context, unsigned depth) {
  if (depth >= 16) {
    throw std::runtime_error("GGUF array nesting too deep");
  }
  const auto type = Read<GgufValueType>(context);
  const auto count = Read<uint64_t>(context);
  if (count > context.Remaining() / MinElementBytes(type)) {
    throw std::runtime_error("invalid GGUF array length");
  }
  GgufArray array{static_cast<uint32_t>(type), {}};
  if (context.skip_arrays) {
    SkipArrayElements(context, type, count, depth + 1);
    return array;
  }
  for (uint64_t i = 0; i < count; ++i) {
    array.elements.push_back(ReadValue(type, context, depth + 1));
  }
  return array;
}

GgufString ReadKey(GgufReadContext &context, uint64_t max_length,
                   const char *error) {
  const auto key = ReadString(context);
  if (key.len == 0 || key.len > max_length) {
    throw std::runtime_error(error);
  }
  return key;
}

std::vector<uint64_t> ReadDimensions(GgufReadContext &context, uint32_t rank) {
  if (rank == 0 || rank > 4) {
    throw std::runtime_error("invalid GGUF tensor rank");
  }
  std::vector<uint64_t> dimensions(rank);
  for (auto &dim : dimensions) {
    dim = Read<uint64_t>(context);
  }
  return dimensions;
}

GgufValue ReadValue(GgufValueType type, GgufReadContext &context,
                    unsigned depth) {
  switch (type) {
  case GgufValueType::kUint8:
    return Read<uint8_t>(context);
  case GgufValueType::kInt8:
    return Read<int8_t>(context);
  case GgufValueType::kUint16:
    return Read<uint16_t>(context);
  case GgufValueType::kInt16:
    return Read<int16_t>(context);
  case GgufValueType::kUint32:
    return Read<uint32_t>(context);
  case GgufValueType::kInt32:
    return Read<int32_t>(context);
  case GgufValueType::kFloat32:
    return Read<float>(context);
  case GgufValueType::kBool:
    return ReadBool(context);
  case GgufValueType::kString:
    return ReadString(context);
  case GgufValueType::kArray:
    return ReadArray(context, depth);
  case GgufValueType::kUint64:
    return Read<uint64_t>(context);
  case GgufValueType::kInt64:
    return Read<int64_t>(context);
  case GgufValueType::kFloat64:
    return Read<double>(context);
  default:
    throw std::runtime_error("unknown GGUF metadata type " +
                             std::to_string(static_cast<uint32_t>(type)));
  }
}

uint64_t GgufTensorBytes(const GgufTensorInfo &info) {
  try {
    return TensorBytes(static_cast<GgmlType>(info.type), info.dimensions);
  } catch (const std::runtime_error &error) {
    throw std::runtime_error(std::string(error.what()) + " in " +
                             std::string(info.key.View()));
  }
}

} // namespace

void GetGgufHeader(GgufHeader &header, GgufReadContext &context) {
  header.magic = ReadMagic(context);
  header.version = ReadVersion(context);
  header.tensor_count = Read<uint64_t>(context);
  header.metadata_kv_count = Read<uint64_t>(context);
}

void GetGgufMetadataKv(GgufMetadataKv &metadata, GgufReadContext &context) {
  metadata.key = ReadKey(context, 65535, "invalid GGUF metadata key");
  metadata.type = Read<uint32_t>(context);
  metadata.value =
      ReadValue(static_cast<GgufValueType>(metadata.type), context);
}

void GetGgufTensorInfo(GgufTensorInfo &info, GgufReadContext &context) {
  info.key = ReadKey(context, 64, "invalid GGUF tensor name");
  info.n_dimensions = Read<uint32_t>(context);
  info.dimensions = ReadDimensions(context, info.n_dimensions);
  info.type = Read<uint32_t>(context);
  info.offset = Read<uint64_t>(context);
  info.byte_size = GgufTensorBytes(info);
}

} // namespace mini_llama
