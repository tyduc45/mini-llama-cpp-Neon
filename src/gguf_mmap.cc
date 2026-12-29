#include "../include/mini-llama/gguf.h"

#include <cerrno>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mini_llama {
namespace {

struct ReadOnlyFile {
  explicit ReadOnlyFile(const std::string &path)
      : fd(open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd < 0) {
      throw std::system_error(errno, std::generic_category(), path);
    }
  }

  ReadOnlyFile(const ReadOnlyFile &) = delete;
  ReadOnlyFile &operator=(const ReadOnlyFile &) = delete;
  ~ReadOnlyFile() { close(fd); }

  const int fd;
};

std::size_t FileSize(int fd, const std::string &path) {
  struct stat info {};
  if (fstat(fd, &info) != 0) {
    throw std::system_error(errno, std::generic_category(), path);
  }
  if (info.st_size <= 0) {
    throw std::runtime_error("empty GGUF file");
  }
  return static_cast<std::size_t>(info.st_size);
}

std::shared_ptr<const std::byte> MapReadOnly(int fd, std::size_t size,
                                             const std::string &path) {
  void *addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (addr == MAP_FAILED) {
    throw std::system_error(errno, std::generic_category(), path);
  }
  // 文件描述符可以立即关闭，映射要保留到最后一个读上下文释放。
  return {static_cast<std::byte *>(addr),
          [size](std::byte *p) { munmap(p, size); }};
}

} // namespace

void MapGGufFile(const std::string &path, GgufReadContext &context) {
  const ReadOnlyFile file(path);
  const auto size = FileSize(file.fd, path);
  context = {{0, MapReadOnly(file.fd, size, path), size}};
}

} // namespace mini_llama
