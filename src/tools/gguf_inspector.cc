#include "../../include/mini-llama/gguf_inspector.h"

#include <exception>
#include <iostream>
#include <string_view>

#include "../../include/mini-llama/gguf.h"

int main(int argc, char** argv) {
  constexpr auto usage =
      "Usage: gguf_inspector [--tensors] <model.gguf>\n"
      "  --tensors  Print every tensor instead of a preview.\n";
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage;
    return 0;
  }
  const bool all = argc > 1 && std::string_view(argv[1]) == "--tensors";
  if (argc != (all ? 3 : 2) ||
      std::string_view(argv[argc - 1]).find("--") == 0) {
    std::cerr << usage;
    return 2;
  }

  const char* path = argv[argc - 1];
  try {
    mini_llama::GgufContent content;
    mini_llama::MapGGufFile(path, content.context);
    mini_llama::InitGgufContent(content);
    mini_llama::InspectGguf(content, std::cout, all);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "gguf_inspector: " << error.what() << '\n';
    return 1;
  }
}
