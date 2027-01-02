#include "mini-llama/chat.h"

#include <sstream>
#include <stdexcept>

#include "mini-llama/argument_parser.h"

namespace mini_llama {

void RegisterSamplingArgs(ArgumentParser& parser, SamplingParams& params) {
  parser.add_argument("--temperature", params.temperature)
      .min(0.0f)
      .help("Sampling temperature (default 0 = greedy)");
  parser.add_argument("--top-k", params.top_k)
      .min(0)
      .help("Candidate count (default 0 = all, 1 = greedy)");
  parser.add_argument("--seed", params.seed)
      .help("Random seed (default 0 = random)");
}

bool ParseSamplingUpdate(const std::string& line, SamplingParams& params) {
  std::istringstream input(line);
  std::string command, key, value, extra;
  if (!(input >> command >> key >> value) || command != "/set" || input >> extra) {
    throw std::invalid_argument("Usage: /set temperature|top_k|seed <value>");
  }
  if (key == "top_k") {
    key = "top-k";
  }
  ArgumentParser parser("/set");
  RegisterSamplingArgs(parser, params);
  const auto option = "--" + key;
  const char* args[] = {"/set", option.c_str(), value.c_str()};
  return parser.parse_args(3, args);
}

}  // namespace mini_llama
