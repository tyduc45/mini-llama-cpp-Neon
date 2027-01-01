#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../include/mini-llama/argument_parser.h"
#include "../include/mini-llama/chat.h"
#include "../include/mini-llama/generate.h"
#include "../include/mini-llama/gguf.h"
#include "../include/mini-llama/gguf_loader.h"
#include "../include/mini-llama/prompt_builder.h"
#include "../include/mini-llama/tokenizer.h"

namespace {

using mini_llama::ArgumentParser;
using mini_llama::SamplingParams;

struct Options {
  bool chat = false;
  bool show_tokens = false;
  std::string path;
  std::string prompt;
  int predict = 0;
  std::string backend = "cpu";
  SamplingParams sampling;
};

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

void RegisterCommonArgs(ArgumentParser& parser, Options& options) {
  parser.add_argument("-n", "--n-predict", options.predict)
      .min(1)
      .help("Maximum new tokens (default 256 interactive, 32 otherwise)");
  parser.add_argument("--device", "--backend", options.backend)
      .choices({"cpu", "cuda"})
      .help("Inference backend (default cpu)");
  parser.add_argument("--tokens", options.show_tokens)
      .store_true()
      .help("Print token IDs and chat cache statistics");
  RegisterSamplingArgs(parser, options.sampling);
}

bool ParseOptions(int argc, char** argv, Options& options) {
  ArgumentParser parser("mini-llama", "Use <command> --help for model and sampling options.");
  auto& run = parser.add_subcommand("run", "Chat with a model. Commands: /clear, /exit");
  run.add_positional("model", options.path).help("Qwen2 GGUF path");
  run.add_argument("-p", "--prompt", options.prompt).help("Send one message and exit");
  RegisterCommonArgs(run, options);

  auto& generate = parser.add_subcommand("generate", "Continue raw text.");
  generate.add_argument("--model", options.path).required().help("Qwen2 GGUF path");
  generate.add_argument("-p", "--prompt", options.prompt).required().help("Text to continue");
  RegisterCommonArgs(generate, options);

  if (argc < 2) {
    parser.print_help(std::cerr);
    return false;
  }
  if (!parser.parse_args(argc, argv)) {
    return false;
  }
  options.chat = parser.command() == "run";
  if (!options.predict) {
    options.predict = options.chat && options.prompt.empty() ? 256 : 32;
  }
  return true;
}

void PrintTokens(const char* label, const std::vector<int>& ids) {
  std::cerr << label << " [";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    std::cerr << (i ? ", " : "") << ids[i];
  }
  std::cerr << "]\n";
}

void Run(const Options& options) {
  using namespace mini_llama;
  GgufContent file;
  MapGGufFile(options.path, file.context);
  InitGgufContent(file);
  const auto weights = LoadGgufModel(file);
  const auto tokenizer = BpeTokenizer::FromGguf(file);
  if (tokenizer.vocab_size() != weights.config.vocab_size) {
    throw std::runtime_error("tokenizer and model vocabulary sizes differ");
  }
  const auto device = options.backend == "cuda" ? MiniLlamaDeviceType::kCuda
                                                 : MiniLlamaDeviceType::kCpu;
  const auto model = PrepareModel(weights, device);
  ChatSession session;
  session.sampling_params = options.sampling;
  const bool interactive = options.chat && options.prompt.empty();
  const auto stream = [&](int token) {
    if (interactive) {
      std::cout << tokenizer.Decode({token}) << std::flush;
    }
  };
  const auto complete = [&](const std::string& prompt) {
    const auto ids = tokenizer.Encode(prompt);
    if (interactive && ids.size() >= static_cast<std::size_t>(model.config.max_seq_len)) {
      throw std::length_error("Context full. Type /clear to start a new conversation.");
    }
    const int predict = interactive
        ? std::min(options.predict, model.config.max_seq_len - static_cast<int>(ids.size()))
        : options.predict;
    auto output =
        options.chat
            ? session.GenerateTurn(model, ids, predict, tokenizer.eos_id(), stream)
            : Generate(model, ids, predict, options.sampling, tokenizer.eos_id());
    if (options.show_tokens) {
      PrintTokens("prompt:", ids);
      if (options.chat) {
        const int reused = session.last_reused_tokens;
        std::cerr << "KV: reused=" << reused
                  << " prefill=" << ids.size() - reused
                  << " prompt=" << ids.size() << '\n';
      }
      PrintTokens("generated:", output);
    }
    if (!output.empty() && output.back() == tokenizer.eos_id()) {
      output.pop_back();
    }
    return tokenizer.Decode(output);
  };

  if (!options.chat) {
    std::cout << complete(options.prompt) << '\n';
    return;
  }

  PromptBuilder builder;
  builder.SetChatTemplate(LoadChatTemplateFromGguf(options.path));
  const auto reply = [&](const std::string& message) {
    session.AddMessage("user", message);
    const auto answer = complete(builder.Build(session.messages));
    session.AddMessage("assistant", answer);
    if (!interactive) {
      std::cout << answer;
    }
    std::cout << '\n';
  };
  if (!options.prompt.empty()) {
    reply(options.prompt);
    return;
  }
  std::string line;
  while (std::cout << "> " && std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line == "/exit") {
      break;
    }
    if (line == "/clear") {
      session.Clear();
      std::cout << "Conversation cleared.\n";
      continue;
    }
    if (!line.empty()) {
      try {
        reply(line);
      } catch (const std::length_error& error) {
        session.messages.pop_back();
        std::cerr << error.what() << '\n';
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options options;
    if (!ParseOptions(argc, argv, options)) {
      return argc < 2 ? 2 : 0;
    }
    Run(options);
  } catch (const std::exception& error) {
    std::cerr << "mini-llama: " << error.what() << '\n';
    return 1;
  }
}
