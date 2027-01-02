#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini-llama/argument_parser.h"
#include "mini-llama/chat.h"
#include "mini-llama/cpu/backend.h"
#ifdef MINI_LLAMA_USE_CUDA
#include "mini-llama/cuda/backend.h"
#endif
#include "mini-llama/gguf.h"
#include "mini-llama/gguf_loader.h"
#include "mini-llama/prompt_builder.h"
#include "mini-llama/tokenizer.h"

namespace {

using mini_llama::ArgumentParser;
using mini_llama::SamplingParams;

struct Options {
  bool chat = false;
  bool show_tokens = false;
  bool show_stats = false;
  std::string path;
  std::string prompt;
  int predict = 0;
  std::string backend = "cpu";
  SamplingParams sampling;
};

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
  parser.add_argument("--stats", options.show_stats)
      .store_true()
      .help("Print inference timings and tokens/s to stderr");
  RegisterSamplingArgs(parser, options.sampling);
}

bool ParseOptions(int argc, char** argv, Options& options) {
  ArgumentParser parser("mini-llama",
                        "Use <command> --help for model and sampling options.");
  auto& run = parser.add_subcommand(
      "run", "Chat with a model. Commands: /stats, /params, /set, /clear, /exit");
  run.add_positional("model", options.path).help("Qwen2 GGUF path");
  run.add_argument("-p", "--prompt", options.prompt)
      .help("Send one message and exit");
  RegisterCommonArgs(run, options);

  auto& generate = parser.add_subcommand("generate", "Continue raw text.");
  generate.add_argument("--model", options.path)
      .required()
      .help("Qwen2 GGUF path");
  generate.add_argument("-p", "--prompt", options.prompt)
      .required()
      .help("Text to continue");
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

template <class Backend>
void PrintStats(const mini_llama::MiniLLamaEngine<Backend>& engine,
                std::ostream& out) {
  const auto& totals = engine.GetTotals();
  const auto& s = engine.GetStats();
  if (!s.generated_tokens) {
    out << "No completed requests.\n";
    return;
  }
  out << "last: prompt=" << s.prompt_tokens << " reused=" << s.reused_tokens
      << " prefill=" << s.prompt_tokens - s.reused_tokens
      << " generated=" << s.generated_tokens << " decode=" << s.decode_tokens
      << "\nprefill_ms=" << s.prefill_ms << " decode_ms=" << s.decode_ms
      << " sample_ms=" << s.sample_ms << " total_ms=" << s.total_ms
      << " tokens/s=" << s.TokensPerSecond()
      << "\nsession: generated=" << totals.generated_tokens
      << " total_ms=" << totals.total_ms << " tokens/s=" << totals.TokensPerSecond()
      << '\n';
}

template <class Backend>
void Command(const std::string& line, mini_llama::ChatSession<Backend>& session) {
  auto& engine = session.engine();
  if (line == "/clear") {
    session.Clear();
    std::cout << "Conversation cleared.\n";
    return;
  }
  if (line == "/stats") {
    PrintStats(engine, std::cout);
    return;
  }
  if (line == "/set" || line.rfind("/set ", 0) == 0 || line.rfind("/set\t", 0) == 0) {
    auto params = engine.GetSamplingParams();
    if (!mini_llama::ParseSamplingUpdate(line, params)) {
      return;
    }
    engine.SetSamplingParams(params);
  } else if (line != "/params") {
    std::cout << "/stats  /params  /set temperature|top_k|seed <value>  /clear  /exit\n";
    return;
  }
  const auto& p = engine.GetSamplingParams();
  std::cout << "temperature=" << p.temperature << " top_k=" << p.top_k
            << " seed=" << p.seed << '\n';
}

template <class Backend>
bool ReadMessage(mini_llama::ChatSession<Backend>& session, std::string& line) {
  while (std::cout << "> " && std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    if (line == "/exit") {
      return false;
    }
    if (line.front() != '/') {
      return true;
    }
    try {
      Command(line, session);
    } catch (const std::invalid_argument& error) {
      std::cerr << error.what() << '\n';
    }
  }
  return false;
}

template <class Backend>
void RunSession(mini_llama::MiniLLamaEngine<Backend>& engine,
                const Options& options, const mini_llama::BpeTokenizer& tokenizer) {
  using namespace mini_llama;
  ChatSession<Backend> session(engine);
  PromptBuilder builder;
  if (options.chat) {
    builder.SetChatTemplate(LoadChatTemplateFromGguf(options.path));
  }
  const bool interactive = options.chat && options.prompt.empty();
  GenerationConfig config{options.predict, tokenizer.eos_id()};
  if (interactive) {
    config.on_token = [&](int token) {
      std::cout << tokenizer.Decode({token}) << std::flush;
    };
  }

  std::string line = options.prompt;
  do {
    if (interactive && !ReadMessage(session, line)) {
      break;
    }
    if (options.chat) {
      session.AddMessage("user", line);
    }
    const auto ids = tokenizer.Encode(
        options.chat ? builder.Build(session.messages()) : line);
    if (interactive) {
      if (ids.size() >= static_cast<std::size_t>(engine.ContextSize())) {
        session.DiscardLastMessage();
        std::cerr << "Context full. Type /clear to start a new conversation.\n";
        continue;
      }
      config.n_predict = std::min(options.predict,
                                  engine.ContextSize() - static_cast<int>(ids.size()));
    }
    auto output = engine.Generate(ids, config);
    if (options.show_tokens) {
      PrintTokens("prompt:", ids);
      if (options.chat) {
        const int reused = engine.GetStats().reused_tokens;
        std::cerr << "KV: reused=" << reused << " prefill=" << ids.size() - reused
                  << " prompt=" << ids.size() << '\n';
      }
      PrintTokens("generated:", output);
    }
    if (!output.empty() && output.back() == config.eos_id) {
      output.pop_back();
    }
    const auto answer = tokenizer.Decode(output);
    if (options.chat) {
      session.AddMessage("assistant", answer);
    }
    if (!interactive) {
      std::cout << answer;
    }
    std::cout << '\n';
    if (options.show_stats) {
      PrintStats(engine, std::cerr);
    }
  } while (interactive);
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
  if (options.backend == "cuda") {
#ifdef MINI_LLAMA_USE_CUDA
    const cuda::CudaModel model(weights);
    MiniLLamaEngine<CudaBackend> engine(model, options.sampling);
    return RunSession(engine, options, tokenizer);
#else
    throw std::runtime_error("CUDA backend was not built. Set -DMINI_LLAMA_CUDA=ON");
#endif
  }
  const auto model = PrepareCpuModel(weights);
  MiniLLamaEngine<CpuBackend> engine(model, options.sampling);
  RunSession(engine, options, tokenizer);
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
