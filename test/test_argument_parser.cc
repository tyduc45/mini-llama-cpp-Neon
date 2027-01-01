#include "mini-llama/argument_parser.h"

#include <iterator>
#include <sstream>

#include "test_main.h"

namespace {
using mini_llama::ArgumentParser;

bool BindSubcommand() {
  ArgumentParser parser("mini");
  auto& run = parser.add_subcommand("run");
  auto& generate = parser.add_subcommand("generate");
  std::string model, prompt, backend = "cpu";
  bool tokens = false;
  float temperature = 0;
  unsigned int seed = 0;
  int predict = 0;
  run.add_positional("model", model);
  run.add_argument("-n", "--n-predict", predict).range(1, 256).default_value(32);
  run.add_argument("--tokens", tokens).store_true();
  run.add_argument("--temperature", temperature).min(0.0f);
  run.add_argument("--seed", seed);
  run.add_argument("--backend", backend).choices({"cpu", "cuda"});
  generate.add_argument("-p", "--prompt", prompt).required();

  const char* args[] = {"mini", "run", "--tokens", "qwen.gguf", "--temperature=0.7",
                        "--seed", "42", "-n", "16", "--backend", "cuda"};
  MINI_LLAMA_ASSERT_TRUE(parser.parse_args(std::size(args), args));
  MINI_LLAMA_ASSERT_EQ(parser.command(), "run");
  MINI_LLAMA_ASSERT_EQ(model, "qwen.gguf");
  MINI_LLAMA_ASSERT_EQ(predict, 16);
  MINI_LLAMA_ASSERT_EQ(temperature, 0.7f);
  MINI_LLAMA_ASSERT_EQ(seed, 42u);
  MINI_LLAMA_ASSERT_EQ(backend, "cuda");
  MINI_LLAMA_ASSERT_TRUE(tokens);

  const char* defaults[] = {"mini", "run", "other.gguf"};
  MINI_LLAMA_ASSERT_TRUE(parser.parse_args(std::size(defaults), defaults));
  MINI_LLAMA_ASSERT_EQ(backend, "cpu");
  MINI_LLAMA_ASSERT_EQ(predict, 32);
  MINI_LLAMA_ASSERT_TRUE(!tokens);
  const char* raw[] = {"mini", "generate", "--prompt", "hello world"};
  MINI_LLAMA_ASSERT_TRUE(parser.parse_args(std::size(raw), raw));
  MINI_LLAMA_ASSERT_EQ(parser.command(), "generate");
  MINI_LLAMA_ASSERT_EQ(prompt, "hello world");
  return true;
}

bool RejectInvalidValues() {
  ArgumentParser parser("mini");
  int k = 5;
  float t = 0;
  unsigned int seed = 0;
  std::string device;
  bool show = false;
  parser.add_argument("-k", "--top-k", k).min(0).max(20);
  parser.add_argument("--temp", t).min(0.0f);
  parser.add_argument("--seed", seed);
  parser.add_argument("--device", device).choices({"cpu", "cuda"});
  parser.add_argument("--tokens", show).store_true();

  for (const char* bad : {"-1", "21", "1x", "3.5", "", "999999999999"}) {
    const char* args[] = {"mini", "-k", bad};
    MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(3, args), std::invalid_argument, "--top-k");
  }
  for (const char* bad : {"nan", "inf", "-1", "2.0f", "1e99"}) {
    const char* args[] = {"mini", "-k", "7", "--temp", bad};
    MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(5, args), std::invalid_argument, "--temp");
    MINI_LLAMA_ASSERT_EQ(k, 5);
  }
  const char* bad_seed[] = {"mini", "--seed", "-3"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(3, bad_seed), std::invalid_argument, "--seed");
  const char* bad_device[] = {"mini", "--device", "gpu"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(3, bad_device), std::invalid_argument,
                                "cpu|cuda");
  const char* missing[] = {"mini", "-k", "--tokens"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(3, missing), std::invalid_argument, "missing");
  const char* bad_flag[] = {"mini", "--tokens=1"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(2, bad_flag), std::invalid_argument, "--tokens");
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.add_argument("-k", t), std::invalid_argument, "duplicate");
  return true;
}

bool HelpAndRequired() {
  ArgumentParser parser("mini");
  auto& run = parser.add_subcommand("run");
  std::string model, prompt;
  run.add_positional("model", model);
  run.add_argument("-p", "--prompt", prompt).required().help("User message");
  std::ostringstream out;
  const char* help[] = {"mini", "run", "--help"};
  MINI_LLAMA_ASSERT_TRUE(!parser.parse_args(3, help, out));
  MINI_LLAMA_ASSERT_TRUE(out.str().find("mini run <model>") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(out.str().find("-p, --prompt") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(out.str().find("User message") != std::string::npos);
  const char* missing[] = {"mini", "run", "model.gguf"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(3, missing), std::invalid_argument, "--prompt");
  MINI_LLAMA_ASSERT_TRUE(model.empty());
  const char* empty[] = {"mini", "run", "model.gguf", "-p", ""};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(5, empty), std::invalid_argument, "--prompt");
  const char* bad[] = {"mini", "run", "--unknown"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(3, bad), std::invalid_argument, "--unknown");
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(2, bad), std::invalid_argument, "model");
  const char* unknown[] = {"mini", "other"};
  MINI_LLAMA_ASSERT_THROWS_WITH(parser.parse_args(2, unknown), std::invalid_argument, "command");
  return true;
}

struct ParserTests {
  ParserTests() {
    RegistryTest("bind_subcommand", BindSubcommand);
    RegistryTest("reject_invalid_values", RejectInvalidValues);
    RegistryTest("help_and_required", HelpAndRequired);
  }
} tests;
}  // namespace
