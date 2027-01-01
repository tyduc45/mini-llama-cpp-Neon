#include "mini-llama/argument_parser.h"

namespace mini_llama {
namespace {

bool IsHelp(std::string_view s) { return s == "-h" || s == "--help"; }

bool IsOption(std::string_view s) {
  return s.size() > 1 && s[0] == '-' && !(s[1] >= '0' && s[1] <= '9');
}

}  // namespace

detail::ArgumentBase* ArgumentParser::find(std::string_view name) const {
  for (const auto& arg : args_) {
    if (arg->name == name || (!arg->alias.empty() && arg->alias == name)) {
      return arg.get();
    }
  }
  return nullptr;
}

void ArgumentParser::check_name(const std::string& name, bool positional) const {
  if (name.empty() || name == "--" || IsHelp(name) || IsOption(name) == positional ||
      name.find_first_of(" =") != std::string::npos || find(name)) {
    throw std::invalid_argument("invalid or duplicate argument " + name);
  }
}

ArgumentParser& ArgumentParser::add_subcommand(std::string name, std::string description) {
  for (const auto& cmd : commands_) {
    if (cmd->name_ == name) {
      throw std::invalid_argument("duplicate command " + name);
    }
  }
  commands_.push_back(std::make_unique<ArgumentParser>(std::move(name), std::move(description)));
  commands_.back()->prefix_ = prefix_ + name_ + " ";
  return *commands_.back();
}

bool ArgumentParser::parse_args(int argc, const char* const argv[], std::ostream& out) {
  command_.clear();
  ArgumentParser* active = this;
  bool positional_only = false;
  std::vector<detail::ArgumentBase*> rules;
  const auto select = [&](ArgumentParser& parser) {
    for (auto& arg : parser.args_) {
      arg->seen = false;
      rules.push_back(arg.get());
    }
  };
  select(*this);
  for (int i = 1; i < argc; ++i) {
    const std::string_view token(argv[i]);
    if (!positional_only && IsHelp(token)) {
      active->print_help(out);
      return false;
    }
    if (!positional_only && token == "--") {
      positional_only = true;
      continue;
    }
    if (!positional_only && IsOption(token)) {
      const auto eq = token.find('=');
      const auto name = token.substr(0, eq);
      auto* arg = active->find(name);
      if (!arg) {
        throw std::invalid_argument("unknown option " + std::string(name));
      }
      if (arg->flag) {
        if (eq != std::string_view::npos) {
          throw std::invalid_argument(arg->name + " takes no value");
        }
        arg->read({});
      } else if (eq != std::string_view::npos) {
        arg->read(token.substr(eq + 1));
      } else {
        if (i + 1 == argc || IsOption(argv[i + 1])) {
          throw std::invalid_argument("missing value for " + arg->name);
        }
        arg->read(argv[++i]);
      }
      continue;
    }
    if (!active->commands_.empty()) {
      const auto& children = active->commands_;
      const auto cmd = std::find_if(children.begin(), children.end(),
                                    [&](const auto& c) { return c->name_ == token; });
      if (cmd == children.end()) {
        throw std::invalid_argument("unknown command " + std::string(token));
      }
      active = cmd->get();
      command_ = active->name_;
      select(*active);
      continue;
    }
    const auto pos = std::find_if(rules.begin(), rules.end(), [](const auto* arg) {
      return arg->positional && !arg->seen;
    });
    if (pos == rules.end()) {
      throw std::invalid_argument("unexpected argument " + std::string(token));
    }
    (*pos)->read(token);
  }

  if (!active->commands_.empty()) {
    throw std::invalid_argument("missing command. See " + name_ + " --help");
  }
  // 所有参数通过校验后才写回，避免解析失败时改动部分配置。
  for (const auto* arg : rules) {
    if (arg->mandatory && !arg->seen) {
      throw std::invalid_argument("missing required argument " + arg->name);
    }
  }
  for (auto* arg : rules) {
    arg->commit();
  }
  return true;
}

void ArgumentParser::print_help(std::ostream& out) const {
  out << "Usage: " << prefix_ << name_;
  if (!commands_.empty()) {
    out << " <command>";
  }
  for (const auto& arg : args_) {
    if (arg->positional) {
      out << " <" << arg->name << ">";
    }
  }
  out << " [options]\n" << description_ << '\n';
  if (!commands_.empty()) {
    out << "\nCommands:\n";
    for (const auto& cmd : commands_) {
      out << "  " << cmd->name_ << "  " << cmd->description_ << '\n';
    }
  }
  out << "\nArguments:\n";
  for (const auto& arg : args_) {
    out << "  ";
    if (!arg->alias.empty()) {
      out << arg->alias << ", ";
    }
    out << arg->name;
    if (!arg->flag && !arg->positional) {
      out << " <" << (arg->choices_text.empty() ? "value" : arg->choices_text) << ">";
    }
    if (arg->mandatory && !arg->positional) {
      out << " (required)";
    }
    out << "  " << arg->description << '\n';
  }
  out << "  -h, --help  Show this help\n";
}

}  // namespace mini_llama
