namespace mini_llama {

template <class Backend>
void MiniLLamaEngine<Backend>::SetSamplingParams(const SamplingParams& params) {
  if (!validation::IsNonnegativeFinite(params.temperature)) {
    throw std::invalid_argument("temperature must be finite and non-negative");
  }
  if (params.top_k < 0) {
    throw std::invalid_argument("top_k must be non-negative");
  }
  sampling_params_ = params;
}

template <class Backend>
void MiniLLamaEngine<Backend>::Reset() {
  prefix_cache_.Clear();
  cache_.reset();
  last_ = {};
  totals_ = {};
}

template <class Backend>
void MiniLLamaEngine<Backend>::EnsureCache(int length) {
  const auto& c = model_.config;
  if (!cache_) {
    cache_ = std::make_unique<Cache>(c.n_layers, length, c.n_kv_heads, c.head_dim);
    return;
  }
  const int old = cache_->capacity();
  if (length > old) {
    const int grown = old + std::min(old, c.max_seq_len - old);
    cache_->Reserve(std::max(length, grown));
  }
}

template <class Backend>
int MiniLLamaEngine<Backend>::MatchPrefix(const std::vector<int>& prompt) {
  // 完全命中时仍需重算末位的词表分数。
  const auto matched = LongestCachedPrefix(prompt);
  // 一份 KV 只对应一条路径。覆盖前撤销索引，失败后不能复用旧路径。
  prefix_cache_.Clear();
  return static_cast<int>(std::min(matched, prompt.size() - 1));
}

template <class Backend>
void MiniLLamaEngine<Backend>::UpdateHistory(
    const std::vector<int>& prompt, const std::vector<int>& output) {
  // 最后采样的 token 尚未回送模型。
  std::vector<int> history;
  history.reserve(prompt.size() + output.size() - 1);
  history.insert(history.end(), prompt.begin(), prompt.end());
  history.insert(history.end(), output.begin(), output.end() - 1);
  prefix_cache_.Insert(history);
}

template <class Backend>
void MiniLLamaEngine<Backend>::FinishTurn(const InferenceStats& stats) {
  last_ = stats;
  totals_.prompt_tokens += stats.prompt_tokens;
  totals_.reused_tokens += stats.reused_tokens;
  totals_.generated_tokens += stats.generated_tokens;
  totals_.decode_tokens += stats.decode_tokens;
  totals_.prefill_ms += stats.prefill_ms;
  totals_.decode_ms += stats.decode_ms;
  totals_.sample_ms += stats.sample_ms;
  totals_.total_ms += stats.total_ms;
}

template <class Backend>
std::vector<int> MiniLLamaEngine<Backend>::Generate(
    const std::vector<int>& prompt, const GenerationConfig& config) {
  if (prompt.empty() || config.n_predict < 0) {
    throw std::invalid_argument("Generate: empty prompt or negative n_predict");
  }
  const int context = ContextSize();
  if (config.n_predict > context ||
      prompt.size() > static_cast<std::size_t>(context - config.n_predict)) {
    throw std::out_of_range("Generate: request exceeds context window");
  }
  if (!config.n_predict) {
    return {};
  }

  const auto begin = Clock::now();
  InferenceStats stats;
  stats.prompt_tokens = static_cast<int>(prompt.size());
  EnsureCache(stats.prompt_tokens + config.n_predict);
  stats.reused_tokens = MatchPrefix(prompt);
  std::vector<int> suffix;
  if (stats.reused_tokens > 0) {
    suffix.assign(prompt.begin() + stats.reused_tokens, prompt.end());
  }
  const auto& input = stats.reused_tokens ? suffix : prompt;

  const auto params = sampling_params_;
  MiniSampler sampler(params);
  auto timer = Clock::now();
  auto logits =
      Backend::ForwardBatch(model_, input, stats.reused_tokens, *cache_);
  stats.prefill_ms = ElapsedMs(timer);

  const auto limit = static_cast<std::size_t>(config.n_predict);
  std::vector<int> output;
  output.reserve(limit);
  int pos = stats.prompt_tokens;
  while (true) {
    timer = Clock::now();
    const int next = sampler.Sample(logits, params);
    stats.sample_ms += ElapsedMs(timer);
    output.push_back(next);
    if (next == config.eos_id) {
      break;
    }
    if (config.on_token) {
      config.on_token(next);
    }
    if (output.size() == limit) {
      break;
    }

    timer = Clock::now();
    logits = Backend::ForwardToken(model_, next, pos++, *cache_);
    stats.decode_ms += ElapsedMs(timer);
  }

  UpdateHistory(prompt, output);
  stats.generated_tokens = static_cast<int>(output.size());
  stats.decode_tokens = stats.generated_tokens - 1;
  stats.total_ms = ElapsedMs(begin);
  FinishTurn(stats);
  return output;
}

}  // namespace mini_llama
