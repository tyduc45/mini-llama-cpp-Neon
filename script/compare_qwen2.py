"""Replay ref token IDs on C++ and PyTorch, comparing all vocabulary scores."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch

from qwen2_baseline import forward


MAX_ABS = 1e-3
MAX_MEAN_ABS = 1e-4
MIN_COSINE = 0.999999


def reference(args, output):
    command = [args.ref, "generate", "--model", args.model, "--backend", "cpu",
               "--threads", str(args.threads), "-p", args.prompt, "-n", str(args.predict),
               "--temperature", "0", "--dump-logits", output]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = result.stdout.decode("utf-8", errors="replace")
    (output.parent / "ref.log").write_text(log, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(log)
    match = re.search(r"^tokens: (\[[0-9, ]*\])$", log, re.MULTILINE)
    if not match:
        raise ValueError("No prompt token IDs in ref output")
    prompt = json.loads(match.group(1))
    generated = [int(x) for x in (output / "generation_tokens.txt").read_text().split()]
    # The last sampled token has no subsequent forward pass.
    tokens = prompt + generated[:-1]
    if not prompt or len(list(output.glob("logits_step*.bin"))) != len(tokens):
        raise ValueError("Reference step count does not match token sequence")
    return tokens, len(prompt)


def baseline(args, tokens):
    command = [args.bin_dir / "verify_gguf_weights", args.model, "--dump-q8"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        logits = forward(args.model, tokens, proc.stdout)
    if proc.returncode:
        raise RuntimeError(f"Weight verification failed with exit code {proc.returncode}")
    return logits


def metrics(actual, expected, top_a, top_b):
    if actual.shape != expected.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} vs {expected.shape}")
    a, b = actual.astype(np.float64), expected.astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite logits")
    error = np.abs(a - b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return dict(max_abs=float(error.max()), mean_abs=float(error.mean()),
                cosine=float(np.dot(a, b) / norm) if norm else 0.0,
                worst_id=int(error.argmax()), top1=bool(top_a[0] == top_b[0]),
                top5_overlap=len(set(top_a) & set(top_b)))


def passed(result):
    return (result["max_abs"] <= MAX_ABS and result["mean_abs"] <= MAX_MEAN_ABS
            and result["cosine"] >= MIN_COSINE and result["top1"])


def compare(directory, tokens, prompt_size, pytorch):
    records = []
    ok = True
    for pos, token in enumerate(tokens):
        filename = f"logits_step{pos}.bin"
        scores = {name: np.fromfile(directory / name / filename, dtype="<f4")
                  for name in ("cpp", "ref")}
        scores["torch"] = pytorch[pos]
        top = {name: np.argsort(x)[-5:][::-1].tolist() for name, x in scores.items()}
        record = dict(pos=pos, token=token, phase="prefill" if pos < prompt_size else "decode",
                      top5=top, comparisons={})
        for left, right in (("cpp", "ref"), ("cpp", "torch"), ("torch", "ref")):
            key = f"{left}/{right}"
            m = metrics(scores[left], scores[right], top[left], top[right])
            record["comparisons"][key] = m
            ok &= passed(m)
            print(f"{pos:2} {key:11} max={m['max_abs']:.3e} mean={m['mean_abs']:.3e} "
                  f"cos={m['cosine']:.10f} top1={top[left][0]}/{top[right][0]} "
                  f"top5={m['top5_overlap']}/5")
        records.append(record)
    summary = {}
    for pair in records[0]["comparisons"]:
        rows = [step["comparisons"][pair] for step in records]
        summary[pair] = dict(
            max_abs=max(row["max_abs"] for row in rows),
            mean_abs=sum(row["mean_abs"] for row in rows) / len(rows),
            min_cosine=min(row["cosine"] for row in rows),
            top1_matches=sum(row["top1"] for row in rows),
            top5_set_matches=sum(row["top5_overlap"] == 5 for row in rows),
        )
    limits = dict(max_abs=MAX_ABS, mean_abs=MAX_MEAN_ABS, min_cosine=MIN_COSINE)
    report = dict(passed=ok, vocab_size=pytorch.shape[1], limits=limits,
                  summary=summary, steps=records)
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not ok:
        raise SystemExit("Logit comparison failed")
    print(f"PASS: {len(tokens)} steps x {pytorch.shape[1]} logits per implementation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ref", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, default=Path("build-forward/test"))
    parser.add_argument("--output", type=Path, default=Path("build-forward/comparisons"))
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--predict", type=int, default=4)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1 or args.predict < 1:
        parser.error("--threads and --predict must be positive")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=args.output, prefix="qwen2-"))
    print("Results:", directory, flush=True)
    tokens, prompt_size = reference(args, directory / "ref")
    subprocess.run([args.bin_dir / "verify_qwen2_forward", args.model, directory / "cpp",
                    *map(str, tokens)], check=True)
    logits = baseline(args, tokens)
    np.save(directory / "torch.npy", logits)
    compare(directory, tokens, prompt_size, logits)


if __name__ == "__main__":
    main()
