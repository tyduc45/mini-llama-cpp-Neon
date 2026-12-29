"""Independent GGUF decoding and full-sequence Qwen2 CPU forward pass."""

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType, GGUFReader


def decode_q8(tensor):
    # Each block stores a little-endian half and 32 signed integer weights.
    blocks = tensor.data.reshape(-1, 34)
    scales = blocks[:, :2].view("<f2").astype(np.float32)
    values = blocks[:, 2:].view(np.int8)
    return (values * scales).reshape(tuple(reversed(tensor.shape)))


def check_decoded(name, values, stream):
    """Compare every decoded element without keeping another model in RAM."""
    flat = values.ravel()
    chunk_size = 1 << 20
    for start in range(0, flat.size, chunk_size):
        expected = flat[start:start + chunk_size]
        raw = stream.read(expected.nbytes)
        if len(raw) != expected.nbytes:
            raise ValueError(f"Truncated C++ weight stream at {name}")
        actual = np.frombuffer(raw, dtype="<f4")
        if not np.array_equal(actual, expected):
            offset = start + np.flatnonzero(actual != expected)[0]
            raise ValueError(f"Decoded weight mismatch at {name}[{offset}]")


def load_weights(reader, stream):
    weights = {}
    count = elements = 0
    for tensor in reader.tensors:
        if tensor.tensor_type == GGMLQuantizationType.Q8_0:
            values = decode_q8(tensor)
            if stream is not None:
                check_decoded(tensor.name, values, stream)
            count += 1
            elements += values.size
        elif tensor.tensor_type == GGMLQuantizationType.F32:
            values = tensor.data.copy()
        else:
            raise ValueError(f"Unsupported {tensor.name}: {tensor.tensor_type}")
        weights[tensor.name] = torch.from_numpy(values)
    if stream is not None:
        if stream.read(1) or not count:
            raise ValueError("Unexpected Q8_0 stream length or no Q8_0 weights")
        print(f"Exact match for {count} Q8_0 tensors ({elements} elements)")
    return weights


def rotate(x, angles):
    first, second = x.chunk(2, dim=-1)
    cos, sin = angles.cos(), angles.sin()
    return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)


@torch.inference_mode()
def forward(model_path, tokens, stream=None):
    """Return [positions, vocab] scores, optionally checking streamed C++ weights."""
    reader = GGUFReader(str(model_path))
    if reader.get_field("general.architecture").contents() != "qwen2":
        raise ValueError("Expected a Qwen2 GGUF model")

    def config(key):
        return reader.get_field("qwen2." + key).contents()

    weights = load_weights(reader, stream)
    heads = config("attention.head_count")
    kv_heads = config("attention.head_count_kv")
    dim = config("embedding_length")
    width = dim // heads
    eps = config("attention.layer_norm_rms_epsilon")
    theta = config("rope.freq_base")
    frequencies = theta ** (-torch.arange(0, width, 2, dtype=torch.float32) / width)
    angles = torch.outer(torch.arange(len(tokens), dtype=torch.float32), frequencies)

    def norm(x, key):
        return F.rms_norm(x, (dim,), weights[key], eps)

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights.get(key + ".bias"))

    embedding = weights["token_embd.weight"]
    x = F.embedding(torch.tensor(tokens), embedding)
    for layer in range(config("block_count")):
        prefix = f"blk.{layer}."
        h = norm(x, prefix + "attn_norm.weight")

        def project(name, n_heads):
            y = linear(h, prefix + "attn_" + name)
            return y.reshape(len(tokens), n_heads, width).transpose(0, 1)

        q = rotate(project("q", heads), angles)
        k = rotate(project("k", kv_heads), angles)
        v = project("v", kv_heads)
        k = k.repeat_interleave(heads // kv_heads, dim=0)
        v = v.repeat_interleave(heads // kv_heads, dim=0)
        # Compute the entire causal sequence without the C++ incremental KV cache.
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(attn.transpose(0, 1).reshape(len(tokens), dim),
                       prefix + "attn_output")
        h = norm(x, prefix + "ffn_norm.weight")
        gated = F.silu(linear(h, prefix + "ffn_gate")) * linear(h, prefix + "ffn_up")
        x = x + linear(gated, prefix + "ffn_down")

    output = weights.get("output.weight", embedding)
    return F.linear(norm(x, "output_norm.weight"), output).numpy()
