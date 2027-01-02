#!/usr/bin/env python3
"""Write a dflash GGUF from a safetensors draft and a config.json.

Two-dimensional weights are stored as Q8_0 (fp16 scale, then 32 int8
values). Norms and convolution bases stay F32. Tokenizer metadata is
copied from an existing dflash GGUF or from the target model's file. The source has no token-embedding
norm, so the file does not either and the token table is used raw. A
target-layer list is taken from aux_hidden_state_layer_ids and written
unchanged. The draft vocabulary is the full codebook width. Context
length is the larger of the trained length and the length in that GGUF:
the cache is the sliding window, and the loader rejects a request past
this key.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ALIGN = 32
GGML_F32 = 0
GGML_F16 = 1
GGML_Q8_0 = 8
GGML_BF16 = 30

# Value types in the GGUF header.
U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = range(13)
FIXED = {U8: 1, I8: 1, U16: 2, I16: 2, U32: 4, I32: 4, F32: 4, BOOL: 1,
         U64: 8, I64: 8, F64: 8}

# Safetensors suffix -> (gguf suffix, quantize as Q8_0).
LAYER_MAP = {
    "attention_conv.base_kernel": ("attn_conv_base", False),
    "attention_conv.kernel_projection.weight": ("attn_conv_proj.weight", True),
    "input_layernorm.weight": ("attn_norm.weight", False),
    "mlp.down_proj.weight": ("ffn_down.weight", True),
    "mlp.gate_proj.weight": ("ffn_gate.weight", True),
    "mlp.up_proj.weight": ("ffn_up.weight", True),
    "mlp_conv.base_kernel": ("ffn_conv_base", False),
    "mlp_conv.kernel_projection.weight": ("ffn_conv_proj.weight", True),
    "post_attention_layernorm.weight": ("ffn_norm.weight", False),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", False),
    "self_attn.k_proj.weight": ("attn_k.weight", True),
    "self_attn.o_proj.weight": ("attn_output.weight", True),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", False),
    "self_attn.q_proj.weight": ("attn_q.weight", True),
    "self_attn.v_proj.weight": ("attn_v.weight", True),
}

SHARED = (
    ("hidden_norm.weight", "enc.output_norm.weight", False),
    ("fc.weight", "fc.weight", True),
    ("norm.weight", "output_norm.weight", False),
    ("candidate_selector.hidden_projection.weight", "selector_hidden.weight", True),
    ("candidate_selector.predecessor_codebook", "selector_predecessor.weight", True),
    ("candidate_selector.successor_codebook", "selector_successor.weight", True),
)


def die(message):
    raise SystemExit(message)


def read_exact(handle, count):
    data = handle.read(count)
    if len(data) != count:
        die(f"short read ({len(data)} of {count})")
    return data


def align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def consume_value(handle, value_type):
    if value_type in FIXED:
        read_exact(handle, FIXED[value_type])
        return
    if value_type == STRING:
        length = struct.unpack("<Q", read_exact(handle, 8))[0]
        read_exact(handle, length)
        return
    if value_type == ARRAY:
        element_type = struct.unpack("<I", read_exact(handle, 4))[0]
        count = struct.unpack("<Q", read_exact(handle, 8))[0]
        if element_type in FIXED:
            read_exact(handle, FIXED[element_type] * count)
            return
        for _ in range(count):
            consume_value(handle, element_type)
        return
    die(f"unsupported GGUF value type {value_type}")


def read_value_bytes(handle, value_type):
    start = handle.tell()
    consume_value(handle, value_type)
    end = handle.tell()
    handle.seek(start)
    return read_exact(handle, end - start)


def read_gguf(path):
    """KV pairs as (key, type, raw value) and tensor infos."""
    with open(path, "rb") as handle:
        if read_exact(handle, 4) != b"GGUF":
            die(f"{path} is not a GGUF file")
        version = struct.unpack("<I", read_exact(handle, 4))[0]
        if version != 3:
            die(f"{path} has GGUF version {version}")
        tensor_count, kv_count = struct.unpack("<QQ", read_exact(handle, 16))
        pairs = []
        alignment = ALIGN
        for _ in range(kv_count):
            key_len = struct.unpack("<Q", read_exact(handle, 8))[0]
            key = read_exact(handle, key_len).decode("utf-8")
            value_type = struct.unpack("<I", read_exact(handle, 4))[0]
            raw = read_value_bytes(handle, value_type)
            if key == "general.alignment" and value_type == U32:
                alignment = struct.unpack("<I", raw)[0]
            pairs.append((key, value_type, raw))
        tensors = []
        for _ in range(tensor_count):
            name_len = struct.unpack("<Q", read_exact(handle, 8))[0]
            name = read_exact(handle, name_len).decode("utf-8")
            n_dims = struct.unpack("<I", read_exact(handle, 4))[0]
            dims = struct.unpack("<" + "Q" * n_dims, read_exact(handle, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", read_exact(handle, 12))
            tensors.append((name, dims, ggml_type, offset))
        data_start = align_up(handle.tell(), alignment)
        return pairs, tensors, data_start, alignment


def tensor_bytes(path, data_start, dims, ggml_type, offset):
    count = 1
    for dim in dims:
        count *= dim
    if ggml_type == GGML_F32:
        width = 4
    elif ggml_type in (GGML_F16, GGML_BF16):
        width = 2
    else:
        die(f"token-embedding norm type {ggml_type} is not F32, F16, or BF16")
    with open(path, "rb") as handle:
        handle.seek(data_start + offset)
        return ggml_type, read_exact(handle, count * width)


def to_f32(ggml_type, raw):
    if ggml_type == GGML_F32:
        return np.frombuffer(raw, dtype=np.float32).copy()
    if ggml_type == GGML_F16:
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    raw_u16 = np.frombuffer(raw, dtype=np.uint16)
    return (raw_u16.astype(np.uint32) << 16).view(np.float32).copy()


class Header:
    def __init__(self):
        self.blob = bytearray()
        self.count = 0

    def _key(self, key, value_type):
        encoded = key.encode("utf-8")
        self.blob += struct.pack("<Q", len(encoded))
        self.blob += encoded
        self.blob += struct.pack("<I", value_type)
        self.count += 1

    def add_u32(self, key, value):
        self._key(key, U32)
        self.blob += struct.pack("<I", int(value))

    def add_f32(self, key, value):
        self._key(key, F32)
        self.blob += struct.pack("<f", float(value))

    def add_bool(self, key, value):
        self._key(key, BOOL)
        self.blob += struct.pack("<B", 1 if value else 0)

    def add_str(self, key, value):
        self._key(key, STRING)
        encoded = value.encode("utf-8")
        self.blob += struct.pack("<Q", len(encoded))
        self.blob += encoded

    def add_u32_array(self, key, values):
        self._key(key, ARRAY)
        self.blob += struct.pack("<IQ", U32, len(values))
        for value in values:
            self.blob += struct.pack("<I", int(value))

    def add_bool_array(self, key, values):
        self._key(key, ARRAY)
        self.blob += struct.pack("<IQ", BOOL, len(values))
        for value in values:
            self.blob += struct.pack("<B", 1 if value else 0)

    def add_raw(self, key, value_type, raw):
        self._key(key, value_type)
        self.blob += raw


def index_safetensors(path):
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", read_exact(handle, 8))[0]
        header = json.loads(read_exact(handle, header_len))
    base = 8 + header_len
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        tensors[name] = {
            "dtype": meta["dtype"],
            "shape": tuple(int(dim) for dim in meta["shape"]),
            "start": base + int(start),
            "end": base + int(end),
        }
    return tensors


def load_f32(path, info):
    with open(path, "rb") as handle:
        handle.seek(info["start"])
        raw = read_exact(handle, info["end"] - info["start"])
    dtype = info["dtype"]
    shape = info["shape"]
    if dtype == "BF16":
        values = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(
            np.float32
        )
    elif dtype == "F32":
        values = np.frombuffer(raw, dtype=np.float32).copy()
    elif dtype == "F16":
        values = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        die(f"unsupported dtype {dtype}")
    return np.ascontiguousarray(values.reshape(shape), dtype=np.float32)


def quantize_q8_0(array):
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.ndim < 2 or array.shape[-1] % 32 != 0:
        die(f"Q8_0 shape {array.shape} is not a matrix with a multiple of 32 columns")
    rows = int(np.prod(array.shape[:-1]))
    cols = array.shape[-1]
    blocks = array.reshape(rows, cols // 32, 32)
    peak = np.max(np.abs(blocks), axis=2)
    scale = peak / 127.0
    inverse = np.zeros_like(scale)
    np.divide(1.0, scale, out=inverse, where=scale != 0)
    codes = np.clip(np.rint(blocks * inverse[:, :, None]), -128, 127).astype(np.int8)
    packed = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    packed[:, :, :2] = scale.astype(np.float16).view(np.uint8).reshape(rows, cols // 32, 2)
    packed[:, :, 2:] = codes.view(np.uint8)
    blob = packed.reshape(-1).tobytes()
    first = array.reshape(rows, cols)[0, :32]
    stored = np.frombuffer(blob[:2], dtype=np.float16).astype(np.float32)[0]
    recon = stored * np.frombuffer(blob[2:34], dtype=np.int8).astype(np.float32)
    error = float(np.max(np.abs(recon - first)))
    if not np.isfinite(error) or error > abs(float(stored)) + 1e-5:
        die(f"Q8_0 round trip error {error}")
    return blob


def find_source(index, name):
    if name in index:
        return name
    dotted = name + ".weight"
    if dotted in index:
        return dotted
    die(f"safetensors is missing {name}")


def require(obj, key):
    if key not in obj or obj[key] is None:
        die(f"config is missing {key}")
    return obj[key]


def plan(config, index):
    layer_cfg = require(config, "transformer_layer_config")
    hidden = int(require(layer_cfg, "hidden_size"))
    intermediate = int(require(layer_cfg, "intermediate_size"))
    heads = int(require(layer_cfg, "num_attention_heads"))
    kv_heads = int(require(layer_cfg, "num_key_value_heads"))
    head_dim = int(require(layer_cfg, "head_dim"))
    n_layers = int(require(layer_cfg, "num_hidden_layers"))
    context = int(require(layer_cfg, "max_position_embeddings"))
    window = int(require(layer_cfg, "sliding_window"))
    eps = float(require(layer_cfg, "rms_norm_eps"))
    rope = layer_cfg.get("rope_parameters") or {}
    theta = float(rope.get("rope_theta", layer_cfg.get("rope_theta", 0)))
    if theta <= 0:
        die("config is missing rope_theta")
    layer_types = list(require(layer_cfg, "layer_types"))
    if len(layer_types) != n_layers:
        die("layer_types length does not match num_hidden_layers")
    taps = [int(value) for value in require(config, "aux_hidden_state_layer_ids")]
    if not taps or taps != sorted(set(taps)):
        die("aux_hidden_state_layer_ids must be strictly increasing")
    if "sliding_window_non_causal" not in config:
        die("config is missing sliding_window_non_causal")
    causal = not bool(config["sliding_window_non_causal"])
    if "sample_from_anchor" not in config:
        die("config is missing sample_from_anchor")
    block_size = int(require(config, "block_size"))
    conv_kernel = int(require(config, "conv_kernel_size"))
    conv_group = int(require(config, "conv_group_size"))
    rank = int(require(config, "selector_rank"))
    top_k = int(require(config, "selector_top_k"))
    draft_vocab = int(require(config, "draft_vocab_size"))
    mask = int(require(config, "mask_token_id"))
    if int(require(layer_cfg, "vocab_size")) != draft_vocab:
        die("transformer vocab_size does not match draft_vocab_size")
    if hidden % conv_group != 0 or window < block_size or block_size < 2:
        die("conv group, window, or block size is inconsistent")

    used = set()
    planned = []

    def add(source_name, gguf_name, quantize):
        key = find_source(index, source_name)
        used.add(key)
        info = index[key]
        planned.append((key, gguf_name, quantize, info["shape"]))

    for source_name, gguf_name, quantize in SHARED:
        add(source_name, gguf_name, quantize)
    for layer in range(n_layers):
        for suffix, (gguf_suffix, quantize) in sorted(LAYER_MAP.items()):
            add(f"layers.{layer}.{suffix}", f"blk.{layer}.{gguf_suffix}", quantize)
    unused = sorted(set(index) - used)
    if unused:
        die("unmapped tensors: " + ", ".join(unused[:8]))

    fc_shape = next(shape for _, name, _, shape in planned if name == "fc.weight")
    if fc_shape != (hidden, len(taps) * hidden):
        die(f"fc.weight shape {fc_shape} is not {(hidden, len(taps) * hidden)}")
    for gguf_name in ("selector_predecessor.weight", "selector_successor.weight"):
        shape = next(item[3] for item in planned if item[1] == gguf_name)
        if shape != (draft_vocab, rank):
            die(f"{gguf_name} shape {shape} is not {(draft_vocab, rank)}")
    meta = {
        "hidden": hidden,
        "intermediate": intermediate,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "n_layers": n_layers,
        "context": context,
        "window": window,
        "eps": eps,
        "theta": theta,
        "layer_types": layer_types,
        "taps": taps,
        "causal": causal,
        "sample_from_anchor": bool(config["sample_from_anchor"]),
        "block_size": block_size,
        "conv_kernel": conv_kernel,
        "conv_group": conv_group,
        "rank": rank,
        "top_k": top_k,
        "draft_vocab": draft_vocab,
        "mask": mask,
    }
    return meta, planned


def write_gguf(out_path, header, tensor_blobs):
    infos = bytearray()
    offset = 0
    offsets = []
    for name, ggml_type, dims, blob in tensor_blobs:
        offsets.append(offset)
        encoded = name.encode("utf-8")
        infos += struct.pack("<Q", len(encoded))
        infos += encoded
        infos += struct.pack("<I", len(dims))
        for dim in dims:
            infos += struct.pack("<Q", int(dim))
        infos += struct.pack("<IQ", ggml_type, offset)
        offset = align_up(offset + len(blob), ALIGN)
    file_header = bytearray(b"GGUF")
    file_header += struct.pack("<IQQ", 3, len(tensor_blobs), header.count)
    file_header += header.blob
    file_header += infos
    pad = align_up(len(file_header), ALIGN) - len(file_header)
    with open(out_path, "wb") as handle:
        handle.write(file_header)
        handle.write(b"\0" * pad)
        data_start = handle.tell()
        for index, (_, _, _, blob) in enumerate(tensor_blobs):
            while handle.tell() - data_start < offsets[index]:
                handle.write(b"\0")
            handle.write(blob)
            tail = align_up(len(blob), ALIGN) - len(blob)
            if tail:
                handle.write(b"\0" * tail)


def decode_scalar(value_type, raw):
    if value_type == U32:
        return struct.unpack("<I", raw)[0]
    if value_type == F32:
        return struct.unpack("<f", raw)[0]
    if value_type == BOOL:
        return raw[0] == 1
    if value_type == ARRAY and struct.unpack("<I", raw[:4])[0] == U32:
        count = struct.unpack("<Q", raw[4:12])[0]
        return list(struct.unpack("<" + "I" * count, raw[12:12 + 4 * count]))
    return None


def self_check(path, meta):
    pairs, tensors, _, _ = read_gguf(path)
    found = {key: decode_scalar(value_type, raw) for key, value_type, raw in pairs}
    expect = {
        "general.architecture": None,
        "dflash.block_count": meta["n_layers"],
        "dflash.attention.sliding_window": meta["window"],
        "dflash.attention.causal": meta["causal"],
        "dflash.sample_from_anchor": meta["sample_from_anchor"],
        "dflash.target_layers": meta["taps"],
        "tokenizer.ggml.mask_token_id": meta["mask"],
        "dflash.block_size": meta["block_size"],
        "dflash.context_length": meta["context"],
    }
    arch = next(raw for key, _, raw in pairs if key == "general.architecture")
    if arch[8:] != b"dflash":
        die("self-check: architecture is not dflash")
    for key, value in expect.items():
        if key == "general.architecture":
            continue
        if found.get(key) != value:
            die(f"self-check: {key} is {found.get(key)!r}, expected {value!r}")
    names = {name for name, _, _, _ in tensors}
    for required in ("fc.weight", "selector_predecessor.weight"):
        if required not in names:
            die(f"self-check: missing {required}")
    if "token_embd_norm.weight" in names:
        die("self-check: token_embd_norm.weight was not in the source")
    predecessor = next(item for item in tensors if item[0] == "selector_predecessor.weight")
    vocab = int(np.prod(predecessor[1]) // meta["rank"])
    if vocab != meta["draft_vocab"]:
        die(f"self-check: codebook vocab {vocab}")


def main():
    if sys.byteorder != "little":
        die("this writer packs Q8_0 for a little-endian machine")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_dir", type=Path)
    parser.add_argument("tokenizer_gguf", type=Path)
    parser.add_argument("out_gguf", type=Path)
    parser.add_argument(
        "--context", type=int, default=0,
        help="context length to write when it is the largest of the three")
    args = parser.parse_args()
    weights_path = args.src_dir / "model.safetensors"
    config = json.loads((args.src_dir / "config.json").read_text())
    print(f"SOURCE_BYTES={weights_path.stat().st_size}", flush=True)
    print(f"SOURCE_SHA256={sha256_file(weights_path)}", flush=True)
    index = index_safetensors(weights_path)
    meta, planned = plan(config, index)

    pairs, _, _, _ = read_gguf(args.tokenizer_gguf)
    copied_context = 0
    for key, value_type, raw in pairs:
        if key == "dflash.context_length" and value_type == U32 and len(raw) == 4:
            copied_context = struct.unpack("<I", raw)[0]
            break
    trained_context = meta["context"]
    # The cache is the sliding window. The loader rejects a request past
    # context_length, so keep the larger of the trained length and the
    # length already recorded in the tokenizer GGUF.
    meta["context"] = max(trained_context, copied_context, args.context)
    if meta["context"] <= 0:
        die("context length is missing")
    print(
        f"CONTEXT_TRAINED={trained_context} CONTEXT={meta['context']}",
        flush=True,
    )
    header = Header()
    header.add_str("general.architecture", "dflash")
    header.add_u32("general.alignment", ALIGN)
    header.add_u32("general.quantization_version", 2)
    header.add_u32("general.file_type", 7)
    header.add_u32("dflash.block_count", meta["n_layers"])
    header.add_u32("dflash.context_length", meta["context"])
    header.add_u32("dflash.embedding_length", meta["hidden"])
    header.add_u32("dflash.feed_forward_length", meta["intermediate"])
    header.add_u32("dflash.attention.head_count", meta["heads"])
    header.add_u32("dflash.attention.head_count_kv", meta["kv_heads"])
    header.add_bool("dflash.attention.causal", meta["causal"])
    header.add_f32("dflash.rope.freq_base", meta["theta"])
    header.add_u32("dflash.rope.dimension_count", meta["head_dim"])
    header.add_f32("dflash.attention.layer_norm_rms_epsilon", meta["eps"])
    header.add_u32("dflash.attention.key_length", meta["head_dim"])
    header.add_u32("dflash.attention.value_length", meta["head_dim"])
    header.add_u32("dflash.block_size", meta["block_size"])
    header.add_u32("dflash.conv_kernel_size", meta["conv_kernel"])
    header.add_u32("dflash.conv_group_size", meta["conv_group"])
    header.add_u32("dflash.selector_rank", meta["rank"])
    header.add_u32("dflash.selector_top_k", meta["top_k"])
    header.add_u32_array("dflash.target_layers", meta["taps"])
    header.add_u32("dflash.attention.sliding_window", meta["window"])
    header.add_bool_array(
        "dflash.attention.sliding_window_pattern",
        [kind == "sliding_attention" for kind in meta["layer_types"]],
    )
    header.add_bool("dflash.sample_from_anchor", meta["sample_from_anchor"])
    for key, value_type, raw in pairs:
        if not key.startswith("tokenizer."):
            continue
        if key == "tokenizer.ggml.mask_token_id":
            continue
        header.add_raw(key, value_type, raw)
    # A target model's own file serves as well and has no mask token.
    header.add_u32("tokenizer.ggml.mask_token_id", meta["mask"])

    blobs = []
    for source_name, gguf_name, quantize, shape in planned:
        array = load_f32(weights_path, index[source_name])
        if quantize:
            blob = quantize_q8_0(array)
            ggml_type = GGML_Q8_0
        else:
            blob = np.ascontiguousarray(array, dtype=np.float32).tobytes()
            ggml_type = GGML_F32
        # ne[0] is the contiguous dimension.
        blobs.append((gguf_name, ggml_type, tuple(reversed(shape)), blob))
        del array
        print(f"PACKED {gguf_name} {shape} type={ggml_type}", flush=True)
    write_gguf(args.out_gguf, header, blobs)
    self_check(args.out_gguf, meta)
    print(
        f"WROTE {args.out_gguf} bytes={args.out_gguf.stat().st_size} "
        f"sha256={sha256_file(args.out_gguf)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
