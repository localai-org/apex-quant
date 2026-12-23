#!/usr/bin/env python3
"""
estimate_config_size.py — predict the on-disk size of a tensor-type config

Reads a tensor inventory (name -> [numel, stays_f32]) plus a --tensor-type-file
config and reports the resulting GGUF size, without quantizing anything.

Its purpose is the matched-size constraint: an A/B between two allocations is
only interpretable if both land at the same size, and finding that out after a
6-hour quantize run on OVH is expensive.

Accuracy: validated against three published Qwen3.8-27B GGUFs (unsloth
UD-Q4_K_XL, bartowski Q4_K_M, ggml-org Q4_K_M) to within 0.1%.

IQ2_S is 82 bytes per 256 weights = 2.5625 bpw (it was 2.5 before; that put
IQ2_S-heavy estimates about 0.1 GB low). With the 4-field inventory
models/qwen4_35b_tensors.json the estimate matches the published Qwen4-35B-A3B
I-Mini (26.208 GB) and I-Compact (29.266 GB) tables to within 1 MB.

Block-size legality: llama.cpp will not quantize a tensor to a type whose block
size does not divide ne[0]. It does not error - it silently promotes to a
compatible type (tensor_type_fallback, llama-quant.cpp), and the promotion is
often MORE expensive than what you asked for: Q5_K -> Q5_1 is 5.5 -> 6.0 bpw,
Q6_K -> Q8_0 is 6.5625 -> 8.5. On qwen4exp, where 51.9% of the parameters live
in tensors with ne[0] of 160 or 640, ignoring this makes the estimate fiction.
Inventories carrying ne[0] (3-field form) get this modelled; 2-field inventories
predate it and are assumed legal.

Usage:
    ./scripts/estimate_config_size.py --inventory models/qwen38_27b_tensors.json \
        --config configs/qwen38_27b_dense_hybrid.txt --base Q5_K
    ./scripts/estimate_config_size.py ... --quiet     # just the number, in GB
"""

import argparse
import json
import re
import sys
from collections import defaultdict

# Effective bits-per-weight including super-block scale/min overhead.
BPW = {
    "F32": 32.0, "F16": 16.0, "BF16": 16.0,
    "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5,
    "Q5_0": 5.5, "Q4_0": 4.5, "Q5_1": 6.0, "Q4_1": 5.0, "MXFP4": 4.25,
    "IQ4_XS": 4.25, "IQ4_NL": 4.5,
    "Q3_K": 3.4375, "IQ3_S": 3.4375, "IQ3_XXS": 3.0625,
    "Q2_K": 2.625, "IQ2_S": 2.5625, "IQ2_XS": 2.3125, "IQ2_XXS": 2.0625,
    "IQ1_M": 1.75, "IQ1_S": 1.5625,
}

# ggml block size per type. A type is legal for a tensor only if it divides ne[0].
BLCK = {
    "F32": 1, "F16": 1, "BF16": 1,
    "Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q8_0": 32,
    "IQ4_NL": 32, "MXFP4": 32,
    "Q2_K": 256, "Q3_K": 256, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256,
    "IQ1_S": 256, "IQ1_M": 256, "IQ2_XXS": 256, "IQ2_XS": 256, "IQ2_S": 256,
    "IQ3_XXS": 256, "IQ3_S": 256, "IQ4_XS": 256,
}

# llama.cpp's tensor_type_fallback (src/llama-quant.cpp), transcribed exactly.
# Note these are PROMOTIONS: every one costs more bits than the type requested.
FALLBACK = {
    "IQ1_S": "IQ4_NL", "IQ1_M": "IQ4_NL", "IQ2_XXS": "IQ4_NL", "IQ2_XS": "IQ4_NL",
    "IQ2_S": "IQ4_NL", "IQ3_XXS": "IQ4_NL", "IQ3_S": "IQ4_NL", "IQ4_XS": "IQ4_NL",
    "Q2_K": "Q4_0", "Q3_K": "Q4_0",
    "Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0",
}


def legalize(qtype, ne0):
    """Apply llama.cpp's fallback. Returns (effective_type, was_promoted)."""
    if ne0 is None or ne0 % BLCK.get(qtype, 256) == 0:
        return qtype, False
    got = FALLBACK.get(qtype, qtype)
    if ne0 % BLCK.get(got, 256) != 0:
        got = "F16"      # llama.cpp's last resort for an unusual shape
    return got, True


# Tensors below this many elements are norms/biases that llama.cpp keeps at F32.
# Used only for 2-field inventories, which carry no shape. With ne[0] available the
# 1-D test below is exact, and the size floor is actively wrong: it hid
# blk.N.ple_conv1d ([4, 10240], 40 960 elements) on qwen4exp, a 2-D tensor that
# llama.cpp really does try to quantize and then falls back to F16 on, because
# ne[0]=4 divides by neither 256 nor 32.
F32_FLOOR = 100_000


def load_inventory(path):
    with open(path) as f:
        blob = json.load(f)
    return blob["tensors"] if "tensors" in blob else blob


def load_config(path):
    """Parse a --tensor-type-file into an ordered list of (pattern, type)."""
    rules = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            pat, qtype = line.rsplit("=", 1)
            rules.append((pat.strip(), qtype.strip().upper()))
    return rules


def match_type(name, rules):
    """llama-quantize semantics: entries are regex-matched, first match wins."""
    for pat, qtype in rules:
        try:
            if re.search(pat, name):
                return qtype
        except re.error:
            if pat == name:
                return qtype
    return None


def estimate(inventory, rules, base):
    total_bits = 0.0
    by_type = defaultdict(int)
    uncovered = 0
    promoted = []

    for name, rec in inventory.items():
        numel, stays_f32 = rec[0], rec[1]
        ne0 = rec[2] if len(rec) > 2 else None
        forced = rec[3].upper() if len(rec) > 3 else None
        # a 1-D tensor (numel == ne[0]) is a norm or bias: llama.cpp leaves it F32.
        # Anything 2-D is a candidate for quantization however small, so it must go
        # through legalize() rather than being waved through by a size threshold.
        is_1d = ne0 is not None and numel == ne0
        if stays_f32 or is_1d or (ne0 is None and numel < F32_FLOOR):
            total_bits += numel * 32.0
            by_type["F32 (norms)"] += numel
            continue

        # 4-field inventories can name a type the quantizer ends on whatever the
        # config says (e.g. output.weight -> Q6_K when unpinned; tensors it leaves F16).
        qtype = forced or match_type(name, rules)
        if qtype is None:
            qtype = base
            uncovered += 1

        if qtype not in BPW:
            raise SystemExit(f"unknown quant type {qtype!r} (tensor {name})")

        eff, was_promoted = legalize(qtype, ne0)
        if was_promoted:
            promoted.append((name, ne0, qtype, eff))

        total_bits += numel * BPW[eff]
        by_type[eff] += numel

    return total_bits / 8 / 1e9, by_type, uncovered, promoted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--base", default="Q5_K",
                    help="ftype for tensors the config does not cover (default: Q5_K)")
    ap.add_argument("--quiet", action="store_true", help="print only the size in GB")
    args = ap.parse_args()

    inventory = load_inventory(args.inventory)
    rules = load_config(args.config)
    size_gb, by_type, uncovered, promoted = estimate(inventory, rules, args.base.upper())

    if args.quiet:
        print(f"{size_gb:.3f}")
        return

    total_params = sum(v[0] for v in inventory.values())
    if promoted:
        print(f"\n!! {len(promoted)} tensors promoted by llama.cpp (ne[0] not divisible "
              f"by the block size). Each costs MORE than requested:")
        seen = {}
        for name, ne0, want, got in promoted:
            seen.setdefault((ne0, want, got), []).append(name)
        for (ne0, want, got), names in sorted(seen.items(), key=lambda kv: -len(kv[1])):
            print(f"   {len(names):4d}x ne0={ne0:<6} {want:>8} -> {got:<8} "
                  f"({BPW[want]:.4g} -> {BPW[got]:.4g} bpw)   e.g. {names[0]}")
    print(f"config:    {args.config}")
    print(f"inventory: {len(inventory)} tensors, {total_params/1e9:.2f} B params")
    print(f"rules:     {len(rules)}  (uncovered tensors fall back to {args.base.upper()}: {uncovered})")
    print(f"\nestimated size: {size_gb:.2f} GB\n")
    print(f"{'type':<14}{'params':>12}{'share':>9}")
    for qtype, n in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"{qtype:<14}{n/1e9:>10.3f} B{100*n/total_params:>8.1f}%")


if __name__ == "__main__":
    sys.exit(main())
