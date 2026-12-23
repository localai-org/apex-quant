#!/usr/bin/env bash
#
# Tests for scripts/generate_config.sh
#
# Two kinds of test live here:
#   * REGRESSION GUARDS  — assert the MoE path still reproduces the configs that
#     every published APEX repo was built from. These pass today by construction;
#     their job is to fail the day someone changes shared code.
#   * BEHAVIOUR TESTS    — assert the dense/hybrid mode emits what the Qwen3.8-27B
#     experiment arms need.
#
# Usage: ./tests/test_generate_config.sh
#
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GEN="${REPO_ROOT}/scripts/generate_config.sh"
EST="${REPO_ROOT}/scripts/estimate_config_size.py"
INVENTORY="${REPO_ROOT}/models/qwen38_27b_tensors.json"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0

ok()   { printf '  \033[32mPASS\033[0m  %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; [ $# -gt 1 ] && printf '        %s\n' "$2"; FAIL=$((FAIL+1)); }

# Types assigned to a given tensor suffix across all layers, deduplicated.
# Dense configs use anchored, escaped patterns (^blk\.0\.ffn_gate\.weight$=Q5_K),
# so strip the regex metacharacters before matching.
types_for() {
    # $1 = config file, $2 = tensor suffix (e.g. ffn_gate.weight)
    sed 's/[\^$]//g; s/\\//g' "$1" | grep -E "^blk\.[0-9]+\.$2=" | sed 's/.*=//' | sort -u
}

# Does the config assign this exact global tensor?
# NB: no `grep -q` here — it exits on first match, sed then takes SIGPIPE, and
# `set -o pipefail` would turn a successful match into a failed pipeline.
assigns_global() {
    local out
    out=$(sed 's/[\^$]//g; s/\\//g' "$1" | grep -E "^$2=" || true)
    [ -n "$out" ]
}

# ─────────────────────────────────────────────────────────────────────────────
# Regression guards: the MoE path must reproduce committed configs byte-for-byte
# ─────────────────────────────────────────────────────────────────────────────
echo "MoE regression guards (published configs must not drift)"

# prefix:layers:dense_layers — configs known to be current with the generator.
for spec in laguna_xs21:40:1 step37_flash:45:3; do
    prefix="${spec%%:*}"; rest="${spec#*:}"; layers="${rest%%:*}"; dense="${rest##*:}"
    for profile in quality balanced compact mini; do
        committed="${REPO_ROOT}/configs/${prefix}_${profile}.txt"
        [ -f "$committed" ] || continue
        "$GEN" --profile "$profile" --layers "$layers" --dense-layers "$dense" \
               -o "$TMP/regen.txt" 2>/dev/null
        if diff -q "$committed" "$TMP/regen.txt" >/dev/null 2>&1; then
            ok "${prefix}_${profile} reproduced byte-for-byte"
        else
            bad "${prefix}_${profile} drifted" "$(diff "$committed" "$TMP/regen.txt" | head -3 | tr '\n' ' ')"
        fi
    done
done

# The qwen36_35b configs predate shortconv support (added with LFM2, 92f1013), so
# the generator now emits two extra lines per layer that those files do not have.
# Harmless in practice — qwen36 has no shortconv tensors, so llama-quantize ignores
# them — but it means these files cannot serve as a byte-for-byte oracle. Assert
# the drift is EXACTLY that and nothing more, so a real regression still trips.
for profile in quality balanced compact mini; do
    committed="${REPO_ROOT}/configs/qwen36_35b_${profile}.txt"
    [ -f "$committed" ] || continue
    "$GEN" --profile "$profile" --layers 40 --dense-layers 0 -o "$TMP/regen.txt" 2>/dev/null
    if diff <(grep -v 'shortconv' "$committed") <(grep -v 'shortconv' "$TMP/regen.txt") >/dev/null 2>&1; then
        ok "qwen36_35b_${profile} matches apart from known shortconv drift"
    else
        bad "qwen36_35b_${profile} drifted beyond shortconv" \
            "$(diff <(grep -v shortconv "$committed") <(grep -v shortconv "$TMP/regen.txt") | head -3 | tr '\n' ' ')"
    fi
done

# ─────────────────────────────────────────────────────────────────────────────
# Dense/hybrid mode
# ─────────────────────────────────────────────────────────────────────────────
echo
echo "Dense/hybrid mode (Qwen3.8-27B: 64 layers, 48 linear-attn + 16 full-attn)"

DL=64

# --- the dense FFN tensors are the ones that actually exist on a dense model ---
"$GEN" --profile dense-grad --layers "$DL" -o "$TMP/grad.txt" 2>/dev/null
if [ -s "$TMP/grad.txt" ] && [ -n "$(types_for "$TMP/grad.txt" 'ffn_gate\.weight')" ]; then
    ok "dense mode emits blk.N.ffn_gate.weight"
else
    bad "dense mode emits blk.N.ffn_gate.weight" "profile dense-grad produced nothing usable"
fi

if [ -s "$TMP/grad.txt" ] && ! grep -qE 'ffn_(gate|up|down)_exps' "$TMP/grad.txt"; then
    ok "dense mode emits no _exps tensors (they do not exist on a dense model)"
else
    bad "dense mode emits no _exps tensors"
fi

# --- embeddings and output head: 9.3% of this model, currently never emitted ---
if assigns_global "$TMP/grad.txt" 'token_embd\.weight' && \
   assigns_global "$TMP/grad.txt" 'output\.weight'; then
    ok "dense mode pins token_embd.weight and output.weight"
else
    bad "dense mode pins token_embd.weight and output.weight" "left to llama-quantize defaults"
fi

# --- arm B: the layer-position gradient, the lever no shelf quant applies here ---
n_types=$(types_for "$TMP/grad.txt" 'ffn_gate\.weight' | wc -l)
if [ "$n_types" -gt 1 ]; then
    ok "dense-grad applies a layer-position gradient to FFN ($n_types distinct types)"
else
    bad "dense-grad applies a layer-position gradient to FFN" "found $n_types distinct type(s), expected >1"
fi

# --- arm A: the flat control must have no gradient, or it is not a control ---
"$GEN" --profile dense-flat --layers "$DL" -o "$TMP/flat.txt" 2>/dev/null
n_flat=$(types_for "$TMP/flat.txt" 'ffn_gate\.weight' | wc -l)
if [ "$n_flat" -eq 1 ]; then
    ok "dense-flat control has no FFN layer gradient (1 type)"
else
    bad "dense-flat control has no FFN layer gradient" "found $n_flat distinct type(s), expected exactly 1"
fi

# --- arm C: full-attention and linear-attention must be separately assignable ---
"$GEN" --profile dense-hybrid --layers "$DL" -o "$TMP/hybrid.txt" 2>/dev/null
full=$(types_for "$TMP/hybrid.txt" 'attn_q\.weight' | head -1)
lin=$(types_for  "$TMP/hybrid.txt" 'attn_qkv\.weight' | head -1)
if [ -n "$full" ] && [ -n "$lin" ] && [ "$full" != "$lin" ]; then
    ok "dense-hybrid separates full-attn ($full) from linear-attn ($lin)"
else
    bad "dense-hybrid separates full-attn from linear-attn" "full='$full' linear='$lin'"
fi

# dense-grad must NOT yet split them, otherwise arm C tests two changes at once.
# Both must be non-empty: two missing tensors would otherwise compare equal and
# give a vacuous pass.
gfull=$(types_for "$TMP/grad.txt" 'attn_q\.weight' | head -1)
glin=$(types_for  "$TMP/grad.txt" 'attn_qkv\.weight' | head -1)
if [ -n "$gfull" ] && [ -n "$glin" ] && [ "$gfull" = "$glin" ]; then
    ok "dense-grad leaves attention untouched (isolates the FFN lever)"
else
    bad "dense-grad leaves attention untouched" "full='$gfull' linear='$glin' — arm B would confound two levers"
fi

# --- regression: the output-head rule must not swallow attn_output ---
# llama-quantize matches patterns with std::regex_search (unanchored, first match
# wins, llama-quant.cpp:694), so an unanchored "output.weight" rule also matches
# "blk.N.attn_output.weight" and silently mis-quantizes all 16 attention output
# projections. Patterns are anchored to prevent this; assert it stays that way.
aout=$(types_for "$TMP/hybrid.txt" 'attn_output\.weight' | head -1)
ohead=$(sed 's/[\^$]//g; s/\\//g' "$TMP/hybrid.txt" | grep -E '^output\.weight=' | sed 's/.*=//')
if [ -n "$aout" ] && [ "$aout" = "$full" ] && [ "$aout" != "$ohead" ]; then
    ok "attn_output takes the full-attn type ($aout), not the output-head type ($ohead)"
else
    bad "attn_output takes the full-attn type, not the output-head type" \
        "attn_output='$aout' full-attn='$full' output-head='$ohead' — unanchored pattern leak"
fi

# --- the two meanings of "dense" must not collide silently ---
# Guard against passing for the wrong reason: the same invocation *without*
# --dense-layers must succeed, so the rejection is provably about the combination.
if ! "$GEN" --profile dense-grad --layers "$DL" -o /dev/null 2>/dev/null; then
    bad "--arch dense + --dense-layers is rejected" "baseline dense-grad invocation does not even succeed"
elif "$GEN" --profile dense-grad --layers "$DL" --dense-layers 3 -o /dev/null 2>/dev/null; then
    bad "--arch dense + --dense-layers is rejected" "accepted a contradictory combination"
else
    ok "--arch dense + --dense-layers is rejected"
fi

# ─────────────────────────────────────────────────────────────────────────────
# Matched size: the experiment is only interpretable if the arms are same-size
# ─────────────────────────────────────────────────────────────────────────────
echo
echo "Matched-size constraint (arms must be comparable)"

if [ ! -f "$EST" ] || [ ! -f "$INVENTORY" ]; then
    bad "size estimator available" "missing $EST or $INVENTORY"
else
    sizes=()
    for arm in flat grad hybrid; do
        s=$(python3 "$EST" --inventory "$INVENTORY" --config "$TMP/$arm.txt" --quiet 2>/dev/null)
        sizes+=("$s")
    done
    spread=$(python3 -c "
v=[float(x) for x in '${sizes[*]}'.split()]
print(f'{max(v)-min(v):.3f} {min(v):.2f} {max(v):.2f}')" 2>/dev/null)
    delta=$(echo "$spread" | cut -d' ' -f1)
    lo=$(echo "$spread" | cut -d' ' -f2)
    hi=$(echo "$spread" | cut -d' ' -f3)
    if python3 -c "import sys; sys.exit(0 if float('$delta') <= 0.20 else 1)" 2>/dev/null; then
        ok "arms are size-matched (spread ${delta} GB, ${lo}-${hi} GB)"
    else
        bad "arms are size-matched" "spread ${delta} GB exceeds 0.20 GB tolerance (${lo}-${hi} GB)"
    fi

    # The arms must also land in the size class they will be judged against on
    # HuggingFace: Q4_K_M is 17.11-17.77 GB across publishers and unsloth's
    # UD-Q4_K_XL is 17.92 GB, so 17.5-18.0 is that shelf.
    if python3 -c "import sys; sys.exit(0 if 17.5 <= float('$lo') and float('$hi') <= 18.0 else 1)" 2>/dev/null; then
        ok "arms land in the Q4_K_M / UD-Q4_K_XL band (17.5-18.0 GB)"
    else
        bad "arms land in the Q4_K_M / UD-Q4_K_XL band (17.5-18.0 GB)" "got ${lo}-${hi} GB"
    fi
fi


# ─────────────────────────────────────────────────────────────────────────────
# Versioned tiers and Qwen4-35B-A3B (--arch qwen4_moe)
# ─────────────────────────────────────────────────────────────────────────────
echo
echo "Versioned tiers: mini-v1 / compact-v1 keep the old recipes reachable"

QINV="${REPO_ROOT}/models/qwen4_35b_tensors.json"
FIX="${REPO_ROOT}/tests/fixtures"

# On every architecture but qwen4_moe, the -v1 name is the same recipe as the bare name.
for t in mini compact; do
    same=1
    for spec in 40:0 41:0 40:1 45:3; do
        L="${spec%%:*}"; D="${spec##*:}"
        a=$("$GEN" --profile "$t" --layers "$L" --dense-layers "$D" 2>/dev/null | md5sum)
        b=$("$GEN" --profile "$t-v1" --layers "$L" --dense-layers "$D" 2>/dev/null | md5sum)
        [ "$a" = "$b" ] || same=0
    done
    [ "$same" = 1 ] && ok "$t-v1 equals $t on the generic MoE path" || bad "$t-v1 equals $t on the generic MoE path"
done

"$GEN" --profile i-mini-v1 --layers 40 >"$TMP/a.txt" 2>/dev/null
"$GEN" --profile mini --layers 40 >"$TMP/b.txt" 2>/dev/null
cmp -s "$TMP/a.txt" "$TMP/b.txt" && ok "i-mini-v1 is accepted (same as mini-v1)" || bad "i-mini-v1 is accepted"

echo
echo "Qwen4-35B-A3B (arch qwen4_moe): updated Mini and Compact recipes"

q() { "$GEN" --arch qwen4_moe --profile "$1" --layers "${2:-40}" 2>/dev/null; }

q mini-v1 > "$TMP/q_mini_v1.txt"
if cmp -s "$TMP/q_mini_v1.txt" "$FIX/qwen4_moe_mini_v1.txt"; then
    ok "qwen4_moe mini-v1 reproduces the published I-Mini config byte-for-byte"
else
    bad "qwen4_moe mini-v1 reproduces the published I-Mini config" "$(diff "$TMP/q_mini_v1.txt" "$FIX/qwen4_moe_mini_v1.txt" | head -3 | tr '\n' ' ')"
fi

q mini > "$TMP/q_mini.txt"
q compact > "$TMP/q_compact.txt"
n_ov=$(wc -l < "$FIX/qwen4_moe_mini_overrides.txt")
if head -n "$n_ov" "$TMP/q_mini.txt" | cmp -s - "$FIX/qwen4_moe_mini_overrides.txt"; then
    ok "qwen4_moe mini starts with the tested Mini overrides, byte-for-byte"
else
    bad "qwen4_moe mini starts with the Mini overrides" "$(head -n "$n_ov" "$TMP/q_mini.txt" | diff - "$FIX/qwen4_moe_mini_overrides.txt" | head -3 | tr '\n' ' ')"
fi
if cmp -s "$TMP/q_mini.txt" "$FIX/qwen4_moe_mini.txt"; then
    ok "qwen4_moe mini equals the whole tested Mini recipe (overrides + I-Mini base)"
else
    bad "qwen4_moe mini equals the whole tested Mini recipe" "$(diff "$TMP/q_mini.txt" "$FIX/qwen4_moe_mini.txt" | head -3 | tr '\n' ' ')"
fi
# --layers 41 (trunk + MTP) is the same request as --layers 40
q mini 41 | cmp -s - "$TMP/q_mini.txt" && ok "qwen4_moe --layers 41 equals --layers 40" || bad "qwen4_moe --layers 41 equals --layers 40"
"$GEN" --arch qwen4_moe --profile mini --layers 48 >/dev/null 2>&1 \
    && bad "qwen4_moe rejects a wrong layer count" || ok "qwen4_moe rejects a wrong layer count"

# Resolve every tensor of the real inventory with llama-quantize semantics
# (regex_search, first match wins) and compare the resulting types.
cat > "$TMP/resolve.py" <<'PY'
import json, re, sys
inv = json.load(open(sys.argv[1]))["tensors"]
def rules(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line and "=" in line:
            pat, t = line.rsplit("=", 1); out.append((re.compile(pat), t))
    return out
def resolve(path, base):
    r = rules(path); res = {}
    for n in inv:
        res[n] = next((t for rx, t in r if rx.search(n)), base)
    return res
a, b, base = resolve(sys.argv[2], sys.argv[4]), resolve(sys.argv[3], sys.argv[4]), sys.argv[4]
diff = [n for n in inv if a[n] != b[n]]
print(len(diff), diff[:3])
sys.exit(1 if diff else 0)
PY
if out=$(python3 "$TMP/resolve.py" "$QINV" "$TMP/q_mini.txt" "$FIX/qwen4_moe_mini.txt" Q3_K); then
    ok "qwen4_moe mini resolves to the same type as the tested Mini recipe on all tensors of the model"
else
    bad "qwen4_moe mini resolves like the tested Mini recipe" "$out"
fi

# What the Mini recipe is, stated tensor group by tensor group (so a failure names the group).
resolve_one() { # <config> <tensor> <base>
    python3 - "$QINV" "$1" "$2" "$3" <<'PY'
import json, re, sys
inv = json.load(open(sys.argv[1]))["tensors"]; name = sys.argv[3]
assert name in inv, name
for line in open(sys.argv[2]):
    pat, t = line.strip().rsplit("=", 1)
    if re.search(pat, name): print(t); break
else: print(sys.argv[4])
PY
}
expect() { # <label> <config> <tensor> <want> <base>
    local got; got=$(resolve_one "$2" "$3" "$5")
    [ "$got" = "$4" ] && ok "$1: $3 = $4" || bad "$1: $3" "got $got, want $4"
}
for cfg in mini compact; do
    f="$TMP/q_$cfg.txt"
    base=Q3_K; [ "$cfg" = compact ] && base=Q4_K
    expect "$cfg non-expert upgrades" "$f" blk.3.attn_q.weight Q8_0 $base
    expect "$cfg non-expert upgrades" "$f" blk.3.attn_output.weight Q8_0 $base
    expect "$cfg non-expert upgrades" "$f" blk.5.ssm_out.weight Q8_0 $base
    expect "$cfg non-expert upgrades" "$f" blk.5.attn_qkv_gate.weight Q6_K $base
    expect "$cfg MTP block experts (Q4_K)" "$f" blk.40.ffn_gate_exps.weight Q4_K $base
    expect "$cfg MTP block experts (Q4_K)" "$f" blk.40.ffn_down_exps.weight Q4_K $base
    expect "$cfg MTP block projection" "$f" blk.40.nextn.eh_proj.weight Q8_0 $base
    expect "$cfg n-gram table" "$f" per_layer_token_embd.weight IQ4_NL $base
done
expect "mini bands" "$TMP/q_mini.txt" blk.7.ffn_up_exps.weight IQ2_S Q3_K
expect "mini bands" "$TMP/q_mini.txt" blk.8.ffn_gate_exps.weight IQ3_XXS Q3_K
expect "mini bands" "$TMP/q_mini.txt" blk.0.ffn_down_exps.weight IQ3_XXS Q3_K
expect "mini bands" "$TMP/q_mini.txt" blk.20.ffn_down_exps.weight IQ3_S Q3_K
expect "mini bands" "$TMP/q_mini.txt" blk.39.ffn_down_exps.weight IQ3_XXS Q3_K
expect "compact bands" "$TMP/q_compact.txt" blk.31.ffn_gate_exps.weight IQ3_S Q4_K
expect "compact bands" "$TMP/q_compact.txt" blk.32.ffn_up_exps.weight IQ4_XS Q4_K
expect "compact bands" "$TMP/q_compact.txt" blk.7.ffn_down_exps.weight Q4_K Q4_K
expect "compact bands" "$TMP/q_compact.txt" blk.20.ffn_down_exps.weight IQ3_S Q4_K
expect "compact bands" "$TMP/q_compact.txt" blk.36.ffn_down_exps.weight Q4_K Q4_K

# The other tiers of this architecture keep their published configs.
q compact-v1 > "$TMP/q_compact_v1.txt"
q compact > "$TMP/q_compact.txt"
cmp -s "$TMP/q_compact_v1.txt" "$FIX/qwen4_moe_compact_v1.txt" && ok "qwen4_moe compact-v1 reproduces the previous I-Compact config byte-for-byte" || bad "qwen4_moe compact-v1 reproduces the previous I-Compact config"
cmp -s "$TMP/q_compact.txt" "$FIX/qwen4_moe_compact.txt" && ok "qwen4_moe compact equals the Compact recipe fixture byte-for-byte" || bad "qwen4_moe compact equals the Compact recipe fixture"
q i-compact | cmp -s - "$TMP/q_compact.txt" && ok "i-compact is accepted (same as compact)" || bad "i-compact is accepted"
cmp -s "$TMP/q_compact.txt" "$TMP/q_compact_v1.txt" && bad "qwen4_moe compact differs from compact-v1" || ok "qwen4_moe compact differs from compact-v1"
for t in quality balanced nano; do
    q $t > "$TMP/q_$t.txt"
    [ -s "$TMP/q_$t.txt" ] && ok "qwen4_moe $t is still emitted" || bad "qwen4_moe $t is still emitted"
done
grep -q '^\^blk\\.40\\.nextn\\.eh_proj' "$TMP/q_nano.txt" && ! grep -q 'blk\\.40\\.attn_q' "$TMP/q_nano.txt" \
    && ok "qwen4_moe nano pins only the MTP projections" || bad "qwen4_moe nano pins only the MTP projections"

# Sizes from the tensor table (the estimator is exact to 1 MB on the published I-Mini / I-Compact tables).
size_of() { python3 "$EST" --inventory "$QINV" --config "$1" --base "$2" --quiet 2>/dev/null; }
within() { python3 -c "import sys; sys.exit(0 if abs(float('$1')/float('$2')-1) <= float('$3') else 1)"; }
s_v1=$(size_of "$TMP/q_mini_v1.txt" Q3_K); s_mini=$(size_of "$TMP/q_mini.txt" Q3_K)
s_cv1=$(size_of "$TMP/q_compact_v1.txt" Q4_K); s_cmp=$(size_of "$TMP/q_compact.txt" Q4_K)
within "$s_v1" 26.208 0.001 && ok "mini-v1 sizes to the published I-Mini ($s_v1 GB)" || bad "mini-v1 size" "$s_v1 GB, published 26.208"
within "$s_mini" 26.834 0.001 && ok "mini sizes to ~26.8 GB ($s_mini GB)" || bad "mini size" "$s_mini GB, want 26.834"
within "$s_cv1" 29.266 0.001 && ok "compact-v1 sizes to the published I-Compact ($s_cv1 GB)" || bad "compact-v1 size" "$s_cv1 GB, published 29.266"
within "$s_cmp" 29.221 0.001 && ok "compact sizes to ~29.2 GB ($s_cmp GB)" || bad "compact size" "$s_cmp GB, want 29.221"
echo
echo "─────────────────────────────────────────"
printf 'passed: %d   failed: %d\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
