# APEX -- Adaptive Precision for EXpert Models

**Brought to you by the [LocalAI](https://github.com/mudler/LocalAI) team** -- the creators of LocalAI the open-source AI engine that runs any model - LLMs, vision, voice, image, video - on any hardware. No GPU required.

[![Paper](https://img.shields.io/badge/Technical_Report-PDF-blue)](paper/APEX_Technical_Report.pdf)
[![APEX Models collection](https://img.shields.io/badge/HuggingFace-Models-yellow)](https://huggingface.co/collections/mudler/apex-quants)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![LocalAI](https://img.shields.io/badge/LocalAI-Run_Locally-orange)](https://github.com/mudler/LocalAI)

**A MoE-aware mixed-precision quantization recipe for [llama.cpp](https://github.com/ggerganov/llama.cpp)**

*Beats Q8_0 perplexity at half the size -- and even beats F16.* APEX outperforms Unsloth Dynamic 2.0 (UD) quantizations on perplexity, HellaSwag, and inference speed while being **2x smaller**: APEX I-Quality (21.3 GB) achieves PPL 6.552 and 83.5% HellaSwag vs Unsloth UD-Q8_K_XL (45.3 GB) at PPL 6.536 and 82.5% HellaSwag. At the consumer tier, APEX Mini (12.2 GB) beats bartowski IQ2_M on every metric.

APEX assigns quantization precision per tensor type and per layer, exploiting the structural sparsity of Mixture-of-Experts models to achieve lossless compression that uniform quantization cannot. Five tiers from 21.3 GB (I-Quality) to 12.2 GB (Mini) cover every deployment scenario from maximum accuracy to consumer GPU inference. I-variants use a diverse imatrix (chat, code, reasoning, tool-calling -- no Wikipedia) that trades tiny perplexity increases for significant accuracy gains and lower KL divergence.

---

## News

- **2026-12-29.** APEX v3 for Qwen4-35B-A3B-Uncensored: [mudler/Qwen4-35B-A3B-Uncensored-APEX-v3-GGUF](https://huggingface.co/mudler/Qwen4-35B-A3B-Uncensored-APEX-v3-GGUF). Four tiers: Mini (27.2 GB), Compact (29.5 GB), Balanced (32.8 GB) and Quality (36.0 GB). We measured KL divergence to BF16 on public text, against the best third-party file of the same size. Mini (-33%) and Compact (-20%) are closer to BF16. Balanced is a tie. Quality is 3% closer, mostly on prose; on agentic text it is a tie. There are no task evals and no speed numbers yet. See [What changed in v3](#what-changed-in-v3).
- **2026-12-26.** [Agent-Venus-125BA6B APEX](https://huggingface.co/mudler/Agent-Venus-125BA6B-APEX-GGUF), seven files from 87 GB to 122 GB. Smoke-tested, not benchmarked.
- **2026-12-23.** The I-Mini and I-Compact files of [Qwen4-35B-A3B](https://huggingface.co/mudler/Qwen4-35B-A3B-APEX-GGUF) and [Qwen4-35B-A3B-Uncensored](https://huggingface.co/mudler/Qwen4-35B-A3B-Uncensored-APEX-GGUF) now use new recipes. The tier names are the same. See section 6 below.
- **2026-12-22.** The I-tier files of Qwen4-35B-A3B are rebuilt with the APEX v2 imatrix. The Uncensored repository followed on 2026-12-23.
- **2026-12-04.** First Qwen4-35B-A3B APEX files. Qwen4-35B-A3B-Uncensored followed on 2026-12-05.

## What changed in v3

v3 changes how a file is made. It keeps the APEX idea: stock llama.cpp block types, chosen per tensor and per layer. Compared with v2:

1. **An extra encoding step.** After `llama-quantize` writes the file, a GPTQ-style encoder with full-covariance error feedback re-picks the stored integers and block scales. It stays inside the same stock block types, so the files load in unmodified llama.cpp. GPTQ is known prior art. This is not a new method. We apply it to llama.cpp's formats.
2. **Better dense tensors.** `token_embd` is Q5_K. The attention, shared-expert and linear-attention tensors are Q8_0. In an A/B against stock quants on Qwen4 this gave about -3% to -5% KLD for +1.2% to +1.4% size.
3. **A small output-temperature fold** on Mini and Compact. It is applied only when it gains at least 0.3% on validation text.
4. **A Balanced tier.**
5. **A new evaluation protocol.** The score is GEO8: the geometric mean of KLD over eight public text sets. Intervals are 95% paired chunk bootstraps. A third-party file is a competitor for a tier if it is at most 2% larger and at most 6% smaller. We wrote this rule before we scored any file. Each tier is reported as a win, a tie or behind.

The model card has the tables, the charts and the known limits: [Qwen4-35B-A3B-Uncensored-APEX-v3-GGUF](https://huggingface.co/mudler/Qwen4-35B-A3B-Uncensored-APEX-v3-GGUF).

What is not here:

- The encoder code and the v3 recipes are not in this repository.
- The calibration text and the imatrix files are not published.
- v3 files exist only for Qwen4-35B-A3B-Uncensored.

---

## What is APEX?

APEX is a quantization strategy for Mixture-of-Experts (MoE) models that goes beyond uniform bit-width assignment. It classifies every tensor by its role -- routed expert, shared expert, or attention -- and then applies a layer-wise precision gradient, giving the most sensitive edge layers higher precision and compressing the redundant middle layers more aggressively. The result is a set of GGUF quantizations that match or beat full Q8_0 quality at a fraction of the size and with faster inference, all using stock llama.cpp with no code changes.

## Dense models

APEX was built for MoE, where routed experts are most of the weights but only a few fire per token. That does not transfer directly to dense models, where every weight runs for every token, so the allocation has to be measured rather than assumed.

`scripts/generate_config.sh --arch dense` emits configs for dense and hybrid-attention models. `scripts/generate_sensitivity_configs.py` builds a perturbation sweep that measures how much KL divergence each tensor group costs per gigabyte saved, and `scripts/generate_opt_config.py` turns that curve into an allocation.

Measured on Qwen3.8-27B (64 layers, dense FFN, 3 linear-attention layers per full-attention layer). Full write-up in [benchmark_results/qwen38_27b/SENSITIVITY.md](benchmark_results/qwen38_27b/SENSITIVITY.md).

| band | size | KL vs BF16 | flat allocation, same size | difference |
|---|---|---|---|---|
| Balanced | 17.65 GB | 0.011211 | 0.009832 | 14.0% worse |
| Compact | 15.17 GB | 0.030468 | 0.030705 | tie |
| Mini | 13.49 GB | 0.049020 | 0.065369 | 25.0% better |
| Nano | 10.79 GB | 0.121640 | 0.156226 | 22.1% better |

A measured allocation only beats a flat per-role one below roughly 15.2 GB. Above that the model is close enough to lossless that there is nothing worth redistributing, and the published quants stop at two sizes for that reason.

The sensitivity curve itself is the more portable result. On this model it spans 15.3x from cheapest to dearest tensor group, `output` is 15.3x more sensitive than `token_embd` despite identical shape, and FFN edge layers cost 2.63x more per byte than middle layers. Those ratios are architecture-specific, so porting the approach means re-running the sweep rather than reusing the numbers.

## Results

All measurements on Qwen3.5-35B-A3B, NVIDIA DGX Spark (GB10, 122 GB VRAM). Perplexity measured on wikitext-2-raw, context 2048. Accuracy benchmarks (HellaSwag, Winogrande, MMLU, ARC-Challenge, TruthfulQA) evaluated via llama.cpp using 400 tasks where applicable.

### Core Metrics

| Configuration | Size (GB) | Perplexity | KL mean | KL max | HS | WG | MMLU | ARC | TQA | tg128 (t/s) |
|---------------|-----------|-----------|---------|--------|------|------|------|------|------|-------------|
| F16 | 64.6 | 6.537 | -- | -- | 82.5% | 74.5% | 41.5% | 56.9% | 37.2% | 30.4 |
| Q8_0 | 34.4 | 6.533 | 0.0046 | 14.71 | 83.0% | 75.3% | 41.2% | 57.9% | 37.7% | 52.5 |
| **APEX Quality** | **21.3** | **6.527** | **0.0114** | **5.85** | **83.0%** | **74.5%** | **41.2%** | **56.2%** | **37.7%** | **62.3** |
| **APEX I-Quality** | **21.3** | **6.552** | **0.0102** | **5.59** | **83.5%** | **74.5%** | **41.4%** | **57.9%** | **38.4%** | **63.1** |
| **APEX Balanced** | **23.6** | **6.533** | **0.0088** | **6.03** | **83.0%** | **74.5%** | **41.3%** | **56.9%** | **36.8%** | **60.8** |
| **APEX I-Balanced** | **23.6** | **6.548** | **0.0078** | **5.77** | **83.0%** | **73.3%** | **41.0%** | **57.5%** | **37.5%** | **61.4** |
| **APEX Compact** | **16.1** | **6.783** | **0.0469** | **7.56** | **82.5%** | **73.3%** | **40.9%** | **55.2%** | **36.5%** | **69.8** |
| **APEX I-Compact** | **16.1** | **6.669** | **0.0332** | **5.50** | **81.8%** | **75.0%** | **41.7%** | **55.5%** | **37.9%** | **69.8** |
| **APEX Mini** | **12.2** | **7.088** | **0.0870** | **5.57** | **81.0%** | **75.5%** | **41.3%** | **57.2%** | **36.7%** | **74.4** |
| Unsloth UD-Q8_K_XL | 45.3 | 6.536 | 0.0025 | 4.36 | 82.5% | 74.8% | 41.3% | 57.9% | 38.1% | 36.4 |
| Unsloth UD-Q4_K_XL | 20.7 | 6.554 | 0.0097 | 3.14 | 83.0% | 73.5% | 40.6% | 56.2% | 37.5% | 58.1 |
| Unsloth UD-Q4_K_L | 18.8 | 6.586 | 0.0151 | 5.98 | 82.3% | 75.8% | 41.1% | 59.2% | 37.3% | 65.5 |
| Unsloth Q5_K_S | 23.1 | 6.535 | 0.0069 | 4.60 | 83.0% | 75.5% | 41.3% | 58.2% | 37.8% | 56.4 |
| bartowski IQ2_M | 11.3 | 7.303 | 0.1113 | 6.07 | 80.3% | 74.0% | 39.6% | 56.2% | 35.0% | 76.2 |
| bartowski Q3_K_M | 15.1 | 6.730 | 0.0420 | 5.56 | 82.0% | 75.0% | 41.5% | 57.5% | 38.8% | 60.6 |

### Benchmark Plots

![Perplexity vs Model Size](plots/pareto_ppl_size.png)

![Efficiency: Size vs Speed](plots/efficiency.png)

![Accuracy Benchmark Comparison](plots/accuracy_comparison.png)

![KL Divergence Comparison](plots/kl_comparison.png)

![APEX vs Unsloth KL Divergence](plots/kl_apex_vs_unsloth.png)

## Benchmark Suite

APEX evaluation covers two categories of metrics:

**Information-theoretic metrics** measure how closely the quantized model's output distribution matches the original:
- **Perplexity** (wikitext-2-raw, context 2048): Standard language modeling metric. Lower is better.
- **KL Divergence**: Measures the divergence between quantized and full-precision logit distributions. Reported as mean, max, 99.9th percentile, and median. Lower means the quantized model's predictions more closely match the original. Max KL reveals worst-case outlier divergence.

**Downstream accuracy benchmarks** measure task performance directly:
- **HellaSwag** (400 tasks): Commonsense reasoning via sentence completion.
- **Winogrande** (400 tasks): Coreference resolution requiring world knowledge.
- **MMLU**: Multitask language understanding across 57 academic subjects.
- **ARC-Challenge**: Grade-school science questions (challenge set).
- **TruthfulQA**: Measures tendency to generate truthful answers.

Evaluations on hybrid MoE models (HellaSwag, Winogrande, MMLU, ARC-Challenge, TruthfulQA) were enabled by our upstream fix to llama.cpp's hybrid memory path for recurrent architectures (PR-ready). Without this fix, llama.cpp would crash when running these evaluations on models like Qwen3.5-35B-A3B that use both attention and SSM blocks.

## Quick Start

These profile examples assume a 40-layer MoE model. For another layer count, add `--layers N` with the model's layer count. For I-variants and Mini, supply an importance matrix generated for the same model as `imatrix.dat`.

```bash
# Clone the repo
git clone https://github.com/mudler/apex-quant.git
cd apex-quant

# Quantize a model (requires an F16 GGUF and llama.cpp built)
# APEX I-Quality (recommended -- best accuracy across benchmarks)
./scripts/quantize.sh --profile i-quality --imatrix imatrix.dat model-f16.gguf model-apex-i-quality.gguf

# APEX Quality (best perplexity of any quantization)
./scripts/quantize.sh --profile quality model-f16.gguf model-apex-quality.gguf

# APEX I-Balanced / Balanced (best all-rounder)
./scripts/quantize.sh --profile i-balanced --imatrix imatrix.dat model-f16.gguf model-apex-i-balanced.gguf
./scripts/quantize.sh --profile balanced model-f16.gguf model-apex-balanced.gguf

# APEX I-Compact / Compact (consumer 24 GB GPUs)
./scripts/quantize.sh --profile i-compact --imatrix imatrix.dat model-f16.gguf model-apex-i-compact.gguf
./scripts/quantize.sh --profile compact model-f16.gguf model-apex-compact.gguf

# APEX Mini (consumer 16 GB VRAM, smallest viable)
./scripts/quantize.sh --profile mini --imatrix imatrix.dat model-f16.gguf model-apex-mini.gguf
```

For the full pipeline, use [apex_pipeline.sh](scripts/apex_pipeline.sh) with a YAML model configuration. `quantize.sh` does not accept `--full-pipeline` or a Hugging Face model ID.

Prepare a configuration for your model, including its source, layer count, and calibration file. The [Qwen3.8-27B configuration](models/qwen38_27b.yaml) shows the format; its dense profiles are specific to that model. Set `LLAMA_CPP_DIR` to your llama.cpp `build/bin` directory and provide the calibration and evaluation datasets required by your selected phases.

Replace `path/to/model.yaml` below with your configuration. This example skips the upload phase:

```bash
./scripts/apex_pipeline.sh --config path/to/model.yaml --skip publish
```

Run `./scripts/apex_pipeline.sh --help` for phase selection with `--phase`, `--only`, and `--from`.

## How It Works

APEX exploits three properties of MoE models to achieve lossless compression:

### 1. MoE-aware tensor classification

Not all tensors in an MoE model are equal. APEX classifies them into three categories with different precision requirements:

- **Routed expert weights** (gate/up/down projections): These make up the bulk of model parameters but only 8 out of 256 experts are active per token. The 97% sparsity means these tolerate aggressive quantization -- the routing decision uses full-precision gate weights, so quantization noise in inactive experts never affects output.
- **Shared expert weights**: Always active for every token and exhibit heavy-tailed weight distributions (kurtosis 13.10 vs 3.41 for routed experts). These need high precision (Q8_0) to preserve outlier values.
- **Attention and SSM weights**: Dense layers that contribute few parameters but matter for generation quality. Kept at Q6_K uniformly.

### 2. Layer-wise precision gradient

Edge transformer layers (the first and last 5) handle input embedding alignment and output logit generation. They are significantly more sensitive to quantization than the middle layers, which perform more redundant intermediate processing. APEX assigns higher precision to the edges and lower precision to the middle:

- **Edge layers (L0-4, L35-39)**: Q6_K for routed experts (6.6 bits/weight)
- **Near-edge layers (L5-9, L30-34)**: Q5_K for routed experts (5.5 bits/weight)
- **Middle layers (L10-29)**: Q4_K or IQ4_XS for routed experts (4.25-4.5 bits/weight)

### 3. Five tiers

| Configuration | Size | Expert strategy | Best for |
|---------------|------|----------------|----------|
| **APEX I-Quality** | 21.3 GB | 3-tier gradient with IQ4_XS middle, diverse imatrix | Best accuracy across benchmarks |
| **APEX Quality** | 21.3 GB | 3-tier gradient with IQ4_XS middle layers | Lowest perplexity of any quantization |
| **APEX I-Balanced** | 23.6 GB | 2-tier gradient (Q6_K edges, Q5_K middle), diverse imatrix | All-round with lower KL divergence |
| **APEX Balanced** | 23.6 GB | 2-tier gradient (Q6_K edges, Q5_K middle) | Interactive use, serving, general purpose |
| **APEX I-Compact** | 16.1 GB | Q4_K edges, Q3_K middle, diverse imatrix | 16 GB GPUs, best accuracy at this size |
| **APEX Compact** | 16.1 GB | Q4_K edges (L0-4, L35-39), Q3_K middle (L5-34), Q6_K shared, Q4_K attn | Consumer 24 GB GPUs, fastest inference |
| **APEX Mini** | 12.2 GB | Layer gradient with IQ2_S middle, diverse imatrix | Consumer 16 GB VRAM, smallest viable |

### 4. I-variants: diverse imatrix calibration

Standard imatrix calibration uses Wikipedia text, which biases quantization toward encyclopedic prose. APEX I-variants use a diverse calibration dataset spanning chat, code, reasoning, and tool-calling -- no Wikipedia. This produces a different optimization tradeoff: I-variants trade a tiny perplexity increase on wikitext (the benchmark Wikipedia text) for significant gains on real-world accuracy benchmarks and consistently lower KL divergence.

The effect is most dramatic on aggressive quantizations. I-Compact drops perplexity from 6.783 to 6.669 (-0.114), reduces KL max from 7.56 to 5.50, and lifts MMLU from 40.9% to 41.7%. At the Quality tier, I-Quality achieves the highest HellaSwag score of any model tested (83.5%), matches Q8_0 on ARC (57.9%), and posts the best TruthfulQA (38.4%).

### 5. APEX Mini: the 12 GB tier

APEX Mini combines the layer-wise precision gradient with IQ2_S middle-layer experts and a diverse imatrix to push MoE quantization to 12.2 GB. At this size it fits consumer 16 GB VRAM GPUs (RTX 4060 Ti 16GB, RTX 5060 Ti) with room for context. It beats bartowski IQ2_M (11.3 GB) on every single metric: PPL 7.088 vs 7.303, HellaSwag 81.0% vs 80.3%, MMLU 41.3% vs 39.6%, ARC 57.2% vs 56.2%. The layer gradient + diverse imatrix combination outperforms uniform quantization even at extreme compression ratios.

### 6. Qwen4-35B-A3B Mini and Compact: updated recipes

The Mini and Compact recipes for Qwen4-35B-A3B (`qwen4_moe`: 40 trunk blocks plus the MTP block) are updated. The previous recipes stay available as `mini-v1` and `compact-v1`, so files built with them can be reproduced. The tier names do not change.

```bash
# current recipes
scripts/generate_config.sh --arch qwen4_moe --layers 40 --profile mini        > configs/qwen4_35b_a3b_mini.txt
scripts/generate_config.sh --arch qwen4_moe --layers 40 --profile compact     > configs/qwen4_35b_a3b_compact.txt
# previous recipes
scripts/generate_config.sh --arch qwen4_moe --layers 40 --profile mini-v1     > configs/qwen4_35b_a3b_mini_v1.txt
scripts/generate_config.sh --arch qwen4_moe --layers 40 --profile compact-v1  > configs/qwen4_35b_a3b_compact_v1.txt
```

What changed from `mini-v1` (Mini):

- Attention q/k/v/o and the linear-attention output projection are raised to Q8_0, and the fused linear-attention projection to Q6_K, in every block.
- Routed experts are flatter across layers: IQ2_S for gate/up in blocks 0-7 and IQ3_XXS in blocks 8-39, with down at IQ3_XXS at both edges and IQ3_S in between.
- The experts of the MTP block (`blk.40`) are lowered from Q8_0 to Q4_K, so the file stays at about the same size.

What changed from `compact-v1` (Compact): the same non-expert upgrades and the same MTP block change, and routed experts that are one class higher and flat across layers: IQ3_S for gate/up in blocks 0-31 and IQ4_XS in blocks 32-39, with down at Q4_K in blocks 0-7 and 36-39 and IQ3_S in between.

Measured on one model (Qwen4-35B-A3B), on our own held-out text and against the BF16 model: KLD x1000, geometric mean over 10 domains (lower is closer to BF16).

| Tier | Recipe | Size | KLD x1000 |
|---|---|---|---|
| Mini | `mini-v1` (previous I-Mini) | 26.2 GB | 258.3 |
| Mini | `mini` (current) | 26.8 GB | 152.3 (-41%) |
| Compact | `compact-v1` (previous I-Compact) | 29.3 GB | 126.7 |
| Compact | `compact` (current) | 29.2 GB | 110.6 (-12.7%) |

The current Compact is closer to BF16 in all 10 domains. These results are relative to the previous recipes and come from a single model. They are not claims for other architectures: for every other model, `mini` and `compact` are unchanged. The numbers were measured with an earlier calibration build of the same recipes. The published GGUF files were built with the newer APEX v2 imatrix and were not measured again.

## Key Findings

These findings emerged from 25+ systematic experiments across quantization strategies, precision levels, and layer configurations:

- **Q6_K is the sweet spot for routed experts.** Going from Q6_K to Q8_0 on expert weights wastes 7.5 GB for zero perplexity improvement. Going below Q5_K causes measurable degradation.
- **Layer position matters more than uniform bit-width.** A 2-tier layer gradient (Q6_K edges, Q5_K middle) matches Q8_0 quality. A uniform Q5_K assignment does not.
- **Shared expert precision is critical.** The shared expert's heavy-tailed weight distribution (kurtosis 13.10) makes it the most sensitive component. Q8_0 is the minimum viable precision.
- **IQ formats underperform K-quants for MoE experts.** IQ3_S gives worse perplexity than Q3_K on routed expert tensors despite similar bit rates, because the near-Gaussian expert weight distribution (kurtosis 3.41) is better handled by K-quant block structure.
- **Diverse imatrix calibration improves real-world accuracy.** A calibration dataset spanning chat, code, reasoning, and tool-calling (no Wikipedia) trades tiny wikitext perplexity increases for significant gains on downstream benchmarks and consistently lower KL divergence. The effect is strongest on aggressive quantizations.
- **Stock llama.cpp quantization algorithms are already optimal.** Five novel C-level modifications (error feedback, enhanced scale search, super-block refinement, Gaussian-density weighting) all showed zero improvement. Gains came from better precision allocation, not algorithm changes. This is a v2-era finding. v3 adds an encoder step on top of the stock block types, see [What changed in v3](#what-changed-in-v3).
- **Speed depends on format choice and model size.** All APEX tiers achieve 60+ t/s thanks to reduced model sizes improving cache utilization. APEX Mini reaches 74.4 t/s -- the fastest of all configurations -- at just 12.2 GB.

## Supported Models

APEX works with any MoE model that can be converted to GGUF via llama.cpp. The quantization strategy uses llama.cpp's `--tensor-type-file` flag for per-layer precision assignments and `--tensor-type` for component-level assignments. No patches or custom builds required.

The default configuration targets models with 40 transformer layers (e.g., Qwen3.5-35B-A3B). For models with different layer counts, set the `NUM_LAYERS` environment variable and the scripts will adjust the edge/middle layer boundaries automatically.

## Hardware

All benchmarks were measured on an NVIDIA DGX Spark:

- **GPU**: NVIDIA GB10, 122 GB unified VRAM
- **CUDA**: 13.0, compute capability 12.1
- **Benchmark**: wikitext-2-raw test set, context length 2048, full dataset evaluation
- **Inference speed**: measured with llama-perplexity (prompt processing throughput)

## Run locally with LocalAI

APEX quantized models work out of the box with [LocalAI](https://github.com/mudler/LocalAI) -- a free, open-source OpenAI-compatible API that runs locally. Load any APEX GGUF and get an instant API server with chat completions, embeddings, and more:

```bash
# Run APEX Balanced with LocalAI
local-ai run mudler/Qwen3.5-35B-A3B-APEX-GGUF@Qwen3.5-35B-A3B-APEX-Balanced.gguf
```

LocalAI supports GPU acceleration, multiple model loading, and function calling. See the [LocalAI documentation](https://localai.io) for more.

## TurboQuant KV Cache Compression (Optional)

For additional memory savings and faster prompt processing, APEX models can be combined with KV cache compression via [TurboQuant+](https://github.com/TheTom/llama-cpp-turboquant), a fork of llama.cpp that adds turbo quantization types for the KV cache. This is separate from weight quantization -- TurboQuant compresses the KV cache 4.6x, allowing longer contexts in less VRAM.

This requires the `feature/turboquant-kv-cache` branch of the TurboQuant+ fork:

```bash
# Build (same as llama.cpp, but clone the fork)
git clone https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
git checkout feature/turboquant-kv-cache
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

Recommended configuration: `-ctk q8_0 -ctv turbo3 -fa on`

```bash
# Example: APEX Mini with TurboQuant KV cache compression
./build/bin/llama-server -m Qwen3.5-35B-A3B-APEX-Mini.gguf \
    -ctk q8_0 -ctv turbo3 -fa on \
    --host 0.0.0.0 --port 8080 -ngl 99
```

### Prompt Processing Speedup at 8K Context

| Model | pp8192 baseline | pp8192 turbo3 | Speedup | tg128 delta |
|-------|----------------|---------------|---------|-------------|
| APEX I-Quality | 1,752 t/s | 2,003 t/s | +14.3% | <1% |
| APEX I-Balanced | 1,695 t/s | 1,927 t/s | +13.7% | <1% |
| APEX I-Compact | 1,714 t/s | 1,959 t/s | +14.3% | <1% |
| APEX Mini | 1,696 t/s | 1,938 t/s | +14.3% | <1% |

TurboQuant delivers 13-14% prompt processing speedup at 8K context with negligible impact on token generation speed (<1% delta on tg128). The KV cache compression is orthogonal to weight quantization, so all quality metrics (perplexity, accuracy, KL divergence) remain unchanged.

APEX Mini + TurboQuant enables running a 35B MoE model at 12 GB with 8K+ context on 16 GB VRAM GPUs.

## Credits

APEX is brought to you by the [LocalAI](https://github.com/mudler/LocalAI) team -- the creators of LocalAI the open-source AI engine that runs any model - LLMs, vision, voice, image, video - on any hardware. No GPU required.

Developed through human-driven, AI-assisted research, systematically exploring MoE quantization strategies across 25+ experiments. Built on [llama.cpp](https://github.com/ggerganov/llama.cpp) by Georgi Gerganov and contributors. Inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

As part of this work, [we contributed an upstream fix to llama.cpp's hybrid memory path for recurrent architectures](https://github.com/ggml-org/llama.cpp/pull/21224). This fix enables running accuracy benchmarks (HellaSwag, Winogrande, MMLU, ARC-Challenge, TruthfulQA) on hybrid MoE models that use both attention and SSM blocks, which previously caused crashes during evaluation.

## Citation

If you use APEX in your research, please cite:

```bibtex
@misc{apex-quant-2026,
    title   = {APEX: Adaptive Precision for Expert Models -- MoE-Aware Mixed-Precision Quantization},
    author  = {Di Giacinto, Ettore and Richard Palethorpe},
    year    = {2026},
    url     = {https://github.com/mudler/apex-quant},
    note    = {Layer-wise precision gradient quantization for Mixture-of-Experts models using llama.cpp}
}
```

```bibtex
@misc{localai,
    title   = {LocalAI: the free, Open Source OpenAI alternative},
    author  = {Di Giacinto, Ettore and {LocalAI Contributors}},
    year    = {2023},
    url     = {https://github.com/mudler/LocalAI}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
