# Benchmarks and method

Hardware: one NVIDIA A40 (48 GB, sm_86), one RTX 4090 (24 GB, sm_89) and one H100 SXM (80 GB, sm_90), each measured on its own.
Software: PyTorch 2.14 (CUDA 13), Triton 3.8, vLLM 0.34, transformers 5.22.
Odyssey checkpoint: the 28.5k-step recency-weighted average (119B training tokens).

## 1. Measurement

- **Decode.** Prompts have a fixed length (512 or 4096 tokens); decoding is greedy.
  - Time per step = (t(generate 129 new tokens) − t(generate 1 new token)) / 128, best of two runs.
  - The subtraction removes prefill and setup from the decode number.
  - Odyssey prompts are real held-out text. vLLM prompts are random in-vocabulary ids with `ignore_eos`; decode speed does not depend
    on content.
- **vLLM settings.**
  - Prefix caching is off. With it on, repeated prompts were served from cache and prefill looked 10–30× faster than it is.
  - `max_num_seqs` is 256, and `gpu_memory_utilization` 0.9.
  - For the FP8 KV cache, vLLM needs `ninja` and `nvcc` to build its kernels.
- **Same GPU.** The headline table was measured on one GPU, back to back, in the order Odyssey → vLLM → Odyssey. Across cards and
  times of day the same configuration varied by about ±5–8 %.

## 2. Decode, ms per step (same GPU, back to back)

| Batch | Odyssey run a | Odyssey run b | Qwen2.5-7B vLLM FP8 + FP8 KV | Speedup |
|--:|--:|--:|--:|--:|
| 1 | 4.79 | 4.76 | 14.63 | 3.06× |
| 8 | 7.63 | 7.32 | 14.98 | 2.00× |
| 32 | 11.23 | 11.33 | 16.37 | 1.45× |
| 64 | 16.06 | 15.85 | 19.62 | 1.23× |
| 128 | 23.03 | 23.04 | 34.14 | 1.48× |
| 256 | 35.49 | 35.57 | 65.05 | 1.83× |

4096-token prompts:

| Batch | Odyssey a / b | Qwen2.5-7B vLLM FP8 + FP8 KV | Speedup |
|--:|--:|--:|--:|
| 8 | 9.25 / 8.89 | 16.63 | 1.83× |
| 32 | 14.36 / 14.65 | 23.06 | 1.59× |
| 64 | 22.04 / 21.47 | 32.67 | 1.50× |

## 3. Other configurations (different GPUs or times, ±5–8 %)

| Model, engine | Weights | bs1 | bs8 | bs32 | bs64 | bs128 | bs256 |
|---|--:|--:|--:|--:|--:|--:|--:|
| Odyssey, stock transformers (eager, BF16) | 28.2 GiB | 63.37 | 66.66 | 75.24 | — | — | — |
| Odyssey, this engine, BF16 weights | 28.4 GiB | 7.84 | 15.81 | 30.17 | 42.39 | 55.66 | — |
| Odyssey, this engine, INT8 everywhere | 14.6 GiB | 4.43 | 8.94 | 16.29 | 23.03 | 35.01 | — |
| Qwen2.5-7B, vLLM BF16 | 14.3 GiB | 28.98 | 31.38 | — | 34.64 | — | — |
| Qwen2.5-7B, vLLM FP8, BF16 KV | 8.2 GiB | 14.68 | 15.46 | 17.72 | 21.74 | 39.24 | 77.80 |
| Qwen3-8B-Base, vLLM FP8, BF16 KV | 8.8 GiB | 17.39 | 18.90 | 20.83 | 29.88 | 55.40 | 112.57 |
| Qwen3-8B-Base, vLLM FP8 + FP8 KV | 8.8 GiB | 17.73 | 19.01 | 20.30 | 25.62 | 45.22 | 81.06 |

Prefill (tokens / s, 8 × 1024):
- Odyssey: 20,476 with the deployment configuration (32 × 1024: 21,697; 4 × 4096: 20,337); 20,700 in BF16.
- Qwen2.5-7B vLLM FP8: 5,611.
- Qwen3-8B vLLM FP8: 5,062.

## 4. Where the time goes (Nsight Systems, decode only)

| | Batch 1, 512-token prompt | Batch 32, 4096-token prompt |
|---|--:|--:|
| INT8 linears (attention, shared expert, dense FFN, head) | 3.44 ms (61 %) | 5.48 ms (35 %) |
| Routed experts (Marlin) | 0.76 ms (14 %) | 5.47 ms (35 %) |
| Attention | 0.20 ms (4 %) | 3.09 ms (19 %) |

At batch 1 the INT8 non-expert weights (about 1.5 GB per token) dominate.

## 5. Quality

### 5.1 Each scheme in isolation

These numbers were measured by quantizing the weights and then dequantizing them at load time. Real-kernel results matched this
simulation to four decimals of held-out bits per byte (0.7213 in both).

| Experts | Rest | avg8 | MMLU | GSM8K (384) | Held-out BPB |
|---|---|--:|--:|--:|--:|
| BF16 | BF16 | 68.45 | 48.80 | 48.7 | 0.7204 |
| INT8 per row | INT8 per row | 68.46 | 48.73 | 49.5 | 0.7205 |
| FP8 per row | FP8 per row | 68.28 | 48.69 | 48.4 | 0.7206 |
| **4-bit asym. g128 (deployed)** | INT8 | 68.36 | 48.37 | 49.7 | 0.7213 |
| 4-bit asym. g64 / g32 | INT8 | — | — | — | 0.7213 / 0.7211 |
| 4-bit GPTQ g128 (English / mixed calibration) | INT8 | 68.11 | 48.62 | 48.7 | 0.7217 / 0.7216 |
| 4-bit asym. g128, shared expert 4-bit too | INT8 | 67.99 | 48.27 | 49.2 | 0.7219 |
| 4-bit asym. g128, attention 4-bit too | INT8 | 68.01 | 48.01 | 46.4 | 0.7242 |
| 3-bit asym. g64 | INT8 | 68.21 | 48.19 | 48.7 | 0.7241 |
| 4-bit sym. g128 everywhere | — | 67.68 | 46.69 | 43.0 | 0.7271 |

### 5.2 Deployment configuration, real kernels, full test sets

See [README](README.md#quality-of-the-deployment-configuration). The INT8 KV cache did not change GSM8K: 49.48 with INT8 KV against
48.96 with BF16 KV on the first 384 problems.

## 6. What did not help

| Idea | Result |
|---|---|
| GPTQ for the experts | No gain over round-to-nearest with asymmetric groups of 128 on held-out text, with English-only or mixed calibration |
| Own Triton 4-bit MoE kernel | 43 % of memory bandwidth, against about 80 % for Marlin |
| Triton fp32 router GEMV | Slower than cuBLAS inside the decode graph |
| INT8 GEMV kernel without tensor cores (batch 1) | 4–8 % faster per kernel in isolation, 0.9 ms slower per step inside the model |
| Per-shape tile tables for batch 16–64 | 1.1–1.5× per kernel, 2–3 % per step: within run-to-run noise |
| More KV splits in decode attention | No change |
| 4-bit attention or shared expert, 3-bit experts | Measurable quality loss (table 5.1) |

## 7. RTX 4090 and H100

Same protocol and checkpoint; the comparison tables are in the [README](README.md). Raw results:
[`results/rtx4090_same_gpu/`](results/rtx4090_same_gpu), [`results/h100_same_gpu/`](results/h100_same_gpu).

- **Same output.** The fast path of this release was checked token by token against the previous version: 4 × 64 greedy tokens at
  batch 1 and 8 × 64 at batch 8, identical on the H100 and the RTX 4090.
- **RTX 4090.** The model is loaded in CPU memory and quantized layer by layer onto the GPU (`EPODE_LOAD_CPU=1`). The prompt's KV
  cache is quantized to INT8 group by group as prefill runs, so batch 256 and 64 × 4096-token prompts fit in 24 GB. Batches 1 and
  8 use the generic tiles (2.89 and 4.64 ms; the swept ones were slower inside the model); batches 16–256 use the swept table.
- **Decode GEMM tiles.** The INT8 W8A16 kernel's tiles were tuned on the A40. On the H100, at batch 17–64, they left two thirds of
  the SMs idle (48 tiles for a 3,072-wide output on 132 SMs). Per-GPU tables from `bench/lin8_sweep.py` (`LIN8_TABLES` in
  `modeling_epode.py`) sped the decode linears up 1.2–2.5× at batch 32–256 (micro-benchmark) and decode 3–13 % end to end.

### H100 at large batch

Per-kernel GPU time of one decode step on the H100, batch 256, 512-token prompts, side stream off. The total step is 10.5 ms.

| Part | Time | Bandwidth floor |
|---|--:|--:|
| Routed experts (Marlin, 4-bit) | 3.20 ms | about 2.0 ms (6.8 GB) |
| INT8 linears (attention, shared expert, dense, head) | 3.19 ms | about 0.5 ms (1.6 GB); compute-bound here |
| Decode attention (INT8 KV) | 1.86 ms | about 0.65 ms (2.2 GB) |
| Router (fp32 cuBLAS) | 0.33 ms | |
| Other kernels (RoPE / KV write, norms, top-k sum, MoE alignment) | about 1.0 ms | |

Tried for the linears:

| Kernel | Batch 1–8 | Batch 32–64 | Batch 128–256 | Error vs fp32 |
|---|---|---|---|--:|
| This engine (Triton W8A16, swept tiles) | fastest (77 % of bandwidth) | 1.1–1.6× slower than cuBLAS BF16 | 1.5× slower than cuBLAS BF16 | 0.17 % |
| vLLM Machete (Hopper mixed-input GEMM, INT8) | 1.6–2.5× slower | about this engine | 1.3–1.7× faster than this engine | 0.27 % |
| FP8 activations × FP8 weights (`torch._scaled_mm`) | slower | faster | 1.6× faster | 2.6 % |

FP8 activations add 2.6 % relative error per linear, so they stay off (`EPODE_W8A8_MIN`, default 0); INT8 activations were used
instead (section 8).
These were addressed next; see section 8.

## 8. Large batch and prefill on the H100 (this version)

- **INT8 activations at batch ≥ 64.** Each row is quantized to INT8 (absmax / 127) and the decode GEMMs run on the INT8 tensor
  cores with exact int32 sums (`_k_lin8a8`). Against the W8A16 kernel: 2.0–2.3× faster per GEMM at batch 256. Perplexity with INT8
  activations on every linear: +0.14 % (FP8 e4m3 activations: +0.23 %, and 2.6 % relative error per GEMM in the micro-benchmark).
- **No separate quantization kernels.** The INT8 copy of each activation row is written by the kernel that produces the row: the
  RMSNorm / combine kernels (attention and shared-expert inputs, head), the attention-output merge (one program per row, all heads),
  and SwiGLU. Batch 64 / 128: 5.14 → 4.74 / 7.05 → 5.97 ms.
- **Top-2 expert rows summed in the combine kernel** (fp32) instead of vLLM's bf16 sum kernel: −0.3 ms at batch 256.
- **Decode attention tiles for batch ≥ 128** (32 slots, 2 warps): −10 % per layer at 256 × 640.
- **Prefill.** Benchmarks now keep only the last position's logits, as a server prefill does (−8 %). FlashAttention-3 for unpadded
  prompts, with q / k / v written directly in its layout: attention 9.0 → 3.7 ms per 8 × 1024 prompt, 103,015 → 106,971 tokens / s.
  INT8 x INT8 GEMMs do not help prefill on the H100: at 8,192 rows `torch._int_mm` is no faster than dequantize + BF16 cuBLAS (which
  is already near the BF16 peak).

Tried and dropped: a 3xTF32 tensor-core router GEMM (52 µs per call vs 5–11 µs for cuBLAS fp32), Machete for the INT8 linears
(slower than the swept Triton tiles below batch 128 and needs a second weight copy).

Determinism: above batch 1 the Marlin MoE kernel reduces with atomics. At batch 64, two runs of the same code agree on about 60 % of
64 greedy tokens (the first token always agrees); the same holds between this version and the previous one.

## 9. Several GPUs

vLLM 0.35 with the fp32-residual port of the post-training repository (`odyssey/posttrain/serving/vllm_plugin`), Odyssey chat model,
2 × A100 80 GB with NVLink, 512 maths prompts × 8 sampled answers (temperature 1, up to 512 new tokens), prompts sent as
token ids, all requests in flight at once (`serving/bench_serve.py`). Greedy agreement: the first 64 prompts, greedy, compared with the
one-GPU replicas (`serving/greedy_check.py`).

| Layout | vLLM flags | Generated tokens / s | Answers / s | Greedy identical |
|---|---|--:|--:|--:|
| One-GPU replicas, 256 sequences each | two servers, `--max-num-seqs 256` | 14,674 | 62 | — |
| One-GPU replicas, 1,024 sequences each | two servers, `--max-num-seqs 1024` | 20,499 | 88 | reference |
| Tensor parallel | `--tensor-parallel-size 2` | 11,404 | 49 | 45 / 64 |
| Data-parallel attention, expert-parallel MoE | `--data-parallel-size 2 --enable-expert-parallel --hf-overrides '{"num_experts": 80}'` | 20,776 | 89 | 42 / 64 |

Two loader details make the parallel layouts work. First, routed experts are copied whole only when the parameter has the full shape.
Otherwise each expert's gate/up and down matrices go through the parameter's own `weight_loader`, with the global expert id, so vLLM
keeps the slice that belongs to the rank. Second, the expert count must be visible in the config under the name vLLM's expert-parallel
code reads (`num_experts`). Without it, the engine stops with "Number of experts must be > 0".

