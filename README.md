# Epode inference

Inference for the [Epode](https://github.com/epode-lab/epode) language models. Models, training and evaluation live in
[epode-lab/epode](https://github.com/epode-lab/epode); this repository is the inference path.

## Odyssey 15B

A single-GPU inference path for Odyssey 15B (15.1B total / 1.87B active parameters, 80 routed experts top-2 plus a shared expert).
It runs in Hugging Face `transformers` (`trust_remote_code`). The decode step is fused Triton kernels replayed as a CUDA graph.

![Decode throughput on one A40](figures/decode_throughput_a40.svg)

Each comparison below was measured on one GPU, back to back, against vLLM 0.34 serving Qwen2.5-7B in its fastest configuration
we found (FP8 weights, FP8 KV cache, JIT kernels enabled). Numbers are ms per decode step for 512-token prompts; lower is faster.

| Batch | A40 (48 GB): Odyssey | A40: Qwen2.5-7B vLLM | RTX 4090 (24 GB): Odyssey | RTX 4090: Qwen2.5-7B vLLM | H100 SXM: Odyssey | H100 SXM: Qwen2.5-7B vLLM |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | **4.79** | 14.63 | **2.89** | 11.04 | **2.64** | 4.03 |
| 8 | **7.63** | 14.98 | **4.64** | 11.22 | **3.08** | 4.22 |
| 32 | **11.23** | 16.37 | **7.14** | 12.09 | **4.19** | 4.72 |
| 64 | **16.06** | 19.62 | **9.48** | 13.26 | 5.14 | **4.88** |
| 128 | **23.03** | 34.14 | **13.62** | 16.50 | 7.05 | **6.30** |
| 256 | **35.49** | 65.05 | **20.68** | 24.31 | 10.20 | **8.32** |

4096-token prompts:

| Batch | A40: Odyssey | A40: vLLM | RTX 4090: Odyssey | RTX 4090: vLLM | H100: Odyssey | H100: vLLM |
|--:|--:|--:|--:|--:|--:|--:|
| 8 | **9.25** | 16.63 | **5.24** | 12.23 | **3.29** | 4.52 |
| 32 | **14.36** | 23.06 | **8.78** | 16.44 | **4.66** | 5.83 |
| 64 | **22.04** | 32.67 | **12.23** | 21.46 | **5.96** | 7.17 |

Other numbers:

- **Prefill.** On the A40, 8 × 1024 tokens run at 20,476 tokens / s against 5,666 for vLLM; on the H100, about 90,000 against 59,864.
- **Memory.** Weights take 8.1 GiB on the A40, against 8.2 GiB for Qwen2.5-7B in FP8. Peak memory on the RTX 4090 is 15.6 GiB at
  batch 256 and 18.9 GiB for 64 × 4096-token prompts. The 4090 loads the BF16 checkpoint in CPU memory and quantizes it layer by
  layer (`EPODE_LOAD_CPU=1`).
- **Stock `transformers`.** On the same model, the engine is 6–13× faster than eager decoding (batch 1: 63.4 → 4.8 ms) and needs
  3.5× less memory (28.2 → 8.1 GiB).

The speed comes from two sources:
- **The model.** Each token reads 1.87B parameters, not 7B.
- **The kernels.** Without them the same model is 13× slower.

On the H100 at batch 64–256 vLLM is still faster. Almost all 80 experts are read every step, and vLLM's Hopper FP8 GEMMs are very
efficient there; work on this is in progress (see [BENCHMARKS.md](BENCHMARKS.md#h100-at-large-batch)).

**llama.cpp.** The model also runs in llama.cpp, on CPUs, Macs and other GPUs; Q4_K_M is 9.2 GB at +0.4 % perplexity. See
[llama_cpp/](llama_cpp/README.md).

## Quality of the deployment configuration

Full test sets, lm-eval 0.4.13, the same harness as the [results table](https://github.com/epode-lab/epode#results). The checkpoint is the Odyssey 28.5k
recency-weighted average.

| | BF16 | Deployment configuration | Δ |
|---|--:|--:|--:|
| avg8 (eight 0-shot tasks) | 68.43 | 68.28 | −0.15 |
| MMLU 5-shot | 48.68 | 48.21 | −0.47 |
| GSM8K 8-shot CoT (strict) | 51.40 | 50.64 | −0.76 |
| HumanEval pass@1 | 39.63 | 38.41 | −1.22 |
| MBPP pass@1 | 42.60 | 43.40 | +0.80 |
| CMMLU 0-shot | 46.26 | 46.39 | +0.13 |
| Held-out text, bits per byte | 0.7204 | 0.7214 | +0.14 % |

Most differences are within the run-to-run noise of a single evaluation: about ±1.4 on GSM8K and ±3.8 on HumanEval. MMLU −0.5 is
the one consistent loss.

## What the deployment configuration does

`EPODE_DEPLOY=1` turns on all of the following; each switch can also be set on its own (see the docstring of
[`modeling_epode.py`](epode_infer/modeling_epode.py)).

| Part | Format | Kernel |
|---|---|---|
| Routed experts (13.6B of 15.1B parameters) | 4-bit, asymmetric, groups of 128 | vLLM's Marlin MoE kernel |
| Attention, shared expert, dense FFN | INT8, one scale per output row | Decode: Triton W8A16. Prefill: one dequantization to BF16, then cuBLAS |
| Tied embedding / LM head | INT8 only (no BF16 copy kept) | Same W8A16 kernel; rows dequantized on lookup |
| KV cache | INT8, one scale per (sequence, KV head, position) | Fused decode attention |
| KV cache of the 19 sliding-window layers | Ring buffer of 1,024 positions | Exact |
| Decode step | One CUDA graph per call; temperature sampling inside the graph (Gumbel-max) | |
| Long prompts | Prefilled in row groups of ≤ 32,768 tokens | Exact |

Quantization happens when the model loads, from the released BF16 checkpoint. There is no separate quantized file.

## Usage

```bash
pip install "epode-infer[marlin] @ git+https://github.com/epode-lab/epode-inference"   # [marlin]: vLLM supplies the Marlin MoE kernel
```

```python
import os
os.environ["EPODE_DEPLOY"] = "1"          # before importing the model code
import epode_infer, os.path
from epode_infer.load import load_odyssey
cfg = os.path.join(os.path.dirname(epode_infer.__file__), "config_odyssey15b.json")   # shipped with the package
model, tok = load_odyssey("odyssey15b.pt", cfg, "path/to/tokenizer.json")
out = model.generate(**tok("The capital of Kenya is", return_tensors="pt").to("cuda"), max_new_tokens=32, do_sample=False)
print(tok.decode(out[0]))
```

## Reproducing the numbers

```bash
bash bench/run_all.sh /path/to/odyssey15b.pt /path/to/tokenizer.json /path/to/heldout_text_dir /path/to/Qwen2.5-7B
```

- `bench/decode_bench.py` and `bench/vllm_bench.py` use the same measurement: prompts of fixed length, greedy decoding, prefix
  caching off, and time per step = (t(129 new) − t(1 new)) / 128.
- Raw results of the run above are in [`results/a40_same_gpu/`](results/a40_same_gpu).
- The full method, every number and what did not work are in [BENCHMARKS.md](BENCHMARKS.md).

## Limits

- Measured on A40 (sm_86), RTX 4090 (sm_89) and H100 SXM (sm_90). The decode GEMM tiles come from per-GPU tables (`LIN8_TABLES`,
  swept with `bench/lin8_sweep.py`); other GPUs use generic tiles.
- The Marlin MoE kernel reduces with atomic adds above batch 1. Repeated runs agree 100 % at batch 1, but only about 82–93 % of
  greedy tokens at batch 8–32. Quality is unaffected.
- The comparison is between different models: a 15B MoE and a 7B dense model. Odyssey is still in training (12 % of its token budget),
  and its scores are below Qwen2.5-7B's.
