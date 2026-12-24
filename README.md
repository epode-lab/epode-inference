# Epode inference

Inference for the [Epode](https://github.com/epode-lab/epode) language models. Models, training and evaluation live in
[epode-lab/epode](https://github.com/epode-lab/epode); this repository is the inference path.

## Install

From a release wheel, with one command (Python 3.10 to 3.12; the releases list the wheel of each version with its `SHA256SUMS`):

```bash
pip install https://github.com/epode-lab/epode-inference/releases/download/v0.2.0/epode_infer-0.2.0-py3-none-any.whl
```

Install PyTorch for your CUDA (or CPU) build first; the Marlin 4-bit expert kernel needs the `[marlin]` extra (vLLM).
For development, from a checkout: `pip install -e ".[dev]"`. To try it without a GPU or private weights, [Tiny Epode](https://github.com/epode-lab/epode/blob/main/tiny/README.md)
trains a small Epode model on a CPU in a few minutes and runs this package against it.

## Odyssey 15B

A single-GPU inference path for Odyssey 15B (15.1B total / 1.87B active parameters, 80 routed experts top-2 plus a shared expert).
It runs in Hugging Face `transformers` (`trust_remote_code`). The decode step is fused Triton kernels replayed as a CUDA graph.

![Decode throughput on one A40](figures/decode_throughput_a40.svg)

Each comparison below was measured on one GPU, back to back, against vLLM 0.34 serving Qwen2.5-7B in its fastest configuration
we found (FP8 weights, FP8 KV cache, JIT kernels enabled). Numbers are ms per decode step for 512-token prompts; lower is faster.

| Batch | A40 (48 GB): Odyssey | A40: Qwen2.5-7B vLLM | RTX 4090 (24 GB): Odyssey | RTX 4090: Qwen2.5-7B vLLM | H100 SXM: Odyssey | H100 SXM: Qwen2.5-7B vLLM |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | **4.79** | 14.63 | **2.89** | 11.04 | **2.63** | 4.03 |
| 8 | **7.63** | 14.98 | **4.59** | 11.22 | **2.99** | 4.22 |
| 32 | **11.23** | 16.37 | **7.13** | 12.09 | **4.04** | 4.72 |
| 64 | **16.06** | 19.62 | **9.13** | 13.26 | **4.74** | 4.88 |
| 128 | **23.03** | 34.14 | **12.35** | 16.50 | **5.97** | 6.30 |
| 256 | **35.49** | 65.05 | **17.34** | 24.31 | 8.7–9.0 | **8.32** |

4096-token prompts:

| Batch | A40: Odyssey | A40: vLLM | RTX 4090: Odyssey | RTX 4090: vLLM | H100: Odyssey | H100: vLLM |
|--:|--:|--:|--:|--:|--:|--:|
| 8 | **9.25** | 16.63 | **5.15** | 12.23 | **3.14** | 4.52 |
| 32 | **14.36** | 23.06 | **8.76** | 16.44 | **4.47** | 5.83 |
| 64 | **22.04** | 32.67 | **11.93** | 21.46 | **5.82** | 7.17 |

The A40 column is the first release of the engine; the RTX 4090 and H100 columns are this version (`EPODE_DEPLOY=1`). The H100 at
batch 256 is the one place where vLLM is still ahead (4–7 %, two alternating runs each).

### Other engines, same H100

The same Odyssey checkpoint in vLLM (a port of the model, [`engines/vllm/`](engines/vllm)) and in llama.cpp, and Qwen2.5-7B in SGLang:

| ms per decode step | Batch 1 | 8 | 32 | 64 | 128 | 256 | Prefill (tokens / s, 8 × 1024) |
|---|--:|--:|--:|--:|--:|--:|--:|
| **Odyssey, this engine** | **2.63** | **2.99** | **4.04** | **4.74** | **5.97** | 8.7–9.0 | 107,000 |
| Odyssey, vLLM (FP8 weights and activations, FP8 KV) | 3.07 | 3.48 | 4.25 | 4.83 | 6.23 | 8.99 | **143,118** |
| Odyssey, llama.cpp Q4_K_M | 2.58 | | | | | | 16,053 (512) |
| Qwen2.5-7B, vLLM FP8 + FP8 KV | 4.03 | 4.22 | 4.72 | 4.88 | 6.30 | **8.32** | 59,864 |
| Qwen2.5-7B, SGLang FP8 + FP8 KV | 4.29 | 4.59 | 4.86 | 5.62 | 6.78 | 9.82 | 63,551 |

- On the same model, this engine decodes 1.17× faster than vLLM at batch 1–8 and 1–5 % faster at batch 32–256, with experts in
  4 bits (vLLM keeps them in 8).
- vLLM prefills the same model 1.3× faster: it runs every GEMM, experts included, with FP8 activations on Hopper's FP8 tensor cores.
  Here prefill keeps BF16 activations (dequantized INT8 weights, cuBLAS) and 4-bit Marlin experts; the experts are a third of the
  prefill time.

### Several GPUs (vLLM, 2 × A100 80 GB with NVLink)

Throughput when many sampled answers are needed (the RL and data-generation workload): the Odyssey chat model, 512 maths prompts × 8
answers, temperature 1, up to 512 new tokens. These runs use the vLLM port of the post-training repository
([`serving/`](https://github.com/epode-lab/epode-posttraining/tree/main/odyssey/posttrain/serving)), which keeps the fp32 residual stream of the evaluation model and loads routed experts through vLLM's
expert weight loader, so the model also runs tensor parallel and expert parallel.

| Layout | Generated tokens / s | Answers / s | Greedy answers identical to one-GPU replicas |
|---|--:|--:|--:|
| Two one-GPU replicas, 256 sequences each | 14,674 | 62 | — |
| Two one-GPU replicas, 1,024 sequences each | 20,499 | 88 | reference |
| Tensor parallel 2 | 11,404 | 49 | 45 / 64 |
| Data-parallel attention + expert-parallel MoE (40 experts per GPU) | **20,776** | **89** | 42 / 64 |

- With 1.87B active parameters the model fits one GPU, so independent replicas are already near the best. Expert parallel matches them
  while each GPU holds half of the experts, which leaves more memory for the KV cache. It is the layout for GPUs that cannot hold the
  whole model.
- Tensor parallel is about half as fast. In this port only the routed experts are split (along the intermediate dimension); attention,
  the dense layers and the shared expert are replicated on both GPUs.
- Answers that differ from the replicas' diverge late, from bf16 summation order.
- On one B300, the same port runs beside the trainer as the RL sampler at about 53,000 generated tokens / s. After every optimizer
  step it loads the 2.85 GB of trained weights in about 2 s.

### Memory and loading

- Weights take 8.1 GiB on the A40, against 8.2 GiB for Qwen2.5-7B in FP8. Peak memory on the RTX 4090 is 15.8 GiB at batch 256 and
  19.1 GiB for 64 × 4096-token prompts.
- The RTX 4090 loads the BF16 checkpoint in CPU memory and quantizes it layer by layer (`EPODE_LOAD_CPU=1`). The prompt's KV cache is
  quantized to INT8 group by group as prefill runs.
- **Stock `transformers`.** On the same model, the engine is 6–13× faster than eager decoding (batch 1: 63.4 → 4.8 ms on the A40) and
  needs 3.5× less memory (28.2 → 8.1 GiB).

The speed comes from two sources:
- **The model.** Each token reads 1.87B parameters, not 7B.
- **The kernels.** Without them the same model is 13× slower.

**llama.cpp.** The model also runs in llama.cpp, on CPUs, Macs and other GPUs: Q4_K_M is 9.2 GB at +0.4 % perplexity, and 2.0–3.1×
faster than Qwen2.5-7B in the same build (RTX 4090, Apple M4). See [llama_cpp/](llama_cpp/README.md).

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
| Decode GEMMs at batch ≥ 64 | INT8 activations (one scale per row, written by the preceding norm / merge / SwiGLU kernel) | INT8 tensor cores, exact int32 sums |
| Top-2 expert sum | fp32, inside the combine kernel | |
| Prompt attention on Hopper | FlashAttention-3 (vLLM's build) when the prompt has no padding | Exact up to bf16 rounding |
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
model, tok = load_odyssey("odyssey15b_safetensors/", cfg, "path/to/tokenizer.json")   # a safetensors folder, or a .pt checkpoint
out = model.generate(**tok("The capital of Kenya is", return_tensors="pt").to("cuda"), max_new_tokens=32, do_sample=False)
print(tok.decode(out[0]))
```

Text in, text out, with sampling controls and stop strings:

```python
from epode_infer.generation import generate_text, stream_text
from epode_infer.sampling import SamplingConfig

cfg = SamplingConfig(temperature=0.7, top_p=0.9, min_p=0.05, dry_multiplier=0.8)   # DRY: penalises continuing a repeat
print(generate_text(model, tok, ["The capital of Kenya is"], max_new_tokens=64, sampling=cfg, stop=["\n\n"], seed=0)[0])
for piece in stream_text(model, tok, "Write a haiku about rain.", max_new_tokens=64, sampling=cfg):
    print(piece, end="", flush=True)
```

`SamplingConfig` covers temperature, top-k, top-p, min-p, repetition / frequency / presence penalties, no-repeat n-grams
and DRY. Each processor in `epode_infer.sampling` is also a transformers logits processor, so it can be passed to
`model.generate(logits_processor=...)` directly. Plain greedy decoding (and temperature-only sampling) runs on the
CUDA-graph path, which samples from the full distribution (no top-k); any other option sends the call through
transformers' `generate`, so no option is silently ignored.

### OpenAI-compatible server

```bash
python -m epode_infer.server --ckpt odyssey15b_safetensors/ --tokenizer path/to/tokenizer.json --port 8000
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of Kenya is", "max_tokens": 32, "temperature": 0}'
```

`/v1/completions` and `/v1/chat/completions` (with `stream: true` as server-sent events), `/v1/models`, `/health`.
Besides the OpenAI sampling fields it accepts `top_k`, `min_p`, `repetition_penalty`, `no_repeat_ngram_size`,
`dry_multiplier` and `stop_token_ids`. Concurrent requests that are not streamed and carry no seed are batched (requests
with the same settings that arrive within `--batch-wait-ms` are generated together, up to `--max-batch` prompts); streamed
and seeded requests run on their own. `GET /metrics` reports requests, errors, batches, latency and time-to-first-token
percentiles and generated tokens per second. It listens on 127.0.0.1 by default; put your own access control in front
before exposing it.

**Tool calling.** `/v1/chat/completions` takes `tools`, assistant messages with `tool_calls` and `tool` messages, in the
Hermes convention the Epode chat models are trained on: signatures inside `<tools></tools>` in the system block, calls as
`<tool_call>` blocks, results as `<tool_response>` blocks. `<tool_call>` blocks in the reply come back as OpenAI
`tool_calls` with `finish_reason: "tool_calls"`, so [epode-agent](https://github.com/epode-lab/epode-agent) and the
function-calling tasks of [epode-eval](https://github.com/epode-lab/epode-eval) run against this server.

```bash
python -m epode_infer.server --ckpt odyssey_chat_safetensors/ --tokenizer tokenizer.json --chat-format epode   # chat models
python -m epode_infer.server --ckpt tiny_run/checkpoints/tiny-epode-chat --cpu --chat-format epode      # a small model on the CPU
```

`--chat-format epode` renders the layout of the chat models (the same text as their Jinja chat template) and ends replies
at their end-of-turn tokens; `--chat-template FILE.jinja` uses a template file instead.
`--cpu` runs the model on the CPU in float32 (for small models such as [Tiny Epode](https://github.com/epode-lab/epode/blob/main/tiny/README.md)).
Without `--config` and `--tokenizer`, the configuration is read from the folder's `epode_checkpoint.json` and the tokenizer
from its `tokenizer.json`. A folder with a manifest is checked against it before the server starts (a mismatch stops it), and
`GET /v1/models` then lists the weights' SHA-256, which epode-eval records as the identity of the model it evaluated.
`--no-verify` skips the check (it reads every weight file once) and lists no hashes.

What the server does not do: it does not constrain decoding, so whether the model calls a tool and whether the call is
valid JSON is up to the model (a reply with an unreadable call is returned as text, unchanged); with tools in the request
a streamed reply is sent after it is complete; and `tool_choice` values that force a call, `n` > 1, `logprobs` and JSON
`response_format` are refused with status 400 instead of being ignored. The exact subset of the API is in the
[Inference API specification](https://github.com/epode-lab/epode/blob/main/specs/inference-api.md).

The protocol is tested on CPU with a tiny model fitted to make one call (`tests/test_server_tools.py`), and across
repositories with the agent harness and the evaluation backend (`tests/integration/`). It has not yet been measured on
Odyssey weights through this server: the chat model's own function-calling scores so far come from vLLM.

### Checkpoints

`load_odyssey` reads safetensors, or a `.pt` file with a weights-only load: a pickle is never fully unpickled unless
you pass `trust_pickle=True`. To turn a training checkpoint into a safetensors folder once, on a machine where you trust
the file:

```bash
python -m epode_infer.checkpoint convert odyssey15b.pt odyssey15b_safetensors/ --trust-pickle
```

### Tests

```bash
pip install -e ".[dev]" && python -m pytest      # CPU only: a tiny random model, sampling, generation, checkpoints, the server
# one tool call across repositories: this server, the epode-agent harness and the epode-eval backend
pip install -e ../epode-agent -e ../epode-eval && python -m pytest tests/integration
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

- Measured on A40 (sm_86), RTX 4090 (sm_89) and H100 SXM (sm_90).
- Perplexity on held-out text, against BF16: +0.19 % for the deployment configuration's prompt path; INT8 activations, used only when
  decoding at batch ≥ 64, add at most 0.14 % (measured with them on every linear).
- The decode GEMM tiles come from per-GPU tables (`LIN8_TABLES`,
  swept with `bench/lin8_sweep.py`); other GPUs use generic tiles.
- The Marlin MoE kernel reduces with atomic adds above batch 1. Repeated runs agree 100 % at batch 1, but only about 82–93 % of
  greedy tokens at batch 8–32. Quality is unaffected.
- The comparison is between different models: a 15B MoE and a 7B dense model. Odyssey is still in training (12 % of its token budget),
  and its scores are below Qwen2.5-7B's.
