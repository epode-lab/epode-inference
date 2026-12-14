# Epode models in llama.cpp

Every Epode model (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B, Odyssey 15B; base and instruct) runs in [llama.cpp](https://github.com/ggml-org/llama.cpp) as architecture `epode`. Quantized GGUF files run on a CPU, a
Mac (Metal) or any GPU llama.cpp supports. Odyssey 15B's 4-bit file is 9.2 GB, and each token reads about 1 GB of weights (1.87B active
parameters).

## What the patch adds

[`llama.cpp-epode.patch`](llama.cpp-epode.patch) applies to llama.cpp commit `261cd49`. It adds one model file,
`src/models/epode.cpp`, plus a few registration lines. It reuses llama.cpp's existing parts for:

- gated attention (sigmoid gate before the output projection);
- q/k RMSNorm;
- interleaved sliding-window / global attention with separate RoPE bases;
- the sigmoid router with a selection bias, normalized top-2 weights and one shared expert;
- leading dense layers.

It adds what llama.cpp did not have:

- **Value residual.** Every layer after the first mixes in the first layer's values,
  `v = (1 - λ) v + λ v₀`, with λ per layer stored in the GGUF as `epode.attention.value_residual_lambda`.
- **Final logit softcap** (30).
- **A per-layer window table.** Every fourth layer and the last are global.
- **A per-model input embedding scale.** `epode.embedding_scale` when the GGUF sets it (Canto 3.3B: 1.0), otherwise √d.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 261cd49
git apply /path/to/llama.cpp-epode.patch
cmake -B build -DGGML_CUDA=ON          # or -DGGML_METAL=ON on a Mac, or neither for CPU only
cmake --build build -j --target llama-cli llama-quantize llama-perplexity llama-bench
```

## Converting and quantizing

```bash
python convert_odyssey_to_gguf.py odyssey15b.pt ../epode_infer/config_odyssey15b.json tokenizer.json odyssey15b-bf16.gguf \
    --gguf-py /path/to/llama.cpp/gguf-py
llama.cpp/build/bin/llama-quantize odyssey15b-bf16.gguf odyssey15b-Q4_K_M.gguf Q4_K_M
llama.cpp/build/bin/llama-cli -m odyssey15b-Q4_K_M.gguf -p "The capital of Kenya is" -n 64 --temp 0
```

The tokenizer is byte-level BPE with the Qwen2 pre-tokenizer pattern. `<|eot|>` (id 0) ends every training document. Prompts start
without a BOS token.

## Note, Verse, Canto and Saga

[`convert_epode_to_gguf.py`](convert_epode_to_gguf.py) converts any Epode model from its Hugging Face folder (base or instruct).
It reads the sizes, RoPE bases, embedding scale, tied or separate output head, tokenizer, end-of-generation tokens and chat template
from the folder.

```bash
python convert_epode_to_gguf.py Saga-7B-Instruct saga7b-instruct-bf16.gguf --gguf-py /path/to/llama.cpp/gguf-py
llama.cpp/build/bin/llama-quantize saga7b-instruct-bf16.gguf saga7b-instruct-Q4_K_M.gguf Q4_K_M
```

Tokenizers: Note, Verse, Saga and Odyssey use the Qwen2 pre-tokenizer pattern (single digits). Canto's 100k vocabulary uses the
cl100k pattern (`dbrx` in llama.cpp). Note, Verse and Canto prepend a document token, so their GGUFs set `add_bos`. Saga and Odyssey
prompts start without one.

[`ref_ppl_hf.py`](ref_ppl_hf.py) scores the same held-out text with the PyTorch reference the way `llama-perplexity` does (16 chunks of
1,024 tokens, BF16 weights). Base models, BF16 GGUF:

| Model | PyTorch reference | llama.cpp | Difference |
|---|--:|--:|--:|
| Note 0.5B | 19.2184 | 19.2322 | +0.07 % |
| Verse 1B | 15.4149 | 15.4257 | +0.07 % |
| Canto 3.3B | 10.7386 | 10.7427 | +0.04 % |
| Saga 7B | 10.6816 | 10.6815 | −0.001 % |

The small remaining gaps come from tokenization, not the model: llama.cpp splits the 30–35k-token file into 14–23 more tokens than
the Hugging Face tokenizer, which shifts the chunk boundaries slightly. The first 256 tokens are identical for every model.

Q4_K_M file sizes: Note 0.33 GB, Verse 0.75 GB, Canto 2.19 GB, Saga 4.20 GB.

Apple M4, 16 GB, Metal, instruct models, Q4_K_M, `llama-bench`, one sequence, 512-token prompt, 128 generated tokens:

| Model | Generation, flash attention on (tokens / s) | Off | Prompt, flash attention on (tokens / s) | Off |
|---|--:|--:|--:|--:|
| Note 0.5B | **329** | 289 | **7,933** | 5,876 |
| Verse 1B | **201** | 181 | **3,572** | 2,724 |
| Canto 3.3B | **74** | 66 | **1,039** | 754 |

Flash attention (`-fa 1`) is faster for every model on the Mac.

## Correctness (Odyssey 15B)

[`ref_ppl.py`](ref_ppl.py) scores the same held-out text with the PyTorch reference, exactly as `llama-perplexity` does: 64 chunks
of 1,024 tokens, second half of each chunk scored, 32,704 tokens.

| | Perplexity |
|---|--:|
| PyTorch reference (BF16) | 6.9286 |
| llama.cpp, BF16 GGUF (H100) | 6.9278 ± 0.100 |

Greedy continuations agree, e.g. "The capital of Kenya is Nairobi. It is the largest city in Kenya and the country's economic,
cultural, and political center."

## Quantizations

Same text and scoring. Speed: `llama-bench` on one H100 SXM, all layers on the GPU, one sequence.

| File | Size | Perplexity | vs BF16 | Generation (tokens / s) | Prompt (tokens / s) |
|---|--:|--:|--:|--:|--:|
| BF16 | 30.3 GB | 6.9278 | | 243 | 11,794 |
| Q8_0 | 16.1 GB | 6.9281 | +0.004 % | 352 | 17,893 |
| Q6_K | 12.4 GB | 6.9313 | +0.05 % | 364 | 15,199 |
| Q5_K_M | 10.7 GB | 6.9422 | +0.21 % | 369 | 16,054 |
| **Q4_K_M** | **9.2 GB** | **6.9565** | **+0.41 %** | **388** | **16,053** |
| Q4_0 | 8.6 GB | 6.9849 | +0.82 % | 413 | 16,138 |
| Q3_K_M | 7.3 GB | 7.0312 | +1.49 % | 393 | 15,996 |

## Against a dense 7B model, same llama.cpp build

Qwen2.5-7B converted with llama.cpp's own `convert_hf_to_gguf.py` and quantized the same way. `llama-bench`, one sequence, 512-token
prompt, 128 generated tokens.

| Machine | File | Odyssey 15B: generation (tokens / s) | Qwen2.5-7B: generation | Odyssey: prompt | Qwen2.5-7B: prompt |
|---|---|--:|--:|--:|--:|
| RTX 4090, all layers on the GPU | Q4_K_M | **363.6** (2.0×) | 183.9 | **20,039** | 12,999 |
| RTX 4090, all layers on the GPU | Q8_0 | **279.1** (2.4×) | 114.7 | **16,954** | 13,700 |
| CPU only, 16 threads (Xeon, 4090 pod) | Q4_K_M | **48.5** (3.0×) | 16.2 | **246** (128-token prompt) | 91 |
| Apple M4, 16 GB (Metal) | Q4_K_M | **63.6** (3.1×) | 20.2 | **737** | 224 |
| Apple M4, 16 GB (Metal) | Q3_K_M | 59.4 | | 716 | |
| Apple M4, CPU only, 4 threads | Q4_K_M | **27.5** (1.8×) | 15.4 | 50 (128-token prompt) | **65** |

The gap is widest on the CPU, where generation is limited by memory bandwidth. Odyssey reads about 1 GB of Q4_K_M weights per
token (1.87B active parameters); Qwen2.5-7B reads 4.4 GB.

On the Mac the 4-bit file is the better choice: Q3_K_M saves 1.9 GB but generates slower (more work to unpack each weight). With
4 CPU threads and no GPU, prompt processing is slower than the dense model's: a long prompt touches all 80 experts, and four threads
do not hide that; generation is still 1.8× faster.
