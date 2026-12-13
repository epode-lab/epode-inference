#!/usr/bin/env python3
"""ppl_vllm.py HF_DIR TEXT_FILE [QUANT] - perplexity of Odyssey served by vLLM, scored like llama-perplexity (chunks of 1024 tokens,
second half of each chunk), from prompt log-probs; compares with the PyTorch reference (6.9286 on the 32,704-token check text)."""
import math
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import epode_vllm  # noqa: E402

epode_vllm.register()
from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

hf, text = sys.argv[1:3]; Q = sys.argv[3] if len(sys.argv) > 3 else ""
N_CTX, N_CHUNK = 1024, 64
ids = AutoTokenizer.from_pretrained(hf)(open(text).read())["input_ids"]
llm = LLM(model=hf, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=2048, enable_prefix_caching=False, seed=0,
          **({"quantization": Q} if Q else {}))
chunks = [ids[j * N_CTX:(j + 1) * N_CTX] for j in range(min(N_CHUNK, len(ids) // N_CTX))]
outs = llm.generate([TokensPrompt(prompt_token_ids=c) for c in chunks], SamplingParams(max_tokens=1, prompt_logprobs=0), use_tqdm=False)
nll, n, first = 0.0, 0, N_CTX // 2
for c, o in zip(chunks, outs):
    for pos in range(first + 1, N_CTX):
        nll -= o.prompt_logprobs[pos][c[pos]].logprob; n += 1
g = llm.generate([TokensPrompt(prompt_token_ids=AutoTokenizer.from_pretrained(hf)("The capital of Kenya is")["input_ids"])],
                 SamplingParams(temperature=0, max_tokens=24), use_tqdm=False)[0].outputs[0].text
print(f"VLLM_PPL {math.exp(nll / n):.4f} tokens {n} quant {Q or 'bf16'} | greedy: The capital of Kenya is{g!r}", flush=True)
