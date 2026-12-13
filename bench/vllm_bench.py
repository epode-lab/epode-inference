#!/usr/bin/env python3
"""vllm_bench.py MODEL TAG OUT_JSON [QUANT] - the same measurement as decode_bench.py, for a model served by vLLM.

vLLM (CUDA graphs, PagedAttention, prefix caching off): prefill 8 x 1024 and 4 x 4096 (tokens / s); greedy decode with DEC_T-token
prompts (default 512) at batch sizes DEC_BS (default 1,8,32,64,128,256), ms per step = (t(129 new) - t(1 new)) / 128.
Random in-vocabulary prompt ids (speed does not depend on content; ignore_eos keeps every sequence running).
QUANT: '' (bf16) or 'fp8' (FP8 weights; W8A16 Marlin on sm_86). KV8=1 adds an FP8 KV cache (needs ninja + nvcc for vLLM's JIT kernels).
NO_PREFILL=1 skips the prefill shapes.
"""
import json, os, sys, time, random
if os.environ.get('EPODE_VLLM'):          # path of engines/vllm/epode_vllm.py: serve Odyssey itself (registered in this process)
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0'); sys.path.insert(0, os.path.dirname(os.environ['EPODE_VLLM']))
    __import__('epode_vllm').register()
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
M, TAG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; Q = sys.argv[4] if len(sys.argv) > 4 else ''
kw = dict(model=M, dtype='bfloat16', gpu_memory_utilization=0.90, max_model_len=4608, seed=0, max_num_seqs=256, enable_prefix_caching=False, **({'kv_cache_dtype': 'fp8'} if os.environ.get('KV8') == '1' else {}))
if Q: kw['quantization'] = Q
t0 = time.time(); llm = LLM(**kw); load = time.time() - t0
V = min(llm.get_tokenizer().vocab_size, 100000); R = random.Random(0)
P = lambda B, T: [TokensPrompt(prompt_token_ids=[R.randrange(1000, V) for _ in range(T)]) for _ in range(B)]
def run(ps, n):
    sp = SamplingParams(temperature=0, max_tokens=n, min_tokens=n, ignore_eos=True)
    t = time.time(); llm.generate(ps, sp, use_tqdm=False); return time.time() - t
run(P(4, 256), 8)   # warm-up / graph capture
res = dict(tag=TAG, model=M, quant=Q or 'bf16', load_s=round(load, 1), prefill={}, decode={})
for B, T in ([] if os.environ.get('NO_PREFILL') else [(8, 1024), (4, 4096)]):
    ps = P(B, T); run(ps, 1); s = min(run(ps, 1) for _ in range(3)); res['prefill'][f'{B}x{T}'] = dict(tok_s=round(B * T / s), sec=round(s, 3))
DT = int(os.environ.get('DEC_T', '512'))
for B in [int(b) for b in os.environ.get('DEC_BS', '1,8,32,64,128,256').split(',')]:
    ps = P(B, DT); t1 = min(run(ps, 1) for _ in range(2)); t129 = min(run(ps, 129) for _ in range(2))
    ms = (t129 - t1) / 128 * 1000; res['decode'][f'bs{B}'] = dict(ms_per_step=round(ms, 2), gen_tok_s=round(B * 1000 / ms, 1))
json.dump(res, open(OUT, 'w'), indent=1); print('VLLM_BENCH', json.dumps(res), flush=True)
