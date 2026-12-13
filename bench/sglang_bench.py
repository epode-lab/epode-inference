#!/usr/bin/env python3
"""sglang_bench.py MODEL TAG OUT_JSON [QUANT] - the same measurement as vllm_bench.py, for a model served by SGLang (offline Engine,
CUDA graphs up to batch 256, radix cache off). QUANT: '' (bf16) or 'fp8'; KV8=1 adds an FP8 KV cache."""
import json
import os
import random
import sys
import time

import sglang as sgl


def main():
    M, TAG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; Q = sys.argv[4] if len(sys.argv) > 4 else ""
    kw = dict(model_path=M, dtype="bfloat16", mem_fraction_static=0.85, context_length=4608, random_seed=0, max_running_requests=256,
              cuda_graph_max_bs_decode=256, disable_radix_cache=True, log_level="error")
    if Q:
        kw["quantization"] = Q
    if os.environ.get("KV8") == "1":
        kw["kv_cache_dtype"] = "fp8_e4m3"
    t0 = time.time(); eng = sgl.Engine(**kw); load = time.time() - t0
    V, R = 100000, random.Random(0)
    P = lambda B, T: [[R.randrange(1000, V) for _ in range(T)] for _ in range(B)]


    def run(ps, n):
        t = time.time()
        eng.generate(input_ids=ps, sampling_params=dict(temperature=0, max_new_tokens=n, min_new_tokens=n, ignore_eos=True))
        return time.time() - t


    run(P(4, 256), 8)
    res = dict(tag=TAG, model=M, quant=Q or "bf16", engine="sglang " + sgl.__version__, load_s=round(load, 1), prefill={}, decode={})
    for B, T in ([] if os.environ.get("NO_PREFILL") else [(8, 1024), (4, 4096)]):
        ps = P(B, T); run(ps, 1); s = min(run(ps, 1) for _ in range(3)); res["prefill"][f"{B}x{T}"] = dict(tok_s=round(B * T / s), sec=round(s, 3))
    DT = int(os.environ.get("DEC_T", "512"))
    for B in [int(b) for b in os.environ.get("DEC_BS", "1,8,32,64,128,256").split(",")]:
        ps = P(B, DT); t1 = min(run(ps, 1) for _ in range(2)); t129 = min(run(ps, 129) for _ in range(2))
        ms = (t129 - t1) / 128 * 1000; res["decode"][f"bs{B}"] = dict(ms_per_step=round(ms, 2), gen_tok_s=round(B * 1000 / ms, 1))
        print("decode", B, res["decode"][f"bs{B}"], flush=True)
    json.dump(res, open(OUT, "w"), indent=1); print("SGL_BENCH", json.dumps(res), flush=True)
    eng.shutdown()


if __name__ == "__main__":            # SGLang starts its scheduler with spawn
    main()
