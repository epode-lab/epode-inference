#!/usr/bin/env python3
"""int_mm_micro.py - prefill-size linears (M = 8192 rows): BF16 cuBLAS (after dequantization, the engine's prefill path) vs the
Triton INT8 x INT8 kernel vs cuBLASLt INT8 (torch._int_mm) plus a scaling epilogue; activation quantization included."""
import os, sys
import torch
os.environ.setdefault("EPODE_FP8", "1"); os.environ.setdefault("EPODE_W8_INT8", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epode_infer"))
import modeling_epode as me  # noqa: E402

def ctime(fn, n=10):
    fn(); torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): fn()
    b.record(); torch.cuda.synchronize(); return round(a.elapsed_time(b) * 1000 / n, 1)

M = int(os.environ.get("M", "8192"))
for nm, (N, K) in dict(qkv=(8192, 3072), wo=(3072, 3072), sh13=(3072, 3072), sh2=(3072, 1536), dense13=(18432, 3072), dense2=(3072, 9216)).items():
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02; x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    q, sc = me._fp8_quant(w); wt = q.t()
    xq = torch.empty(M, K, device="cuda", dtype=torch.int8); sx = torch.empty(M, device="cuda")
    def intmm():
        me._k_actq8[(M,)](x, xq, sx, x.stride(0), K=K, KP=me._np2(K), num_warps=8)
        return (torch._int_mm(xq, wt).float() * sx[:, None] * sc[None, :]).to(torch.bfloat16)
    print(nm, "bf16_dq", ctime(lambda: me._lin(x, w, (q, sc))), "triton_a8", ctime(lambda: me._lin_a8i(x, q, sc)),
          "int_mm", ctime(intmm), "int_mm_only", ctime(lambda: torch._int_mm(xq, wt)), flush=True)
