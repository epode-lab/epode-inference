"""Epode MoE language model for Hugging Face transformers (AutoModelForCausalLM with trust_remote_code).

A faithful port of the training model (keyframe_train_take5_v4.Model + kf12_model.Model12), for evaluation
harnesses (OLMES, lm-eval-harness) and release:
  * tied embedding, input scaled by sqrt(d); final RMSNorm; logits soft-capped: cap * tanh(z / cap)
  * attention: fused [q; gate] and [k; v] projections, per-head RMSNorm on q and k before RoPE, GQA, output gated by
    sigmoid(gate); value residual from layer 1 on: v <- lerp(v, v_layer0, lam)
  * sliding-window (local) layers and global layers: global every `global_every`-th layer and the last layer
  * MoE layers after `n_dense` dense layers: sigmoid router (fp32), top-k selection on score + balancing bias, weights =
    selected scores renormalized; SwiGLU experts (E, 2F, d) / (E, d, F); one shared SwiGLU expert
Module and parameter names match the training checkpoints, so weights load without renaming (emb.base.* -> emb.*).
KV cache: transformers DynamicCache (layer 0's values are the value-residual source for every later layer).
Inference paths (same math and dtypes; switches below; checks: check_fused.py on GPU, check_fused_cpu.py in the interpreter):
  * <= EPODE_MOE_DENSE_MAX tokens per layer: Triton experts that read only the chosen experts (EPODE_MOE_FUSED)
  * more tokens: grouped-GEMM experts (torch._grouped_mm); EPODE_FUSED_PREFILL adds fused q/k norm + RoPE, band-limited
    flash attention and fused norms around them
  * greedy generate (EPODE_FAST_GEN): one CUDA graph per call over static KV buffers; EPODE_FUSED_STEP runs that step as
    Triton kernels (~14 per layer), otherwise as the torch decode step
Deployment configuration (EPODE_DEPLOY=1, sets every switch below unless it is already set; needs vLLM >= 0.34 for the Marlin MoE kernel):
  * routed experts: 4-bit asymmetric, groups of 128 (scale + zero point), vLLM's Marlin MoE kernel (EPODE_MARLIN_EXP=4, MARLIN_ZP=1)
  * attention / shared expert / dense FFN: INT8 with one scale per output row (EPODE_FP8=1 with EPODE_W8_INT8=1; FP8 e4m3 instead of
    INT8 on GPUs whose Triton converts float8, sm_89+); decode through a Triton W8A16 kernel, prefill (> EPODE_PREFILL_DQ rows) through a
    one-off dequantization to bf16 + cuBLAS; bf16 copies moved to the CPU (EPODE_W8_OFFLOAD=1)
  * tied embedding / head: one INT8 copy only (EPODE_W8_HEAD=1, EPODE_EMB8=1)
  * KV cache: INT8 with one scale per (row, KV head, slot) (EPODE_KV8=1); local layers keep a ring of `window` slots (EPODE_KV_RING=1)
  * prompts prefilled in row groups of <= EPODE_PREFILL_TOK tokens; temperature sampling inside the decode CUDA graph (Gumbel-max)
"""
import math
import os
if os.environ.get('EPODE_DEPLOY') == '1':                # the deployment configuration documented above
    for _k, _v in dict(EPODE_FP8='1', EPODE_FP8_PREFILL='1', EPODE_W8_INT8='1', EPODE_W8_OFFLOAD='1', EPODE_W8_HEAD='1', EPODE_EMB8='1',
                       EPODE_KV_RING='1', EPODE_KV8='1', EPODE_MARLIN_EXP='4', EPODE_MARLIN_ZP='1', EPODE_A8I_MIN='64', EPODE_MARLIN_NOSUM='1',
                       EPODE_LIN8M_CFG='{"BM": 64, "BN": 64, "BK": 128, "W": 8, "S": 3}').items():
        os.environ.setdefault(_k, _v)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast


class EpodeConfig(PretrainedConfig):
    model_type = 'epode'

    def __init__(self, vocab_size=65536, d=2048, n_layer=24, n_head=16, n_kv=4, head_dim=128, n_dense=1, dense_ff=6144,
                 n_exp=44, moe_top_k=4, exp_ff=1024, shared_ff=2048, seq=4096, window=1024, global_every=4, rope_theta=1e5,
                 rope_theta_global=0.0, softcap=30.0, bos_token_id=0, eos_token_id=0, pad_token_id=0, **kw):
        self.vocab_size, self.d, self.n_layer, self.n_head, self.n_kv, self.head_dim = vocab_size, d, n_layer, n_head, n_kv, head_dim
        self.n_dense, self.dense_ff, self.n_exp, self.moe_top_k, self.exp_ff, self.shared_ff = n_dense, dense_ff, n_exp, moe_top_k, exp_ff, shared_ff
        self.seq, self.window, self.global_every, self.rope_theta, self.rope_theta_global, self.softcap = seq, window, global_every, rope_theta, rope_theta_global, softcap
        self.hidden_size, self.num_hidden_layers, self.num_attention_heads, self.num_key_value_heads = d, n_layer, n_head, n_kv
        self.max_position_embeddings = seq
        kw.setdefault('tie_word_embeddings', True)
        super().__init__(bos_token_id=bos_token_id, eos_token_id=eos_token_id, pad_token_id=pad_token_id, **kw)


class RMSNorm(nn.Module):
    """RMSNorm computed in fp32 with fp32 epsilon, as in training and evaluation (fp32 residual stream)."""
    def __init__(s, d):
        super().__init__()
        s.weight = nn.Parameter(torch.ones(d))

    def forward(s, x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + torch.finfo(torch.float32).eps) * s.weight.float()


def lin(x, w):
    return F.linear(x.to(w.dtype), w)


def _rope(c, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, c.head_dim, 2, device=device).float() / c.head_dim))
    return inv


def apply_rope(x, pos, inv):                       # x (B, T, H, D), pos (B, T)
    f = pos.float()[..., None] * inv                # (B, T, D/2)
    cos, sin = f.cos()[:, :, None], f.sin()[:, :, None]
    x1, x2 = x.float().chunk(2, -1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.c, hd = c, c.head_dim
        s.wqg = nn.Linear(c.d, 2 * c.n_head * hd, bias=False)
        s.wkv = nn.Linear(c.d, 2 * c.n_kv * hd, bias=False)
        s.wo = nn.Linear(c.n_head * hd, c.d, bias=False)
        s.qn, s.kn = RMSNorm(hd), RMSNorm(hd)
        s.lam = nn.Parameter(torch.tensor(0.5)) if layer > 0 else None
        s.layer = layer

    def forward(s, x, pos, inv, mask, v1, cache):
        c, B, T = s.c, x.size(0), x.size(1)
        if FUSED_PREFILL and x.is_cuda:
            return s._forward_fused(x, pos, inv, mask, v1, cache)
        q, g = lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
        k, v = lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
        k = apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), pos, inv)
        v = v.view(B, T, c.n_kv, -1)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), s.lam.float())
        q, k, v = (t.transpose(1, 2).to(s.wo.weight.dtype) for t in (q, k, v))
        if cache is not None:
            k, v = cache.update(k, v, s.layer)
        G = c.n_head // c.n_kv
        if GQA_FOLD and G > 1:
            # each KV head's G query heads folded into the query axis (B, n_kv, G*T, D): the memory-efficient kernel takes
            # the boolean mask but not enable_gqa, which falls back to the math kernel with K/V copied G times per call
            qf = q.reshape(B, c.n_kv, G * T, c.head_dim)
            mf = mask.repeat(1, 1, G, 1) if mask is not None and mask.size(-2) == T else mask
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qf, k, v, attn_mask=mf).reshape(B, c.n_head, T, c.head_dim)
        else:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):   # cuDNN has no masked kernel on some GPUs (B300)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return lin(y, s.wo.weight).float(), v1

    def _forward_fused(s, x, pos, inv, mask, v1, cache):
        """forward() with _k_prep_seq and either _k_flash (band-limited attention + gate) or SDPA + _k_gate_seq, around the
        same projections and cache update. Returns the output projection in bf16 (Block._forward_fused adds it to the fp32
        residual) and v1 = layer 0's values as (B*T, n_kv, D) bf16."""
        c, B, T = s.c, x.size(0), x.size(1)
        N, HQ, HK, HD = B * T, c.n_head, c.n_kv, c.head_dim
        dt = s.wo.weight.dtype
        qg = _lin(x.to(dt), s.wqg.weight, getattr(s, '_qg8', None)).reshape(N, -1)
        kv = _lin(x.to(dt), s.wkv.weight, getattr(s, '_kv8', None)).reshape(N, -1)
        fa3 = (isinstance(mask, _FlashMask) and mask.km is None and _fa3() is not None
               and (cache is None or cache.get_seq_length(s.layer) == 0))
        if fa3:                                        # FlashAttention-3 varlen layout (B, T, H, HD); cache gets transposed views
            q = torch.empty(B, T, HQ, HD, device=x.device, dtype=dt)
            k = torch.empty(B, T, HK, HD, device=x.device, dtype=dt)
        else:
            q = torch.empty(B, HQ, T, HD, device=x.device, dtype=dt)
            k = torch.empty(B, HK, T, HD, device=x.device, dtype=dt)
        v = torch.empty_like(k)
        first = v1 is None
        if first:
            v1 = torch.empty(N, HK, HD, device=x.device, dtype=dt)
        BT = 32
        _k_prep_seq[(triton.cdiv(N, BT), HQ + 2 * HK)](qg, kv, pos.reshape(-1), inv, s.qn.weight, s.kn.weight,
                                                      s.qn.weight if first else s.lam, v1, q, k, v, N, T, _EPS,
                                                      HQ=HQ, HK=HK, HD=HD, BT=BT, FIRST=first, BTHD=fa3)
        if fa3:
            if cache is not None:
                cache.update(k.transpose(1, 2), v.transpose(1, 2), s.layer)
            cu = torch.arange(0, (B + 1) * T, T, device=x.device, dtype=torch.int32)
            y = _fa3()(q.view(N, HQ, HD), k.view(N, HK, HD), v.view(N, HK, HD), T, cu, T, cu, softmax_scale=HD ** -0.5, causal=True,
                       window_size=[c.window - 1, 0] if not s.is_global else [-1, -1], fa_version=3)
            out = torch.empty(N, HQ * HD, device=x.device, dtype=dt)
            y4 = y.view(B, T, HQ, HD)
            _k_gate_seq[(triton.cdiv(N, BT), HQ)](y4, qg, out, N, T, y4.stride(0), y4.stride(2), y4.stride(1), HQ=HQ, HD=HD, BT=BT)
            return _lin(out.view(B, T, -1), s.wo.weight, getattr(s, '_wo8', None)), v1
        if cache is not None:
            k, v = cache.update(k, v, s.layer)
        G = HQ // HK
        out = torch.empty(N, HQ * HD, device=x.device, dtype=dt)
        if isinstance(mask, _FlashMask):
            S, km = k.size(2), mask.km
            BM = FLASH_CFG['BM']
            _k_flash[(triton.cdiv(T, BM // G), B * HK)](q, k, v, km if km is not None else q, qg, out, T, S, S - T, HD ** -0.5,
                                                        c.window, k.stride(0), k.stride(1), k.stride(2),
                                                        km.stride(0) if km is not None else 0, HQ=HQ, HK=HK, HD=HD, BM=BM, BN=FLASH_CFG['BN'],
                                                        LOCAL=not s.is_global, HAS_KM=km is not None, num_warps=FLASH_CFG['W'], num_stages=FLASH_CFG['S'])
            return _lin(out.view(B, T, -1), s.wo.weight, getattr(s, '_wo8', None)), v1
        if GQA_FOLD and G > 1:
            qf = q.reshape(B, HK, G * T, HD)
            mf = mask.repeat(1, 1, G, 1) if mask is not None and mask.size(-2) == T else mask
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(qf, k, v, attn_mask=mf).reshape(B, HQ, T, HD)
        else:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        _k_gate_seq[(triton.cdiv(N, BT), HQ)](y, qg, out, N, T, y.stride(0), y.stride(1), y.stride(2), HQ=HQ, HD=HD, BT=BT)
        return _lin(out.view(B, T, -1), s.wo.weight, getattr(s, '_wo8', None)), v1

    def static_step(s, x, pos, inv, mask, v1, kb, vb, wpos, Lb):
        """forward() for one new token per sequence with static KV buffers kb, vb (B, n_kv, L, D): the token's K/V go to
        position wpos (a device tensor), attention covers positions < Lb (mask (B, 1, 1, Lb) excludes the rest)."""
        c, B, T = s.c, x.size(0), 1
        q, g = lin(x, s.wqg.weight).split(c.n_head * c.head_dim, -1)
        k, v = lin(x, s.wkv.weight).split(c.n_kv * c.head_dim, -1)
        q = apply_rope(s.qn(q.view(B, T, c.n_head, -1)), pos, inv)
        k = apply_rope(s.kn(k.view(B, T, c.n_kv, -1)), pos, inv)
        v = v.view(B, T, c.n_kv, -1)
        if v1 is None:
            v1 = v
        else:
            v = torch.lerp(v.float(), v1.float(), s.lam.float())
        q, k, v = (t.transpose(1, 2).to(s.wo.weight.dtype) for t in (q, k, v))
        kb.index_copy_(2, wpos, k); vb.index_copy_(2, wpos, v)
        K, V = kb[:, :, :Lb], vb[:, :, :Lb]
        G = c.n_head // c.n_kv
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            if G > 1:
                y = F.scaled_dot_product_attention(q.reshape(B, c.n_kv, G * T, c.head_dim), K, V,
                                                   attn_mask=mask.expand(B, 1, G * T, Lb)).reshape(B, c.n_head, T, c.head_dim)
            else:
                y = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return lin(y, s.wo.weight).float(), v1


class MLP(nn.Module):
    def __init__(s, d, ff):
        super().__init__()
        s.w13 = nn.Linear(d, 2 * ff, bias=False)
        s.w2 = nn.Linear(ff, d, bias=False)

    def forward(s, x):
        a, b = lin(x, s.w13.weight).chunk(2, -1)
        return lin(F.silu(a) * b, s.w2.weight)


# Up to this many (token, expert) pairs per layer the experts run as two batched matmuls over a zero-padded
# (expert, capacity, d) tensor instead of a Python loop of up to 2 x n_exp small GEMMs: generation at batch 64-256 is
# launch-bound in the loop (~0.5 s per decode step on an A40 with all 44 experts in use). Same math and dtypes
# (bf16 GEMM inputs, fp32 combine); results agree with the loop to bf16 rounding (check_moe_bmm). EPODE_MOE_BMM_MAX=0
# turns it off.
MOE_BMM_MAX = int(os.environ.get('EPODE_MOE_BMM_MAX', '16384'))
# Up to this many tokens per layer (decoding: one per sequence) every expert runs on every token and the gate weights
# of unselected experts are zero: fixed shapes and no host sync, so the CPU can queue the next layers while the GPU
# works (the bmm path stops once per layer to size its padded tensor). EPODE_MOE_DENSE_MAX=0 turns it off.
MOE_DENSE_MAX = int(os.environ.get('EPODE_MOE_DENSE_MAX', '256'))
# Greedy generation with CUDA graphs (EpodeForCausalLM.generate): the prompt runs eagerly, then every decode step is
# one graph replay over static KV buffers, instead of ~2,600 kernel launches; with FUSED_STEP (default) the step is the
# Triton decoder and one graph serves the whole call. Falls back to transformers' generate for sampling, beams, CPU,
# right padding or batches above 256. On by default since 2026-11-14 (checked end to end in lm-eval: GSM8K 8-shot CoT
# and HumanEval item by item against the reference runs, reports/fused_moe_7b.md); EPODE_FAST_GEN=0 turns it off.
FAST_GEN = os.environ.get('EPODE_FAST_GEN', '1') != '0'
# Above MOE_DENSE_MAX tokens (prefill, scoring) the routed experts run as two grouped GEMMs (torch._grouped_mm, offsets kept on
# the GPU: no padding, no host sync, any number of pairs) instead of the padded bmm / per-expert loop. Checked against the loop
# on real text (tools/fastmoe/fastmoe_check.py: differences within the loop's own batch-split noise). EPODE_MOE_GROUPED=0 or
# a torch without _grouped_mm falls back to the bmm / loop paths.
MOE_GROUPED = os.environ.get('EPODE_MOE_GROUPED', os.environ.get('KF_MOE_GROUPED', '1')) != '0' and hasattr(torch, '_grouped_mm')
# grouped-query attention without the enable_gqa fallback (see Attn.forward); EPODE_GQA_FOLD=0 restores enable_gqa
GQA_FOLD = os.environ.get('EPODE_GQA_FOLD', '1') != '0'

# ---------------------------------------------------------------------------------------------------------------------
# Triton kernels for small token counts (decoding). Only the 4 chosen experts of each token are read, instead of all 44:
#   route  sigmoid + top-k on score + bias + renormalized weights of the fp32 router logits (cuBLAS, as the torch path)
#   align  (token, expert) pairs grouped by expert, each group padded to BM rows; sizes stay on the GPU (no host sync)
#   up     gathered rows x W13[e] for both halves, SwiGLU in the epilogue    down   rows x W2[e]
#   combine  sum_j w_j * out_j + shared expert (+ residual and the next RMSNorm in the decoder)
# Same dtypes as the torch paths (bf16 GEMM inputs, fp32 accumulate, bf16 GEMM outputs, fp32 router / norms / residual).
# EPODE_MOE_FUSED=0 restores the dense small-batch path. The decoder (EPODE_FUSED_STEP, used by FAST_GEN) adds fused RMSNorm,
# q/k norm + RoPE + value residual + KV write, and a split-KV decode attention with the sigmoid output gate: about 14 kernels
# per layer instead of ~100, one CUDA graph per generate call. EPODE_FUSED_STEP=0 restores the torch decode step.
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except Exception:                                   # no Triton: the torch paths are used
    triton = None
MOE_FUSED = os.environ.get('EPODE_MOE_FUSED', '1') != '0' and triton is not None
FUSED_STEP = os.environ.get('EPODE_FUSED_STEP', '1') != '0' and triton is not None
# forward() (prefill, scoring): q/k norm + RoPE + value residual in one kernel, fused RMSNorm + residual, MoE combine by
# gather (no fp32 copies or atomic scatter), one-pass logit softcap, instead of ~40 fp32 elementwise passes per layer. On by
# default since 2026-11-14 (argmax agreement and ARC / PIQA / WinoGrande / OBQA item by item within noise,
# reports/fused_moe_7b.md); EPODE_FUSED_PREFILL=0 restores the torch forward.
FUSED_PREFILL = os.environ.get('EPODE_FUSED_PREFILL', '1') != '0' and triton is not None
# with FUSED_PREFILL: routed experts above MOE_DENSE_MAX tokens as Triton grouped GEMMs (_moe_grouped_triton) instead of
# torch._grouped_mm (one CUTLASS GEMM per expert on sm_120, separate gather and SwiGLU); EPODE_MOE_TGROUPED=0 keeps _grouped_mm
MOE_TGROUPED = os.environ.get('EPODE_MOE_TGROUPED', '1') != '0'
# with FUSED_PREFILL: causal / sliding-window / padding attention as one Triton flash kernel that reads only the key blocks
# inside each query block's band (masked SDPA computes all T x T scores), gate fused; EPODE_FUSED_ATTN=0 keeps SDPA
FUSED_ATTN = os.environ.get('EPODE_FUSED_ATTN', '1') != '0'
# decoder: the shared expert on a second stream inside the CUDA graph, overlapping routing and the routed experts
# (same kernels, same results); EPODE_DECODE_STREAMS=0 keeps one stream
DECODE_STREAMS = os.environ.get('EPODE_DECODE_STREAMS', '1') != '0'
# FP8 weights (opt-in, changes the numerics beyond kernel noise; quality report needed): every projection, the shared and
# routed experts and the dense MLPs read a float8 e4m3 copy with per-output-row scales (W8A16: dequantized to bf16 in the
# kernel, activations / accumulation / rounding as in bf16). The embedding / head and the fp32 router stay unchanged.
# EPODE_FP8=1 turns it on for the fused paths (decoder and FUSED_PREFILL); the bf16 weights stay for the other paths.
FP8 = os.environ.get('EPODE_FP8', '0') == '1' and triton is not None
# with FP8: large GEMMs (prefill, scoring: more than 64 rows) keep the bf16 weights by default, because W8A16 dequant in a
# compute-bound GEMM is slower than cuBLAS bf16 (bench_speed 2026-11-14: prefill 83k FP8 vs 94k bf16, decode b1 550 vs 381);
# EPODE_FP8_PREFILL=1 uses the FP8 copy there too
FP8_PREFILL = os.environ.get('EPODE_FP8_PREFILL', '0') == '1'
FUSED_MAX_B = 256                                    # decoder batches up to this size (align sorts <= 1024 pairs in one program)
_EPS = torch.finfo(torch.float32).eps
_INTERP = os.environ.get('TRITON_INTERPRET') == '1'   # CPU interpreter (check_fused_cpu.py): fp32 dots

if triton is not None:
    # accurate libdevice expf / cosf / sinf / rsqrtf, the functions torch's CUDA kernels call; the CPU interpreter
    # (TRITON_INTERPRET=1, check_fused_cpu.py) has no libdevice
    _math = tl if _INTERP else libdevice
    _IC = tl.constexpr(_INTERP)           # jit code may only read constexpr globals

    @triton.jit
    def _dot(a, b, acc):                  # the interpreter's bf16 tl.dot is broken: exact fp32 products there
        if _IC:
            return tl.dot(a.to(tl.float32), b.to(tl.float32), acc)
        return tl.dot(a, b, acc)

    @triton.jit
    def _exp(x):
        return _math.exp(x)

    @triton.jit
    def _rsqrt(x):
        return _math.rsqrt(x)

    @triton.jit
    def _cos(x):
        return _math.cos(x)

    @triton.jit
    def _sin(x):
        return _math.sin(x)

    @triton.jit
    def _tanh(x):
        return _math.tanh(x)

    @triton.jit
    def _k_softcap(Z, OUT, cap, N, BLOCK: tl.constexpr):
        # logits: cap * tanh(float(z) / cap), as EpodeForCausalLM.forward (one pass instead of four over the fp32 logits)
        o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = o < N
        z = tl.load(Z + o, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + o, cap * _tanh(z / cap), mask=m)

    @triton.jit
    def _q8row(h, Q8, QS, row, D: tl.constexpr, o, m):
        # INT8 copy of the bf16-rounded row h for the INT8-activation GEMMs: QS[row] = absmax / 127, Q8 = round(h / QS)
        hb = tl.where(m, h.to(tl.bfloat16).to(tl.float32), 0.0)
        a = tl.maximum(tl.max(tl.abs(hb), 0), 1e-12) / 127.0
        tl.store(QS + row, a)
        q = hb / a
        q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)
        tl.store(Q8 + row * D + o, q.to(tl.int8), mask=m)

    @triton.jit
    def _k_rms(X, A, W, XO, H32, H16, eps, D: tl.constexpr, HAS_A: tl.constexpr, OUT32: tl.constexpr, OUT16: tl.constexpr,
               DP: tl.constexpr, Q8=None, QS=None, Q8OUT: tl.constexpr = False):
        # x (+= a) ; h = x * rsqrt(mean(x^2) + eps) * w   (RMSNorm.forward; h in fp32 and/or bf16 = lin()'s cast)
        r = tl.program_id(0).to(tl.int64) * D
        o = tl.arange(0, DP)                     # DP = next power of two >= D, lanes >= D masked: same sums for any D
        m = o < D
        x = tl.load(X + r + o, mask=m, other=0.0)
        if HAS_A:
            x = x + tl.load(A + r + o, mask=m, other=0.0).to(tl.float32)
            tl.store(XO + r + o, x, mask=m)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
        if OUT32:
            tl.store(H32 + r + o, h, mask=m)
        if OUT16:
            tl.store(H16 + r + o, h.to(tl.bfloat16), mask=m)
        if Q8OUT:
            _q8row(h, Q8, QS, tl.program_id(0).to(tl.int64), D, o, m)

    @triton.jit
    def _k_embed_rms(TOK, EMB, W, XO, H16, scale, eps, D: tl.constexpr, DP: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, DP)
        m = o < D
        x = tl.load(EMB + tl.load(TOK + b).to(tl.int64) * D + o, mask=m, other=0.0).to(tl.float32) * scale
        tl.store(XO + b * D + o, x, mask=m)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
        tl.store(H16 + b * D + o, h.to(tl.bfloat16), mask=m)
        if Q8OUT:
            _q8row(h, Q8, QS, b, D, o, m)

    @triton.jit
    def _k_dq8(WQ, S, Y, NK, K: tl.constexpr, BLOCK: tl.constexpr):
        # Y (N, K) bf16 = bf16(WQ * S[row]) over flat blocks
        o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = o < NK
        y = tl.load(WQ + o, mask=m, other=0.0).to(tl.float32) * tl.load(S + o // K, mask=m, other=0.0)
        tl.store(Y + o, y.to(tl.bfloat16), mask=m)

    @triton.jit
    def _k_embed_rms8(TOK, EQ, ES, W, XO, H16, scale, eps, D: tl.constexpr, DP: tl.constexpr, Q8=None, QS=None, Q8OUT: tl.constexpr = False):
        # _k_embed_rms with the INT8 table: x = EQ[tok] * ES[tok] * scale
        b = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, DP)
        m = o < D
        t = tl.load(TOK + b).to(tl.int64)
        x = tl.load(EQ + t * D + o, mask=m, other=0.0).to(tl.float32) * tl.load(ES + t) * scale
        tl.store(XO + b * D + o, x, mask=m)
        h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
        tl.store(H16 + b * D + o, h.to(tl.bfloat16), mask=m)

    @triton.jit
    def _k_route(LOGIT, BIAS, IDX, WT, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr, KP: tl.constexpr):
        # saga_expand20b patch: KP = next power of two >= K (tl.arange needs a power of two); K=4 -> KP=4, unchanged
        # router logits (T, E) fp32 from the same F.linear call as MoE.forward; scores = sigmoid; top-K of scores + bias;
        # weights = chosen scores / their sum
        t = tl.program_id(0).to(tl.int64)
        oe = tl.arange(0, EP)
        me = oe < E
        acc = tl.load(LOGIT + t * E + oe, mask=me, other=0.0)
        s = 1.0 / (1.0 + _exp(-acc))
        sel = tl.where(me, s + tl.load(BIAS + oe, mask=me, other=0.0), float('-inf'))
        ok = tl.arange(0, KP)
        ids = tl.zeros([KP], dtype=tl.int32)
        ws = tl.zeros([KP], dtype=tl.float32)
        for j in tl.static_range(K):
            mx = tl.max(sel, 0)
            i = tl.min(tl.where(sel == mx, oe, EP), 0)
            ids = tl.where(ok == j, i, ids)
            ws = tl.where(ok == j, tl.sum(tl.where(oe == i, s, 0.0), 0), ws)
            sel = tl.where(oe == i, float('-inf'), sel)
        tl.store(IDX + t * K + ok, ids, mask=ok < K)
        tl.store(WT + t * K + ok, ws / tl.sum(ws, 0), mask=ok < K)

    @triton.jit
    def _k_align(IDX, SORTED, BEXP, NB, SCR, P, E: tl.constexpr, EP: tl.constexpr, PB: tl.constexpr, BM: tl.constexpr,
                 MAXB: tl.constexpr, MAXBP: tl.constexpr, FB: tl.constexpr):
        # pairs p = t*K + j grouped by expert (stable), each expert's rows padded to a multiple of BM with the sentinel P;
        # BEXP[b] = expert of row block b (-1 past the last block), NB = number of blocks. One program, sizes on the GPU.
        op = tl.arange(0, PB)
        mp = op < P
        e = tl.load(IDX + op, mask=mp, other=EP - 1)              # padding lanes land in the spare bin EP-1 (E < EP)
        oe = tl.arange(0, EP)
        cnt = tl.where(oe < E, tl.histogram(e, EP), 0)
        pad = (cnt + BM - 1) // BM * BM
        end_pad = tl.cumsum(pad, 0)
        end_c = tl.cumsum(cnt, 0)
        tl.store(SCR + oe, (end_pad - pad) - (end_c - cnt))        # padded start - unpadded start, per expert
        nblk = tl.sum(pad, 0) // BM
        tl.store(NB, nblk)
        ob = tl.arange(0, MAXBP)
        be = tl.sum((end_pad[None, :] <= (ob * BM)[:, None]).to(tl.int32), 1)
        tl.store(BEXP + ob, tl.where(ob < nblk, be, -1), mask=ob < MAXB)
        for s0 in tl.static_range(0, MAXB * BM, FB):
            os_ = s0 + tl.arange(0, FB)
            tl.store(SORTED + os_, tl.full([FB], 0, tl.int32) + P, mask=os_ < MAXB * BM)
        ks = tl.sort(tl.where(mp, e * PB + op, EP * PB + op))   # by expert, then pair index; padding lanes last
        tl.debug_barrier()
        es = ks // PB
        off = tl.load(SCR + es, mask=mp, other=0)
        tl.store(SORTED + op + off, ks % PB, mask=mp)

    @triton.jit
    def _k_moe_up(X, W13, SORTED, BEXP, NB, ACT, P, sx, S13, D: tl.constexpr, F: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, X32: tl.constexpr, W8: tl.constexpr):
        # ACT[p] = bf16(silu(bf16(x W1^T)) * bf16(x W3^T)) for the rows of one expert block, BN columns of each half.
        # W8: W13 is float8 e4m3 with one fp32 scale per output row in S13 (E, 2F); exact bf16 dequant, scale after the dot
        NT: tl.constexpr = F // BN
        pid = tl.program_id(0)
        b = pid // NT
        n = pid % NT
        if b < tl.load(NB):
            e = tl.load(BEXP + b).to(tl.int64)
            pair = tl.load(SORTED + b * BM + tl.arange(0, BM))
            mrow = pair < P
            tok = (pair // K).to(tl.int64)
            on = n * BN + tl.arange(0, BN)
            ok = tl.arange(0, BK)
            xp = X + tok[:, None] * sx + ok[None, :]
            wg = W13 + e * (2 * F * D) + on[None, :] * D + ok[:, None]
            ag = tl.zeros([BM, BN], dtype=tl.float32)
            au = tl.zeros([BM, BN], dtype=tl.float32)
            for k0 in range(0, D, BK):
                a = tl.load(xp, mask=mrow[:, None], other=0.0)
                if X32:
                    a = a.to(tl.bfloat16)
                if W8:
                    ag = _dot(a, tl.load(wg).to(tl.bfloat16), ag)
                    au = _dot(a, tl.load(wg + F * D).to(tl.bfloat16), au)
                else:
                    ag = _dot(a, tl.load(wg), ag)
                    au = _dot(a, tl.load(wg + F * D), au)
                xp += BK
                wg += BK
            if W8:
                ag = ag * tl.load(S13 + e * (2 * F) + on)[None, :]
                au = au * tl.load(S13 + e * (2 * F) + F + on)[None, :]
            g = ag.to(tl.bfloat16).to(tl.float32)
            u = au.to(tl.bfloat16).to(tl.float32)
            act = (g / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32) * u
            tl.store(ACT + pair.to(tl.int64)[:, None] * F + on[None, :], act.to(tl.bfloat16), mask=mrow[:, None])

    @triton.jit
    def _k_moe_down(ACT, W2, SORTED, BEXP, NB, OUT, P, S2, D: tl.constexpr, F: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, W8: tl.constexpr):
        # OUT[p] = bf16(ACT[p] W2[e]^T) for the rows of one expert block, BN output columns
        NT: tl.constexpr = D // BN
        pid = tl.program_id(0)
        b = pid // NT
        n = pid % NT
        if b < tl.load(NB):
            e = tl.load(BEXP + b).to(tl.int64)
            pair = tl.load(SORTED + b * BM + tl.arange(0, BM))
            mrow = pair < P
            pr = pair.to(tl.int64)
            on = n * BN + tl.arange(0, BN)
            ok = tl.arange(0, BK)
            ap = ACT + pr[:, None] * F + ok[None, :]
            wp = W2 + e * (D * F) + on[None, :] * F + ok[:, None]
            acc = tl.zeros([BM, BN], dtype=tl.float32)
            for k0 in range(0, F, BK):
                if W8:
                    acc = _dot(tl.load(ap, mask=mrow[:, None], other=0.0), tl.load(wp).to(tl.bfloat16), acc)
                else:
                    acc = _dot(tl.load(ap, mask=mrow[:, None], other=0.0), tl.load(wp), acc)
                ap += BK
                wp += BK
            if W8:
                acc = acc * tl.load(S2 + e * D + on)[None, :]
            tl.store(OUT + pr[:, None] * D + on[None, :], acc.to(tl.bfloat16), mask=mrow[:, None])

    @triton.jit
    def _k_lin8(X, WQ, S, Y, M, N, sx, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Y (M, N) = bf16(X @ (WQ * S)^T): X bf16 (M, K) rows sx apart, WQ float8 e4m3 (N, K), S fp32 (N,) per output row;
        # the dequant is exact in bf16, the scale is applied to the fp32 accumulator (as F.linear with the dequantized weight)
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        mm = om < M
        mn = on < N
        xp = X + om.to(tl.int64)[:, None] * sx + ok[None, :]
        wp = WQ + on.to(tl.int64)[None, :] * K + ok[:, None]
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for k0 in range(0, K, BK):
            acc = _dot(tl.load(xp, mask=mm[:, None], other=0.0), tl.load(wp, mask=mn[None, :], other=0.0).to(tl.bfloat16), acc)
            xp += BK
            wp += BK
        acc = acc * tl.load(S + on, mask=mn, other=0.0)[None, :]
        tl.store(Y + om.to(tl.int64)[:, None] * N + on[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _k_actq8(X, XQ, SX, sx, K: tl.constexpr, KP: tl.constexpr):
        # per-row INT8 activations for the INT8 x INT8 path: SX[r] = absmax(X[r]) / 127, XQ[r] = round(X[r] / SX[r])
        r = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, KP)
        m = o < K
        x = tl.load(X + r * sx + o, mask=m, other=0.0).to(tl.float32)
        a = tl.maximum(tl.max(tl.abs(x), 0), 1e-12) / 127.0
        tl.store(SX + r, a)
        q = x / a
        q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)      # round half away from zero
        tl.store(XQ + r * K + o, q.to(tl.int8), mask=m)

    @triton.jit
    def _k_lin8a8(XQ, SX, WQ, S, Y, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # Y (M, N) = bf16((XQ @ WQ^T) * SX[row] * S[col]): INT8 activations and weights on the INT8 tensor cores, exact int32 sums
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        om = pm * BM + tl.arange(0, BM)
        on = pn * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        mm = om < M
        mn = on < N
        xp = XQ + om.to(tl.int64)[:, None] * K + ok[None, :]
        wp = WQ + on.to(tl.int64)[None, :] * K + ok[:, None]
        acc = tl.zeros([BM, BN], dtype=tl.int32)
        for k0 in range(0, K, BK):
            acc = tl.dot(tl.load(xp, mask=mm[:, None], other=0), tl.load(wp, mask=mn[None, :], other=0), acc)
            xp += BK
            wp += BK
        y = acc.to(tl.float32) * tl.load(SX + om, mask=mm, other=0.0)[:, None] * tl.load(S + on, mask=mn, other=0.0)[None, :]
        tl.store(Y + om.to(tl.int64)[:, None] * N + on[None, :], y.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])

    @triton.jit
    def _k_actq(X, XQ, SX, sx, K: tl.constexpr, KP: tl.constexpr):
        # per-row FP8 e4m3 activations for the W8A8 path: SX[r] = absmax(X[r]) / 448, XQ[r] = X[r] / SX[r]
        r = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, KP)
        m = o < K
        x = tl.load(X + r * sx + o, mask=m, other=0.0).to(tl.float32)
        a = tl.maximum(tl.max(tl.abs(x), 0), 1e-12) / 448.0
        tl.store(SX + r, a)
        tl.store(XQ + r * K + o, (x / a).to(tl.float8e4nv), mask=m)

    @triton.jit
    def _k_combine(OUT, WT, SH, X, W, XO, H16, Y, INV, eps, D: tl.constexpr, K: tl.constexpr, RESID: tl.constexpr,
                   HAS_INV: tl.constexpr, DP: tl.constexpr, Q8=None, QS=None, Q8OUT: tl.constexpr = False):
        # y = sum_j w_j * out_j + shared ; decoder: x += y and h16 = RMSNorm_next(x) ; else Y = y. With HAS_INV the rows of
        # OUT are in expert order and INV[t*K + j] is the row of pair (t, j) (prefill: grouped GEMM output, no scatter)
        t = tl.program_id(0).to(tl.int64)
        o = tl.arange(0, DP)
        m = o < D
        y = tl.zeros([DP], dtype=tl.float32)
        for j in tl.static_range(K):
            if HAS_INV:
                row = tl.load(INV + t * K + j).to(tl.int64)
            else:
                row = t * K + j
            y += tl.load(WT + t * K + j) * tl.load(OUT + row * D + o, mask=m, other=0.0).to(tl.float32)
        y = y + tl.load(SH + t * D + o, mask=m, other=0.0).to(tl.float32)
        if RESID:
            x = tl.load(X + t * D + o, mask=m, other=0.0) + y
            tl.store(XO + t * D + o, x, mask=m)
            h = x * _rsqrt(tl.sum(x * x, 0) * (1.0 / D) + eps) * tl.load(W + o, mask=m, other=0.0)
            tl.store(H16 + t * D + o, h.to(tl.bfloat16), mask=m)
            if Q8OUT:
                _q8row(h, Q8, QS, t, D, o, m)
        else:
            tl.store(Y + t * D + o, y, mask=m)

    @triton.jit
    def _k_silu_mul(Y, ACT, F: tl.constexpr, BF: tl.constexpr):
        # MLP: a, b = Y.chunk(2) ; bf16(silu(a)) * b, rounded like F.silu(a) * b in bf16
        t = tl.program_id(0).to(tl.int64)
        o = tl.program_id(1) * BF + tl.arange(0, BF)
        m = o < F
        a = tl.load(Y + t * (2 * F) + o, mask=m, other=0.0).to(tl.float32)
        b = tl.load(Y + t * (2 * F) + F + o, mask=m, other=0.0).to(tl.float32)
        s = (a / (1.0 + _exp(-a))).to(tl.bfloat16).to(tl.float32)
        tl.store(ACT + t * F + o, (s * b).to(tl.bfloat16), mask=m)

    @triton.jit
    def _k_prep(QKV, QW, KW, POS, INV, LAM, V1, Q, KC, VC, WPOS, s_cb, s_ch, eps, s_w, KS, VS, s_sb, s_sh,
                HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, FIRST: tl.constexpr, RW: tl.constexpr = 0, KV8: tl.constexpr = False):
        # one new token per sequence: per-head RMSNorm + RoPE of q (-> Q) and k (-> KC[wpos]); value residual lerp of v
        # with layer 0's v (-> VC[wpos]; layer 0 stores its v in V1). QKV rows: [q | gate | k | v]
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        H2: tl.constexpr = HD // 2
        row = QKV + b * (2 * HQ * HD + 2 * HK * HD)
        wp = tl.load(WPOS + b * s_w).to(tl.int64)            # s_w = 0: one write slot for all rows (generate); 1: per row
        if RW > 0:
            wp = wp % RW                                     # ring KV buffer (local layers, EPODE_KV_RING)
        if h < HQ + HK:
            o = tl.arange(0, H2)
            if h < HQ:
                base = row + h * HD
                w1 = tl.load(QW + o)
                w2 = tl.load(QW + H2 + o)
            else:
                base = row + 2 * HQ * HD + (h - HQ) * HD
                w1 = tl.load(KW + o)
                w2 = tl.load(KW + H2 + o)
            x1 = tl.load(base + o).to(tl.float32)
            x2 = tl.load(base + H2 + o).to(tl.float32)
            r = _rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) * (1.0 / HD) + eps)
            x1 = x1 * r * w1
            x2 = x2 * r * w2
            f = tl.load(POS + b).to(tl.float32) * tl.load(INV + o)
            cs = _cos(f)
            sn = _sin(f)
            y1 = (x1 * cs - x2 * sn).to(tl.bfloat16)
            y2 = (x1 * sn + x2 * cs).to(tl.bfloat16)
            if h < HQ:
                dst = Q + (b * HQ + h) * HD
                tl.store(dst + o, y1)
                tl.store(dst + H2 + o, y2)
            elif KV8:
                f1 = y1.to(tl.float32)
                f2 = y2.to(tl.float32)
                scl = tl.maximum(tl.maximum(tl.max(tl.abs(f1), 0), tl.max(tl.abs(f2), 0)) / 127.0, 1e-12)
                dk8 = KC + b * s_cb + (h - HQ) * s_ch + wp * HD
                tl.store(dk8 + o, (f1 / scl + tl.where(f1 >= 0, 0.5, -0.5)).to(tl.int32).to(tl.int8))
                tl.store(dk8 + H2 + o, (f2 / scl + tl.where(f2 >= 0, 0.5, -0.5)).to(tl.int32).to(tl.int8))
                tl.store(KS + b * s_sb + (h - HQ) * s_sh + wp, scl)
            else:
                dst = KC + b * s_cb + (h - HQ) * s_ch + wp * HD
                tl.store(dst + o, y1)
                tl.store(dst + H2 + o, y2)
        else:
            hv = h - HQ - HK
            od = tl.arange(0, HD)
            v = tl.load(row + 2 * HQ * HD + HK * HD + hv * HD + od)
            if FIRST:
                tl.store(V1 + (b * HK + hv) * HD + od, v)
            else:
                lam = tl.load(LAM)
                vf = v.to(tl.float32)
                v1 = tl.load(V1 + (b * HK + hv) * HD + od).to(tl.float32)
                v = tl.where(tl.abs(lam) < 0.5, vf + lam * (v1 - vf), v1 - (v1 - vf) * (1.0 - lam)).to(tl.bfloat16)   # torch.lerp
            if KV8:
                vf2 = v.to(tl.float32)
                scl = tl.maximum(tl.max(tl.abs(vf2), 0) / 127.0, 1e-12)
                tl.store(VC + b * s_cb + hv * s_ch + wp * HD + od, (vf2 / scl + tl.where(vf2 >= 0, 0.5, -0.5)).to(tl.int32).to(tl.int8))
                tl.store(VS + b * s_sb + hv * s_sh + wp, scl)
            else:
                tl.store(VC + b * s_cb + hv * s_ch + wp * HD + od, v)

    @triton.jit
    def _k_attn(Q, KC, VC, PAD, WPOS, OP, MP, LP, s_cb, s_ch, scale, window, s_w, KS, VS, s_sb, s_sh,
                HK: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, HD: tl.constexpr, BN: tl.constexpr, NS: tl.constexpr,
                LOCAL: tl.constexpr, RW: tl.constexpr = 0, KV8: tl.constexpr = False):
        # decode attention of the G query heads of KV head hk over cache slots [lo, wpos]: lo = left padding, and for local
        # layers wpos - window + 1. Split sp of NS covers a contiguous part; partial (acc, max, sum) go to OP/MP/LP.
        b = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1)
        sp = tl.program_id(2)
        wp = tl.load(WPOS + b * s_w).to(tl.int32)
        lo = tl.load(PAD + b).to(tl.int32)
        if LOCAL:
            lo = tl.maximum(lo, wp - window + 1)
        hi = wp + 1
        per = tl.cdiv(tl.cdiv(hi - lo, NS), BN) * BN
        s_lo = lo + sp * per
        s_hi = tl.minimum(hi, s_lo + per)
        og = tl.arange(0, GP)
        od = tl.arange(0, HD)
        mg = og < G
        q = tl.load(Q + (b * (HK * G) + hk * G + og[:, None]) * HD + od[None, :], mask=mg[:, None], other=0.0)
        m_i = tl.full([GP], float('-inf'), dtype=tl.float32)
        l_i = tl.zeros([GP], dtype=tl.float32)
        acc = tl.zeros([GP, HD], dtype=tl.float32)
        kb = KC + b * s_cb + hk * s_ch
        vb = VC + b * s_cb + hk * s_ch
        on = tl.arange(0, BN)
        for start in range(s_lo, s_hi, BN):
            kp = start + on
            mk = kp < s_hi
            ph = kp % RW if RW > 0 else kp
            if KV8:
                k = tl.load(kb + ph[:, None].to(tl.int64) * HD + od[None, :], mask=mk[:, None], other=0).to(tl.bfloat16)
                ksc = tl.load(KS + b * s_sb + hk * s_sh + ph, mask=mk, other=0.0)
                sc = tl.where(mk[None, :], _dot(q, tl.trans(k), tl.zeros([GP, BN], dtype=tl.float32)) * (ksc * scale)[None, :], float('-inf'))
            else:
                k = tl.load(kb + ph[:, None].to(tl.int64) * HD + od[None, :], mask=mk[:, None], other=0.0)
                sc = tl.where(mk[None, :], _dot(q, tl.trans(k), tl.zeros([GP, BN], dtype=tl.float32)) * scale, float('-inf'))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            p = tl.exp(sc - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, 1)
            if KV8:
                v = tl.load(vb + ph[:, None].to(tl.int64) * HD + od[None, :], mask=mk[:, None], other=0).to(tl.bfloat16)
                vsc = tl.load(VS + b * s_sb + hk * s_sh + ph, mask=mk, other=0.0)
                acc = _dot((p * vsc[None, :]).to(tl.bfloat16), v, acc * alpha[:, None])
            else:
                v = tl.load(vb + ph[:, None].to(tl.int64) * HD + od[None, :], mask=mk[:, None], other=0.0)
                acc = _dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
            m_i = m_new
        oi = ((b * HK + hk) * G + og) * NS + sp
        tl.store(OP + oi[:, None] * HD + od[None, :], acc, mask=mg[:, None])
        tl.store(MP + oi, m_i, mask=mg)
        tl.store(LP + oi, l_i, mask=mg)

    @triton.jit
    def _k_attn_out_q8(OP, MP, LP, QKV, Y, Q8, QS, HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, NS: tl.constexpr,
                       HQP: tl.constexpr):
        # _k_attn_out for a whole row (all query heads of one sequence) that also writes the row's INT8 copy for the INT8 GEMM of wo
        b = tl.program_id(0).to(tl.int64)
        oh = tl.arange(0, HQP)
        mh = oh < HQ
        od = tl.arange(0, HD)
        base = (b * HQ + oh) * NS
        mx = tl.full([HQP], float('-inf'), dtype=tl.float32)
        for sp in tl.static_range(NS):
            mx = tl.maximum(mx, tl.load(MP + base + sp, mask=mh, other=float('-inf')))
        den = tl.zeros([HQP], dtype=tl.float32)
        acc = tl.zeros([HQP, HD], dtype=tl.float32)
        for sp in tl.static_range(NS):
            m_s = tl.load(MP + base + sp, mask=mh, other=float('-inf'))
            w = tl.where(m_s > float('-inf'), tl.exp(m_s - mx), 0.0)
            den += w * tl.load(LP + base + sp, mask=mh, other=0.0)
            acc += w[:, None] * tl.load(OP + (base + sp)[:, None] * HD + od[None, :], mask=mh[:, None], other=0.0)
        o = acc / tl.where(mh, den, 1.0)[:, None]
        g = tl.load(QKV + b * (2 * HQ * HD + 2 * HK * HD) + HQ * HD + oh[:, None] * HD + od[None, :], mask=mh[:, None], other=0.0).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        y = (o.to(tl.bfloat16).to(tl.float32) * sg).to(tl.bfloat16)
        tl.store(Y + b * (HQ * HD) + oh[:, None] * HD + od[None, :], y, mask=mh[:, None])
        yf = tl.where(mh[:, None], y.to(tl.float32), 0.0)
        a = tl.maximum(tl.max(tl.max(tl.abs(yf), 1), 0), 1e-12) / 127.0
        tl.store(QS + b, a)
        q = yf / a
        q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)
        tl.store(Q8 + b * (HQ * HD) + oh[:, None] * HD + od[None, :], q.to(tl.int8), mask=mh[:, None])

    @triton.jit
    def _k_silu_mul_q8(Y, ACT, Q8, QS, F: tl.constexpr, BF: tl.constexpr):
        # _k_silu_mul for a whole row, plus the row's INT8 copy (absmax / 127) for the INT8 GEMM of w2; two passes over F
        t = tl.program_id(0).to(tl.int64)
        amax = tl.zeros([BF], dtype=tl.float32)
        for f0 in range(0, F, BF):
            o = f0 + tl.arange(0, BF)
            m = o < F
            av = tl.load(Y + t * (2 * F) + o, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(Y + t * (2 * F) + F + o, mask=m, other=0.0).to(tl.float32)
            sv = (av / (1.0 + _exp(-av))).to(tl.bfloat16).to(tl.float32)
            r = (sv * bv).to(tl.bfloat16)
            tl.store(ACT + t * F + o, r, mask=m)
            amax = tl.maximum(amax, tl.where(m, tl.abs(r.to(tl.float32)), 0.0))
        a = tl.maximum(tl.max(amax, 0), 1e-12) / 127.0
        tl.store(QS + t, a)
        for f0 in range(0, F, BF):
            o = f0 + tl.arange(0, BF)
            m = o < F
            av = tl.load(Y + t * (2 * F) + o, mask=m, other=0.0).to(tl.float32)
            bv = tl.load(Y + t * (2 * F) + F + o, mask=m, other=0.0).to(tl.float32)
            sv = (av / (1.0 + _exp(-av))).to(tl.bfloat16).to(tl.float32)
            q = (sv * bv).to(tl.bfloat16).to(tl.float32) / a
            q = tl.where(q >= 0, q + 0.5, q - 0.5).to(tl.int32)
            tl.store(Q8 + t * F + o, q.to(tl.int8), mask=m)

    @triton.jit
    def _k_attn_out(OP, MP, LP, QKV, Y, HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, NS: tl.constexpr,
                    NSP: tl.constexpr):
        # merge the NS splits of one (sequence, query head); y = bf16(attn) * bf16(sigmoid(gate)), as Attn.forward
        b = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        os_ = tl.arange(0, NSP)
        ms_ = os_ < NS
        od = tl.arange(0, HD)
        base = (b * HQ + h) * NS
        m = tl.load(MP + base + os_, mask=ms_, other=float('-inf'))
        lsum = tl.load(LP + base + os_, mask=ms_, other=0.0)
        mx = tl.max(m, 0)
        w = tl.where(m > float('-inf'), tl.exp(m - mx), 0.0)
        acc = tl.load(OP + (base + os_)[:, None] * HD + od[None, :], mask=ms_[:, None], other=0.0)
        o = tl.sum(acc * w[:, None], 0) / tl.sum(w * lsum, 0)
        g = tl.load(QKV + b * (2 * HQ * HD + 2 * HK * HD) + HQ * HD + h * HD + od).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + (b * HQ + h) * HD + od, (o.to(tl.bfloat16).to(tl.float32) * sg).to(tl.bfloat16))

    @triton.jit
    def _k_prep_seq(QG, KV, POS, INV, QW, KW, LAM, V1, Q, K, V, N, T, eps,
                    HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, BT: tl.constexpr, FIRST: tl.constexpr,
                    BTHD: tl.constexpr = False):
        # forward(): rows n = b*T + t of QG (N, 2*HQ*HD) = [q | gate] and KV (N, 2*HK*HD) = [k | v]. Per-head RMSNorm + RoPE of
        # q and k, value residual of v (layer 0 stores its v in V1 (N, HK, HD)); outputs in SDPA layout Q (B, HQ, T, HD),
        # K, V (B, HK, T, HD), or with BTHD the varlen layout (B, T, H, HD) of FlashAttention. Same arithmetic as _k_prep.
        pid = tl.program_id(0)
        h = tl.program_id(1)
        H2: tl.constexpr = HD // 2
        n = (pid * BT + tl.arange(0, BT)).to(tl.int64)
        mn = n < N
        b = n // T
        t = n % T
        if h < HQ + HK:
            o = tl.arange(0, H2)
            if h < HQ:
                src = QG + n[:, None] * (2 * HQ * HD) + h * HD
                w1 = tl.load(QW + o)
                w2 = tl.load(QW + H2 + o)
                dst = Q + ((n * HQ + h) if BTHD else ((b * HQ + h) * T + t))[:, None] * HD
            else:
                src = KV + n[:, None] * (2 * HK * HD) + (h - HQ) * HD
                w1 = tl.load(KW + o)
                w2 = tl.load(KW + H2 + o)
                dst = K + ((n * HK + (h - HQ)) if BTHD else ((b * HK + (h - HQ)) * T + t))[:, None] * HD
            x1 = tl.load(src + o[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(src + H2 + o[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
            r = _rsqrt((tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) * (1.0 / HD) + eps)
            x1 = x1 * r[:, None] * w1[None, :]
            x2 = x2 * r[:, None] * w2[None, :]
            f = tl.load(POS + n, mask=mn, other=0).to(tl.float32)[:, None] * tl.load(INV + o)[None, :]
            cs = _cos(f)
            sn = _sin(f)
            tl.store(dst + o[None, :], (x1 * cs - x2 * sn).to(tl.bfloat16), mask=mn[:, None])
            tl.store(dst + H2 + o[None, :], (x1 * sn + x2 * cs).to(tl.bfloat16), mask=mn[:, None])
        else:
            hv = h - HQ - HK
            od = tl.arange(0, HD)
            v = tl.load(KV + n[:, None] * (2 * HK * HD) + HK * HD + hv * HD + od[None, :], mask=mn[:, None], other=0.0)
            if FIRST:
                tl.store(V1 + (n * HK + hv)[:, None] * HD + od[None, :], v, mask=mn[:, None])
            else:
                lam = tl.load(LAM)
                vf = v.to(tl.float32)
                v1 = tl.load(V1 + (n * HK + hv)[:, None] * HD + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
                v = tl.where(tl.abs(lam) < 0.5, vf + lam * (v1 - vf), v1 - (v1 - vf) * (1.0 - lam)).to(tl.bfloat16)
            tl.store(V + ((n * HK + hv) if BTHD else ((b * HK + hv) * T + t))[:, None] * HD + od[None, :], v, mask=mn[:, None])

    @triton.jit
    def _k_gate_seq(Y, QG, OUT, N, T, s_yb, s_yh, s_yt, HQ: tl.constexpr, HD: tl.constexpr, BT: tl.constexpr):
        # OUT (N, HQ*HD) = bf16(y) * bf16(sigmoid(gate)): y (B, HQ, T, HD) from SDPA (strides given), gate = QG[:, HQ*HD:]
        pid = tl.program_id(0)
        h = tl.program_id(1)
        n = (pid * BT + tl.arange(0, BT)).to(tl.int64)
        mn = n < N
        b = n // T
        t = n % T
        od = tl.arange(0, HD)
        y = tl.load(Y + (b * s_yb + h * s_yh + t * s_yt)[:, None] + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        g = tl.load(QG + n[:, None] * (2 * HQ * HD) + HQ * HD + h * HD + od[None, :], mask=mn[:, None], other=0.0).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + n[:, None] * (HQ * HD) + h * HD + od[None, :], (y * sg).to(tl.bfloat16), mask=mn[:, None])

    @triton.jit
    def _k_flash(Q, K, V, KM, QG, OUT, T, S, past, scale, window, s_kb, s_kh, s_ks, s_mb,
                 HQ: tl.constexpr, HK: tl.constexpr, HD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 LOCAL: tl.constexpr, HAS_KM: tl.constexpr):
        # prefill attention, the G = HQ/HK query heads of KV head hk packed as rows (position t0 + r // G, head r % G).
        # Query slot past + t sees key slots k <= past + t, k > past + t - window on local layers, KM[b, k] != 0; a row
        # with no such key sees itself (EpodeForCausalLM._masks). Only key blocks inside the causal / window band are read.
        # Epilogue: OUT[b*T + t, h*HD:] = bf16(attn) * bf16(sigmoid(gate)), gate from QG (B*T, 2*HQ*HD) (Attn.forward).
        G: tl.constexpr = HQ // HK
        BT: tl.constexpr = BM // G
        pid = tl.program_id(0)
        bk = tl.program_id(1)
        b = (bk // HK).to(tl.int64)
        hk = bk % HK
        r = tl.arange(0, BM)
        t = pid * BT + r // G
        h = hk * G + r % G
        mm = (t < T) & (r < BT * G)   # when G does not divide BM, the last BM - BT*G rows belong to no token
        qs = past + t
        od = tl.arange(0, HD)
        q = tl.load(Q + ((b * HQ + h) * T + t).to(tl.int64)[:, None] * HD + od[None, :], mask=mm[:, None], other=0.0)
        kb = K + b * s_kb + hk * s_kh
        vb = V + b * s_kb + hk * s_kh
        q_lo = past + pid * BT
        k_end = tl.minimum(q_lo + BT, past + T)
        if LOCAL:
            k_start = tl.maximum(0, q_lo - window + 1) // BN * BN
        else:
            k_start = q_lo * 0
        m_i = tl.full([BM], float('-inf'), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        on = tl.arange(0, BN)
        for start in range(k_start, k_end, BN):
            kp = start + on
            mk = kp < k_end
            k = tl.load(kb + kp.to(tl.int64)[:, None] * s_ks + od[None, :], mask=mk[:, None], other=0.0)
            sc = _dot(q, tl.trans(k), tl.zeros([BM, BN], dtype=tl.float32)) * scale
            ok = (kp[None, :] <= qs[:, None]) & mk[None, :]
            if LOCAL:
                ok = ok & (qs[:, None] - kp[None, :] < window)
            if HAS_KM:
                ok = ok & (tl.load(KM + b * s_mb + kp, mask=mk, other=0) != 0)[None, :]
            sc = tl.where(ok, sc, float('-inf'))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            m_s = tl.where(m_new > float('-inf'), m_new, 0.0)
            p = tl.exp(sc - m_s[:, None])
            alpha = tl.exp(m_i - m_s)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(vb + kp.to(tl.int64)[:, None] * s_ks + od[None, :], mask=mk[:, None], other=0.0)
            acc = _dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
            m_i = m_new
        vself = tl.load(vb + qs.to(tl.int64)[:, None] * s_ks + od[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        o = tl.where(l_i[:, None] > 0, acc / tl.maximum(l_i, 1e-30)[:, None], vself)
        n = (b * T + t).to(tl.int64)
        g = tl.load(QG + n[:, None] * (2 * HQ * HD) + HQ * HD + h[:, None] * HD + od[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        sg = (1.0 / (1.0 + _exp(-g))).to(tl.bfloat16).to(tl.float32)
        tl.store(OUT + n[:, None] * (HQ * HD) + h[:, None] * HD + od[None, :],
                 (o.to(tl.bfloat16).to(tl.float32) * sg).to(tl.bfloat16), mask=mm[:, None])


class _FlashMask:
    """What the fused prefill attention needs instead of the dense boolean masks: the 2-D key mask (or None)."""
    def __init__(s, attn_2d, S):
        s.km = attn_2d[:, :S].to(torch.int32).contiguous() if attn_2d is not None else None


_FA3 = []


def _fa3():
    """vLLM's FlashAttention-3 varlen kernel on Hopper (sm_90) when EPODE_FA3=1 (default) and importable; else None."""
    if not _FA3:
        f = None
        if os.environ.get('EPODE_FA3', '1') == '1' and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
            try:
                from vllm.vllm_flash_attn import flash_attn_varlen_func as f
            except Exception:
                f = None
        _FA3.append(f)
    return _FA3[0]


def _np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


MARLIN_EXP = int(os.environ.get('EPODE_MARLIN_EXP', '0') or 0)
MARLIN_ZP = os.environ.get('EPODE_MARLIN_ZP', '0') == '1'
_MARLIN_WS = {}


def _marlin_prepare(f):
    """routed experts of MoE f -> Marlin layout (per expert: weight^T quantized in groups of 128 along K)."""
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize, awq_marlin_quantize
    from vllm.scalar_type import scalar_types
    zp = MARLIN_ZP and MARLIN_EXP == 4
    qt = scalar_types.uint4 if zp else (scalar_types.uint4b8 if MARLIN_EXP == 4 else scalar_types.uint8b128)
    outs = []
    for w in (f.w13, f.w2):
        q, sc, z = [], [], []
        for e in range(w.size(0)):
            wt = w[e].to('cuda', torch.bfloat16).t().contiguous()
            r = awq_marlin_quantize(wt, qt, 128) if zp else marlin_quantize(wt, qt, 128)
            q.append(r[1]); sc.append(r[2].to(torch.bfloat16)); z.append(r[3] if zp else None)
            del r, wt
        outs.append((torch.stack(q).contiguous(), torch.stack(sc).contiguous(), torch.stack(z).contiguous() if zp else None))
    f._mq = dict(w1=outs[0], w2=outs[1], qt=qt.id)


_ONES = {}
# EPODE_MARLIN_NOSUM=1 (on in EPODE_DEPLOY): the top-k expert rows are summed inside _k_combine (fp32) instead of a separate bf16 sum kernel
MARLIN_NOSUM = os.environ.get('EPODE_MARLIN_NOSUM', '0') == '1'


def _moe_marlin(m, h32, h16):
    """Routed experts with the Marlin MoE kernel; returns (out, weights of ones) for _k_combine called with K = weights.size(1):
    the K router-weighted expert rows per token (T*K, d) with EPODE_MARLIN_NOSUM, else their bf16 sum (T, d)."""
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
    c = m.c
    T, D, E, K = h32.size(0), c.d, c.n_exp, c.moe_top_k
    dev = h32.device
    idx = torch.empty(T, K, device=dev, dtype=torch.int32)
    wt = torch.empty(T, K, device=dev, dtype=torch.float32)
    _k_route[(T,)](F.linear(h32, m.router), m.bias, idx, wt, E=E, EP=_np2(E + 1), K=K, KP=_np2(K), num_warps=1)
    ws = _MARLIN_WS.get(dev)
    if ws is None:
        ws = _MARLIN_WS[dev] = marlin_make_workspace_new(dev, 4)
    x = (h16 if h16 is not None else h32.to(torch.bfloat16)).contiguous()
    q = m._mq
    nosum = MARLIN_NOSUM and T > 1                    # keep the K weighted rows per token; _k_combine sums them in fp32
    y = fused_marlin_moe(x, q['w1'][0], q['w2'][0], None, None, q['w1'][1], q['w2'][1], wt, idx, quant_type_id=q['qt'],
                         global_num_experts=E, activation=MoEActivation.SILU, workspace=ws, w1_zeros=q['w1'][2], w2_zeros=q['w2'][2],
                         **({'moe_sum': _moe_rows} if nosum else {}))
    kk = K if nosum else 1
    one = _ONES.get((T, kk, dev))                      # weights (T, kk) = 1: _k_combine adds the rows unchanged
    if one is None:                                    # cached only when made outside graph capture (captured fills run on replay only)
        one = torch.ones(T, kk, device=dev, dtype=torch.float32)
        if not torch.cuda.is_current_stream_capturing():
            _ONES[(T, kk, dev)] = one
    return (y.reshape(T * K, D) if nosum else y), one


def _moe_rows(moe_output, output, topk_ids, expert_map):
    """moe_sum override for fused_marlin_moe: return the (T, K, d) weighted expert rows unsummed."""
    return moe_output





def _moe_routed(m, h32, h16):
    if FP8 and getattr(m, '_mq', None) is not None:
        return _moe_marlin(m, h32, h16)
    """Routed experts of MoE m for the rows of h32 (fp32 router input); expert GEMMs read h16 (bf16) when given, else h32
    cast to bf16 on load. Returns (out (T*K, d) bf16 per (token, choice), weights (T, K) fp32)."""
    c = m.c
    T, D, FF, E, K = h32.size(0), c.d, c.exp_ff, c.n_exp, c.moe_top_k   # FF: F is torch.nn.functional
    dev = h32.device
    EP = _np2(E + 1)
    idx = torch.empty(T, K, device=dev, dtype=torch.int32)
    wt = torch.empty(T, K, device=dev, dtype=torch.float32)
    logits = F.linear(h32, m.router)             # fp32 (Triton GEMV for T <= 128, else cuBLAS), as MoE.forward: same logits, so the same experts
    _k_route[(T,)](logits, m.bias, idx, wt, E=E, EP=EP, K=K, KP=_np2(K), num_warps=1)
    P = T * K
    PB, BM = max(16, _np2(P)), 16
    MAXB = min(triton.cdiv(PB, BM) + min(E, PB), triton.cdiv(PB + E * (BM - 1), BM))
    srt = torch.empty(MAXB * BM, device=dev, dtype=torch.int32)
    bexp = torch.empty(MAXB, device=dev, dtype=torch.int32)
    nb = torch.empty(1, device=dev, dtype=torch.int32)
    scr = torch.empty(EP, device=dev, dtype=torch.int32)
    _k_align[(1,)](idx, srt, bexp, nb, scr, P, E=E, EP=EP, PB=PB, BM=BM, MAXB=MAXB, MAXBP=_np2(MAXB), FB=256, num_warps=4)
    x = h16 if h16 is not None else h32
    act = torch.empty(P, FF, device=dev, dtype=torch.bfloat16)
    bnu = DEC_CFG['BNU'] or (32 if MAXB * (FF // 64) < 256 else 64)   # few expert blocks (batch 1-8): narrower tiles, more CTAs in flight
    w8 = FP8 and getattr(m, '_w13_q', None) is not None
    _k_moe_up[(MAXB * (FF // bnu),)](x, m._w13_q if w8 else m.w13, srt, bexp, nb, act, P, x.stride(0), m._w13_s if w8 else wt,
                                     D=D, F=FF, K=K, BM=BM, BN=bnu, BK=DEC_CFG['BKU'], X32=h16 is None, W8=w8, num_warps=DEC_CFG['WU'], num_stages=DEC_CFG['SU'])
    out = torch.empty(P, D, device=dev, dtype=torch.bfloat16)
    bnd = DEC_CFG['BND'] or (32 if MAXB * (D // 64) < 256 else 64)
    _k_moe_down[(MAXB * (D // bnd),)](act, m._w2_q if w8 else m.w2, srt, bexp, nb, out, P, m._w2_s if w8 else wt, D=D, F=FF,
                                      BM=BM, BN=bnd, BK=DEC_CFG['BKD'], W8=w8, num_warps=DEC_CFG['WD'], num_stages=DEC_CFG['SD'])
    return out, wt


# expert tiles for the Triton grouped path (prefill): BM rows of one expert, BN output columns, BK depth
# tiles from the sweep on the RTX PRO 6000 (tools/fastmoe/bench_grouped.py, 2026-11-14): 4.48 ms per MoE layer at 16,384
# tokens vs 5.76 ms for torch._grouped_mm; other GPUs may prefer other tiles (EPODE_TGROUPED_CFG='{"BM": 128, ...}')
TGROUPED_CFG = dict(BM=64, BNU=128, BND=128, BK=32, WU=8, WD=8, SU=3, SD=3)
# prefill flash-attention tiles and small-batch / decode MoE tiles as dicts; EPODE_FLASH_CFG / EPODE_DEC_CFG (JSON) override them.
# DEC_CFG BNU/BND 0 = automatic (32 for few expert blocks, else 64).
FLASH_CFG = dict(BM=128, BN=64, W=8, S=2)
FLASH_CFG.update(__import__('json').loads(os.environ.get('EPODE_FLASH_CFG', '{}')))
# decode attention tiles (bench/attn_sweep.py); EPODE_ATTN_DEC='{"BN": 32, "W": 2, "S": 3}' overrides
ATTN_DEC = dict(BN=64, W=4, S=3)
ATTN_DEC.update(__import__('json').loads(os.environ.get('EPODE_ATTN_DEC', '{}')))
ATTN_DEC_BIG = dict(BN=32, W=2, S=3)                   # batches >= 128 (H100 sweep: -10 % per layer at 256 x 640)
ATTN_DEC_BIG.update(__import__('json').loads(os.environ.get('EPODE_ATTN_DEC_BIG', '{}')))
DEC_CFG = dict(BNU=0, BND=0, BKU=64, BKD=64, WU=4, WD=4, SU=4, SD=4)
DEC_CFG.update(__import__('json').loads(os.environ.get('EPODE_DEC_CFG', '{}')))
TGROUPED_CFG.update(__import__('json').loads(os.environ.get('EPODE_TGROUPED_CFG', '{}')))   # tile sweeps: tools/fastmoe/bench_grouped.py


def _moe_grouped_triton(m, h32, h16, cfg=None):
    if FP8 and getattr(m, '_mq', None) is not None:
        return _moe_marlin(m, h32, h16)
    """Routed experts for many tokens (prefill) as two Triton grouped GEMMs over expert-sorted row blocks: rows are gathered
    inside the GEMM, SwiGLU in its epilogue, outputs written per (token, choice) row. The block table is built with torch
    ops on the GPU (no host sync). Returns (out (T*K, d) bf16, weights (T, K) fp32), like _moe_routed."""
    g = dict(TGROUPED_CFG, **(cfg or {}))
    c = m.c
    T, D, FF, E, K = h32.size(0), c.d, c.exp_ff, c.n_exp, c.moe_top_k
    dev, BM = h32.device, g['BM']
    for key, width in (('BNU', FF), ('BND', D)):   # the grid has FF // BNU and D // BND column tiles
        while width % g[key]:
            g[key] //= 2
    if FF % g['BK'] or D % g['BK']:
        raise ValueError(f'BK {g["BK"]} does not divide F={FF} / D={D}')
    idx = torch.empty(T, K, device=dev, dtype=torch.int32)
    wt = torch.empty(T, K, device=dev, dtype=torch.float32)
    _k_route[(T,)](F.linear(h32, m.router), m.bias, idx, wt, E=E, EP=_np2(E + 1), K=K, KP=_np2(K), num_warps=1)
    flat = idx.reshape(-1).long()
    P = flat.numel()
    counts = torch.zeros(E, device=dev, dtype=torch.long).index_add_(0, flat, torch.ones_like(flat))
    padded = (counts + BM - 1) // BM * BM
    pend = torch.cumsum(padded, 0)
    order = torch.argsort(flat, stable=True)
    es = flat[order]
    dest = (pend - padded)[es] + torch.arange(P, device=dev) - (torch.cumsum(counts, 0) - counts)[es]
    MAXB = triton.cdiv(P, BM) + E
    srt = torch.full((MAXB * BM,), P, device=dev, dtype=torch.int32)
    srt[dest] = order.to(torch.int32)
    nb = (pend[-1:] // BM).to(torch.int32)
    bexp = torch.searchsorted(pend, torch.arange(MAXB, device=dev) * BM, right=True).to(torch.int32)
    act = torch.empty(P, FF, device=dev, dtype=torch.bfloat16)
    w8 = FP8 and FP8_PREFILL and getattr(m, '_w13_q', None) is not None
    _k_moe_up[(MAXB * (FF // g['BNU']),)](h16, m._w13_q if w8 else m.w13, srt, bexp, nb, act, P, h16.stride(0),
                                           m._w13_s if w8 else wt, D=D, F=FF, K=K, BM=BM, BN=g['BNU'], BK=g['BK'], X32=False,
                                           W8=w8, num_warps=g['WU'], num_stages=g['SU'])
    out = torch.empty(P, D, device=dev, dtype=torch.bfloat16)
    _k_moe_down[(MAXB * (D // g['BND']),)](act, m._w2_q if w8 else m.w2, srt, bexp, nb, out, P, m._w2_s if w8 else wt, D=D,
                                            F=FF, BM=BM, BN=g['BND'], BK=g['BK'], W8=w8, num_warps=g['WD'], num_stages=g['SD'])
    return out, wt






def _lin(x, weight, q8=None, xq=None):
    """bf16 x (..., K) @ weight^T; with q8 = (float8 e4m3 weight, fp32 per-row scale) from _fp8_quant the Triton W8A16
    kernel reads the FP8 copy (half the bytes), else F.linear."""
    if q8 is None or not FP8 or (x.numel() // x.size(-1) > 64 and not FP8_PREFILL):   # flags read per call (checks)
        return F.linear(x, weight)
    wq, sc = q8
    rows = x.numel() // x.size(-1)
    if A8I_MIN and wq.dtype == torch.int8 and rows >= A8I_MIN and (rows <= PREFILL_DQ or A8I_PREFILL):
        return _lin_a8i(x, wq, sc, xq)                 # INT8 activations x INT8 weights on the tensor cores
    if W8A8_MIN and wq.dtype == torch.float8_e4m3fn and rows >= W8A8_MIN and (rows <= PREFILL_DQ or W8A8_PREFILL) and _W8A8_OK[0]:
        y = _lin_w8a8(x, wq, sc)                       # FP8 activations x FP8 weights on the tensor cores (sm_89+)
        if y is not None:
            return y
    if PREFILL_DQ and rows > PREFILL_DQ:              # many rows: dequantize once, cuBLAS
        n = wq.numel(); buf = _DQ_BUF.get(x.device)
        if buf is None or buf.numel() < n:
            buf = _DQ_BUF[x.device] = torch.empty(n, device=x.device, dtype=torch.bfloat16)
        w = buf[:n].view(wq.shape)
        _k_dq8[(triton.cdiv(n, 8192),)](wq, sc, w, n, K=wq.size(1), BLOCK=8192)
        return F.linear(x, w)
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    M, N, K = x2.size(0), wq.size(0), wq.size(1)
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    t = _lin8_tuned(x.device, M, N, K)
    if t is not None:                                    # per-GPU table from bench/lin8_sweep.py
        BM, BN, BK, nw, ns = t
    elif M <= 64:                                        # decode: GEMV-like, many narrow column tiles
        BM, BN, BK, nw, ns = LIN8_CFG['BM'], LIN8_CFG['BN'], LIN8_CFG['BK'], LIN8_CFG['W'], LIN8_CFG['S']
        if M > 16:                                       # batches 17-64: one row tile, each weight read once
            BM, BN, BK, nw, ns = LIN8M_CFG['BM'], LIN8M_CFG['BN'], LIN8M_CFG['BK'], LIN8M_CFG['W'], LIN8M_CFG['S']
    else:
        BM, BN, BK, nw, ns = 64, 128, 64, 8, 3
    _k_lin8[(triton.cdiv(M, BM), triton.cdiv(N, BN))](x2, wq, sc, y, M, N, x2.stride(0), K=K, BM=BM, BN=BN, BK=BK,
                                                      num_warps=nw, num_stages=ns)
    return y.view(*shp[:-1], N)


# EPODE_W8A8_MIN=n (FP8 weight copies only, EPODE_W8_INT8=0): calls with >= n rows quantize the activations per row to FP8 e4m3 and
# multiply on the FP8 tensor cores (torch._scaled_mm, row-wise scales); EPODE_W8A8_PREFILL=1 also for prefill (> EPODE_PREFILL_DQ rows).
# EPODE_A8I_MIN=n (INT8 weight copies, EPODE_W8_INT8=1): calls with >= n rows quantize the activations per row to INT8 (absmax / 127)
# and multiply on the INT8 tensor cores (exact int32 sums, scales in the epilogue); EPODE_A8I_PREFILL=1 also for prefill. EPODE_DEPLOY
# sets 64 (decode at batch >= 64; +0.14 % perplexity on held-out text when applied to every linear); 0 = off.
A8I_MIN = int(os.environ.get('EPODE_A8I_MIN', '0'))
A8I_PREFILL = os.environ.get('EPODE_A8I_PREFILL', '0') == '1'
A8I_CFG = dict(BM=64, BN=128, BK=128, W=8, S=3)
A8I_CFG.update(__import__('json').loads(os.environ.get('EPODE_A8I_CFG', '{}')))
A8I_TABLES = {}
A8I_TUNED = os.environ.get('EPODE_A8I_TUNED', '1') == '1'   # 0: always A8I_CFG
A8I_TABLES['sm90'] = {                                 # H100 SXM, 2026-12-14 (bench/a8i_micro.py)
    (32, 3072, 1536): (32, 64, 128, 8, 3),
    (32, 3072, 3072): (32, 64, 128, 8, 3),
    (32, 3072, 9216): (32, 64, 128, 8, 4),
    (32, 8192, 3072): (32, 64, 128, 8, 4),
    (32, 18432, 3072): (32, 64, 128, 4, 4),
    (32, 65536, 3072): (32, 128, 128, 4, 3),
    (64, 3072, 1536): (32, 64, 128, 8, 3),
    (64, 3072, 3072): (32, 64, 128, 8, 4),
    (64, 3072, 9216): (32, 64, 128, 8, 3),
    (64, 8192, 3072): (64, 64, 128, 4, 3),
    (64, 18432, 3072): (64, 64, 128, 4, 4),
    (64, 65536, 3072): (64, 64, 128, 4, 3),
    (128, 3072, 1536): (64, 64, 128, 4, 3),
    (128, 3072, 3072): (64, 64, 128, 4, 3),
    (128, 3072, 9216): (64, 64, 128, 8, 4),
    (128, 8192, 3072): (64, 64, 128, 4, 4),
    (128, 18432, 3072): (64, 128, 128, 4, 3),
    (128, 65536, 3072): (128, 128, 128, 4, 3),
    (256, 3072, 1536): (64, 64, 128, 4, 3),
    (256, 3072, 3072): (64, 64, 128, 4, 3),
    (256, 3072, 9216): (64, 64, 128, 4, 4),
    (256, 8192, 3072): (64, 128, 128, 4, 4),
    (256, 18432, 3072): (64, 128, 128, 4, 3),
    (256, 65536, 3072): (128, 256, 128, 8, 4),
}
_A8I_TAB = {}


def _lin_a8i(x, wq, sc, pre=None):
    """INT8-activation GEMM; pre = (INT8 rows, row scales) already written by the kernel that produced x (decode norms)."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    M, K, N = x2.size(0), x2.size(1), wq.size(0)
    if pre is not None:
        xq, sx = pre
    else:
        xq = torch.empty(M, K, device=x.device, dtype=torch.int8)
        sx = torch.empty(M, device=x.device, dtype=torch.float32)
        _k_actq8[(M,)](x2, xq, sx, x2.stride(0), K=K, KP=_np2(K), num_warps=8)
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    t = _tuned(A8I_TABLES, _A8I_TAB, x.device, M, N, K) if A8I_TUNED else None
    c = dict(zip(('BM', 'BN', 'BK', 'W', 'S'), t)) if t is not None else A8I_CFG
    _k_lin8a8[(triton.cdiv(M, c['BM']), triton.cdiv(N, c['BN']))](xq, sx, wq, sc, y, M, N, K=K, BM=c['BM'], BN=c['BN'], BK=c['BK'],
                                                                  num_warps=c['W'], num_stages=c['S'])
    return y.view(*shp[:-1], N)


W8A8_MIN = int(os.environ.get('EPODE_W8A8_MIN', '0'))
W8A8_PREFILL = os.environ.get('EPODE_W8A8_PREFILL', '0') == '1'
_W8A8_OK = [True]


def _lin_w8a8(x, wq, sc):
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    M, K = x2.size(0), x2.size(1)
    xq = torch.empty(M, K, device=x.device, dtype=torch.float8_e4m3fn)
    sx = torch.empty(M, 1, device=x.device, dtype=torch.float32)
    _k_actq[(M,)](x2, xq, sx, x2.stride(0), K=K, KP=_np2(K), num_warps=8)
    try:
        y = torch._scaled_mm(xq, wq.t(), scale_a=sx, scale_b=sc.view(1, -1), out_dtype=torch.bfloat16)
    except RuntimeError:                               # no row-wise FP8 GEMM on this GPU / build: keep the W8A16 path
        _W8A8_OK[0] = False
        return None
    return y.view(*shp[:-1], wq.size(0))


W8_INT8 = os.environ.get('EPODE_W8_INT8', '0') == '1'
W8_OFFLOAD = os.environ.get('EPODE_W8_OFFLOAD', '0') == '1'
W8_HEAD = os.environ.get('EPODE_W8_HEAD', '0') == '1'
# Per-GPU tiles of the decode W8A16 kernel, {GPU: {(batch bucket, N, K): (BM, BN, BK, warps, stages)}}, swept with
# bench/lin8_sweep.py on the Odyssey 15B shapes; a batch of M rows uses the smallest bucket >= M. Other GPUs and shapes keep
# LIN8_CFG / LIN8M_CFG below. EPODE_LIN8_TUNED=0 turns the tables off.
LIN8_TABLES = {}
LIN8_TABLES['sm90'] = {                                # H100 SXM, 2026-12-14
    (16, 3072, 1536): (16, 32, 256, 4, 3),
    (16, 3072, 3072): (16, 32, 256, 4, 3),
    (16, 3072, 9216): (16, 16, 256, 2, 3),
    (16, 8192, 3072): (16, 32, 128, 4, 3),
    (16, 18432, 3072): (16, 32, 128, 4, 4),
    (16, 65536, 3072): (16, 32, 256, 4, 2),
    (32, 3072, 1536): (16, 32, 128, 4, 3),
    (32, 3072, 3072): (16, 32, 256, 4, 3),
    (32, 3072, 9216): (16, 32, 256, 4, 3),
    (32, 8192, 3072): (32, 32, 256, 2, 3),
    (32, 18432, 3072): (32, 64, 128, 4, 4),
    (32, 65536, 3072): (32, 128, 256, 4, 3),
    (64, 3072, 1536): (16, 32, 256, 4, 3),
    (64, 3072, 3072): (16, 32, 256, 4, 3),
    (64, 3072, 9216): (16, 32, 256, 4, 3),
    (64, 8192, 3072): (64, 64, 256, 4, 3),
    (64, 18432, 3072): (64, 64, 64, 4, 4),
    (64, 65536, 3072): (64, 128, 128, 4, 3),
    (128, 3072, 1536): (64, 64, 256, 4, 3),
    (128, 3072, 3072): (64, 64, 256, 4, 3),
    (128, 3072, 9216): (64, 64, 256, 4, 3),
    (128, 8192, 3072): (64, 64, 256, 4, 2),
    (128, 18432, 3072): (64, 128, 64, 4, 4),
    (128, 65536, 3072): (128, 128, 64, 4, 3),
    (256, 3072, 1536): (128, 64, 128, 4, 4),
    (256, 3072, 3072): (128, 64, 128, 4, 4),
    (256, 3072, 9216): (128, 64, 128, 4, 4),
    (256, 8192, 3072): (64, 128, 64, 4, 3),
    (256, 18432, 3072): (64, 128, 64, 4, 4),
    (256, 65536, 3072): (128, 128, 64, 4, 3),
}
LIN8_TABLES['sm89'] = {                                # RTX 4090, 2026-12-14 (batches <= 8 keep LIN8_CFG: faster in the model)
    (16, 3072, 1536): (16, 32, 128, 4, 4),
    (16, 3072, 3072): (16, 32, 256, 4, 4),
    (16, 3072, 9216): (16, 32, 256, 4, 4),
    (16, 8192, 3072): (16, 64, 128, 4, 4),
    (16, 18432, 3072): (16, 64, 128, 4, 3),
    (16, 65536, 3072): (16, 128, 256, 8, 2),
    (32, 3072, 1536): (16, 64, 128, 4, 3),
    (32, 3072, 3072): (32, 32, 256, 4, 4),
    (32, 3072, 9216): (16, 64, 128, 4, 3),
    (32, 8192, 3072): (32, 64, 256, 4, 3),
    (32, 18432, 3072): (32, 64, 128, 4, 3),
    (32, 65536, 3072): (32, 128, 256, 8, 2),
    (64, 3072, 1536): (32, 64, 128, 4, 3),
    (64, 3072, 3072): (32, 64, 256, 4, 3),
    (64, 3072, 9216): (32, 64, 256, 4, 3),
    (64, 8192, 3072): (32, 128, 128, 8, 3),
    (64, 18432, 3072): (32, 64, 64, 4, 3),
    (64, 65536, 3072): (32, 128, 128, 8, 2),
    (128, 3072, 1536): (32, 128, 128, 8, 4),
    (128, 3072, 3072): (32, 128, 128, 8, 3),
    (128, 3072, 9216): (32, 128, 128, 8, 4),
    (128, 8192, 3072): (32, 128, 128, 8, 3),
    (128, 18432, 3072): (32, 64, 128, 4, 3),
    (128, 65536, 3072): (128, 128, 128, 8, 3),
    (256, 3072, 1536): (32, 64, 128, 4, 3),
    (256, 3072, 3072): (32, 64, 128, 4, 3),
    (256, 3072, 9216): (32, 64, 128, 4, 3),
    (256, 8192, 3072): (64, 128, 64, 4, 3),
    (256, 18432, 3072): (64, 64, 64, 4, 3),
    (256, 65536, 3072): (64, 128, 64, 4, 2),
}
LIN8_TUNED = os.environ.get('EPODE_LIN8_TUNED', '1') == '1'
_LIN8_TAB = {}
_LIN8_BUCKETS = (1, 8, 16, 32, 64, 128, 256)


def _tuned(tables, cache, dev, M, N, K):
    tab = cache.get(dev)
    if tab is None:
        cap = torch.cuda.get_device_capability(dev)
        tab = cache[dev] = tables.get(f'sm{cap[0]}{cap[1]}', {})
    if not tab:
        return None
    b = next((v for v in _LIN8_BUCKETS if M <= v), None)
    return tab.get((b, N, K)) if b is not None else None


def _lin8_tuned(dev, M, N, K):
    return _tuned(LIN8_TABLES, _LIN8_TAB, dev, M, N, K) if LIN8_TUNED else None


LIN8_CFG = dict(BM=16, BN=16, BK=128, W=2, S=3)
LIN8M_CFG = dict(BM=64, BN=64, BK=64, W=4, S=3)
LIN8M_CFG.update(__import__('json').loads(os.environ.get('EPODE_LIN8M_CFG', '{}')))
LIN8_CFG.update(__import__('json').loads(os.environ.get('EPODE_LIN8_CFG', '{}')))


def _fp8_quant(w):
    """8-bit copy of a (..., N, K) weight with one fp32 scale per output row: float8 e4m3 (amax / 448) or, with EPODE_W8_INT8=1,
    symmetric int8 (amax / 127, round to nearest; for sm_86, where Triton cannot convert float8)."""
    if not w.is_cuda:                                   # CPU-resident model (EPODE_LOAD_CPU): quantize on the GPU
        w = w.to('cuda', non_blocking=True)
    a = w.float().abs().amax(-1).clamp(min=1e-12)
    if W8_INT8:
        sc = (a / 127.0).contiguous()
        return torch.round(w.float() / sc[..., None]).clamp_(-127, 127).to(torch.int8).contiguous(), sc
    sc = (a / 448.0).contiguous()
    return (w.float() / sc[..., None]).to(torch.float8_e4m3fn).contiguous(), sc


KV_RING = os.environ.get('EPODE_KV_RING', '0') == '1'
EMB8 = os.environ.get('EPODE_EMB8', '0') == '1'
KV8 = os.environ.get('EPODE_KV8', '0') == '1'
PREFILL_TOK = int(os.environ.get('EPODE_PREFILL_TOK', '32768'))

def _kv_q8(t):
    """(B, H, T, D) cache -> INT8 codes and fp32 scales (B, H, T), one absmax / 127 scale per (row, head, slot); fp32 temporaries
    bounded to about 2^26 elements."""
    q = torch.empty(t.shape, dtype=torch.int8, device=t.device); sc = torch.empty(t.shape[:-1], dtype=torch.float32, device=t.device)
    step = max(1, (1 << 26) // max(1, t[0].numel()))
    for i in range(0, t.size(0), step):
        x = t[i:i + step].float(); s_ = (x.abs().amax(-1) / 127.0).clamp(min=1e-12)
        sc[i:i + step] = s_; q[i:i + step] = torch.round(x / s_[..., None]).to(torch.int8); del x, s_
    return q, sc

FAST_SAMPLE = os.environ.get('EPODE_FAST_SAMPLE', '1') == '1'
PREFILL_DQ = int(os.environ.get('EPODE_PREFILL_DQ', '256'))
_DQ_BUF = {}



def _w8_off(t):
    """EPODE_W8_OFFLOAD=1: move a bf16 weight (parameter data or plain tensor) that now has an 8-bit copy to CPU."""
    if not W8_OFFLOAD:
        return t
    if isinstance(t, torch.nn.Parameter):
        t.data = t.data.cpu(); return t
    return t.cpu()


def _mlp_fused(mlp, h16, xq=None):
    """MLP.forward for bf16 input: two GEMMs and one SwiGLU kernel; returns bf16. When the w2 GEMM takes the INT8-activation path,
    the SwiGLU kernel also writes the INT8 copy of its output."""
    y = _lin(h16, mlp.w13.weight, getattr(mlp, '_q13', None), xq)
    f, M = y.size(-1) // 2, y.size(0)
    act = torch.empty(M, f, device=y.device, dtype=torch.bfloat16)
    q2 = getattr(mlp, '_q2', None)
    if (A8I_MIN and FP8 and M >= A8I_MIN and q2 is not None and q2[0].dtype == torch.int8 and (M <= PREFILL_DQ or A8I_PREFILL)):
        aq = torch.empty(M, f, device=y.device, dtype=torch.int8)
        qs = torch.empty(M, device=y.device, dtype=torch.float32)
        _k_silu_mul_q8[(M,)](y, act, aq, qs, F=f, BF=512, num_warps=4)
        return _lin(act, mlp.w2.weight, q2, (aq, qs))
    _k_silu_mul[(M, triton.cdiv(f, 512))](y, act, F=f, BF=512)
    return _lin(act, mlp.w2.weight, q2)


class MoE(nn.Module):
    def _experts_dense(s, xb, idx, w):                 # xb (T, d) bf16; idx, w (T, k): chosen experts and their weights
        gate = torch.zeros(xb.size(0), s.c.n_exp, device=xb.device, dtype=torch.float32).scatter_(1, idx, w)
        a, b = torch.matmul(xb.unsqueeze(0), s.w13.transpose(1, 2)).chunk(2, -1)       # (E, T, ff) each
        y = torch.bmm(F.silu(a) * b, s.w2.transpose(1, 2))                             # (E, T, d) bf16, as the loop
        return torch.einsum('etd,te->td', y.float(), gate)

    def _experts_bmm(s, xs, es):                       # xs (N, d) grouped by expert, es (N,) sorted expert ids
        E, N = s.c.n_exp, xs.size(0)
        counts = torch.bincount(es, minlength=E)
        rank = torch.arange(N, device=xs.device) - (torch.cumsum(counts, 0) - counts)[es]
        cap = int(counts.max())                        # the layer's only host sync
        xp = xs.new_zeros(E, cap, xs.size(1), dtype=s.w13.dtype)
        xp[es, rank] = xs.to(s.w13.dtype)
        a, b = torch.bmm(xp, s.w13.transpose(1, 2)).chunk(2, -1)
        return torch.bmm(F.silu(a) * b, s.w2.transpose(1, 2))[es, rank].float()

    def __init__(s, c):
        super().__init__()
        s.c = c
        s.router = nn.Parameter(torch.empty(c.n_exp, c.d))
        s.w13 = nn.Parameter(torch.empty(c.n_exp, 2 * c.exp_ff, c.d))
        s.w2 = nn.Parameter(torch.empty(c.n_exp, c.d, c.exp_ff))
        s.shared = MLP(c.d, c.shared_ff)
        s.register_buffer('bias', torch.zeros(c.n_exp), persistent=True)

    def fused_tail(s, h32, h16, xn, nw, h16n):
        """FUSED_PREFILL block tail, in place: xn += routed experts + shared expert of the normed input (h32 fp32, h16 bf16),
        then h16n = bf16(RMSNorm with weight nw of xn), the next layer's input (or the final norm)."""
        c, T = s.c, h32.size(0)
        inv = None
        if MOE_FUSED and T <= MOE_DENSE_MAX:
            out, wt = _moe_routed(s, h32, h16)
        elif MOE_TGROUPED or (FP8 and FP8_PREFILL and getattr(s, '_w13_q', None) is not None):
            out, wt = _moe_grouped_triton(s, h32, h16)
        else:
            out, wt, inv = s._grouped_mm_sorted(h32, h16)
        sh = _mlp_fused(s.shared, h16)
        _k_combine[(T,)](out, wt, sh, xn, nw, xn, h16n, xn, inv if inv is not None else wt, _EPS, D=c.d, DP=_np2(c.d), K=wt.size(1),
                         RESID=True, HAS_INV=inv is not None)

    def _grouped_mm_sorted(s, x, h16):
        """torch routing + torch._grouped_mm experts with the Triton SwiGLU; returns (out in expert order, weights (T, K),
        inv = row of pair t*K + j in out)."""
        c = s.c
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
        idx = torch.topk(scores + s.bias.float(), c.moe_top_k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        flat = idx.reshape(-1)
        tok = torch.arange(x.size(0), device=x.device).repeat_interleave(c.moe_top_k)
        order = torch.argsort(flat, stable=True)
        xs = h16[tok[order]]
        offs = torch.cumsum(torch.bincount(flat, minlength=c.n_exp), 0, dtype=torch.int32)
        g13 = torch._grouped_mm(xs, s.w13.transpose(-2, -1), offs=offs)
        f = g13.size(-1) // 2
        act = torch.empty(g13.size(0), f, device=x.device, dtype=g13.dtype)
        _k_silu_mul[(g13.size(0), triton.cdiv(f, 512))](g13, act, F=f, BF=512)
        out = torch._grouped_mm(act, s.w2.transpose(-2, -1), offs=offs)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        return out, w.contiguous(), inv

    def forward(s, x, h16=None):
        """x: normed input (fp32, router input); h16: the same in bf16 when the caller has it (saves the casts)."""
        c, shp = s.c, x.shape
        x = x.reshape(-1, shp[-1])
        if h16 is not None:
            h16 = h16.reshape(-1, shp[-1])
        if MOE_FUSED and x.is_cuda and x.size(0) <= MOE_DENSE_MAX:      # few tokens: only the chosen experts (Triton)
            x32 = x.float().contiguous()
            h16 = x32.to(s.w13.dtype) if h16 is None else h16
            out, wt = _moe_routed(s, x32, h16)
            sh = _mlp_fused(s.shared, h16)
            y = torch.empty_like(x32)
            _k_combine[(x32.size(0),)](out, wt, sh, y, y, y, y, y, wt, _EPS, D=c.d, DP=_np2(c.d), K=wt.size(1), RESID=False, HAS_INV=False)
            return y.view(shp)
        scores = torch.sigmoid(F.linear(x.float(), s.router.float()))
        idx = torch.topk(scores + s.bias.float(), c.moe_top_k, dim=-1).indices
        w = scores.gather(-1, idx); w = w / w.sum(-1, keepdim=True)
        if x.size(0) <= MOE_DENSE_MAX:
            return (s._experts_dense(x.to(s.w13.dtype), idx, w) + s.shared(x).float()).view(shp)
        flat = idx.reshape(-1); wf = w.reshape(-1)
        tok = torch.arange(x.size(0), device=x.device).repeat_interleave(c.moe_top_k)
        order = torch.argsort(flat, stable=True)                  # (token, expert) pairs grouped by expert
        ts, ws = tok[order], wf[order]
        xs = (x.to(s.w13.dtype) if h16 is None else h16)[ts]         # bf16 before the gather: the GEMMs cast to bf16 anyway
        if MOE_GROUPED and x.is_cuda:                              # every size: two grouped GEMMs, offsets stay on the GPU
            offs = torch.cumsum(torch.bincount(flat, minlength=c.n_exp), 0, dtype=torch.int32)
            g13 = torch._grouped_mm(xs, s.w13.transpose(-2, -1), offs=offs)
            if FUSED_PREFILL and triton is not None:               # SwiGLU kernel; weighted sum of each token's rows + shared
                f = g13.size(-1) // 2                               # by gather (no fp32 copies, no atomic scatter)
                act = torch.empty(g13.size(0), f, device=x.device, dtype=g13.dtype)
                _k_silu_mul[(g13.size(0), triton.cdiv(f, 512))](g13, act, F=f, BF=512)
                out = torch._grouped_mm(act, s.w2.transpose(-2, -1), offs=offs)
                inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
                sh = _mlp_fused(s.shared, h16 if h16 is not None else x.to(s.w13.dtype))
                y = torch.empty(x.size(0), shp[-1], device=x.device, dtype=torch.float32)
                _k_combine[(x.size(0),)](out, w.contiguous(), sh, y, y, y, y, y, inv, _EPS, D=shp[-1], DP=_np2(shp[-1]), K=c.moe_top_k,
                                         RESID=False, HAS_INV=True)
                return y.view(shp)
            a, b = g13.chunk(2, -1)
            out = torch._grouped_mm(F.silu(a) * b, s.w2.transpose(-2, -1), offs=offs).float()
        elif flat.numel() <= MOE_BMM_MAX:                            # decode / short inputs: all experts in two bmm calls
            out = s._experts_bmm(xs, flat[order])
        else:                                                      # long prefill: one GEMM per expert (big GEMMs anyway)
            counts = torch.bincount(flat, minlength=c.n_exp).tolist() # the layer's only host sync
            out = torch.empty(xs.size(0), shp[-1], device=x.device, dtype=torch.float32); o = 0
            for e, n in enumerate(counts):
                if n:
                    a, b = lin(xs[o:o + n], s.w13[e]).chunk(2, -1)
                    out[o:o + n] = lin(F.silu(a) * b, s.w2[e]).float(); o += n
        y = torch.zeros_like(x, dtype=torch.float32).index_add_(0, ts, out * ws[:, None])
        y = y + (s.shared(x) if h16 is None else _mlp_fused(s.shared, h16)).float()
        return y.view(shp)


class Block(nn.Module):
    def __init__(s, c, layer):
        super().__init__()
        s.n1, s.n2 = RMSNorm(c.d), RMSNorm(c.d)
        s.attn = Attn(c, layer)
        s.is_moe = layer >= c.n_dense
        s.ffn = MoE(c) if s.is_moe else MLP(c.d, c.dense_ff)
        s.is_global = (layer % c.global_every == c.global_every - 1) or layer == c.n_layer - 1
        s.attn.is_global = s.is_global

    def forward(s, x, pos, inv, mask, v1, cache):
        if FUSED_PREFILL and x.is_cuda:
            return s._forward_fused(x, pos, inv, mask, v1, cache)
        a, v1 = s.attn(s.n1(x), pos, inv, mask, v1, cache)
        x = x + a
        return x + s.ffn(s.n2(x)), v1

    def forward_handoff(s, xf, h16, nw, pos, inv, mask, v1, cache, shp):
        """FUSED_PREFILL layer on the flat fp32 residual xf (N, d) with h16 = bf16(n1(xf)) from the previous layer: returns
        (x, v1, h16 of the next layer's n1 / the final norm with weight nw). Residual adds and RMSNorms run inside _k_rms /
        _k_combine, one pass each."""
        N, D = xf.shape
        a, v1 = s.attn(h16.view(shp), pos, inv, mask, v1, cache)
        xn = torch.empty_like(xf)
        h32 = torch.empty_like(xf) if s.is_moe else xn
        hb = torch.empty_like(h16)
        _k_rms[(N,)](xf, a.reshape(N, D), s.n2.weight, xn, h32, hb, _EPS, D=D, DP=_np2(D), HAS_A=True, OUT32=s.is_moe, OUT16=True)
        hn = torch.empty_like(h16)
        if s.is_moe:
            s.ffn.fused_tail(h32, hb, xn, nw, hn)
        else:
            _k_rms[(N,)](xn, _mlp_fused(s.ffn, hb), nw, xn, xn, hn, _EPS, D=D, DP=_np2(D), HAS_A=True, OUT32=False, OUT16=True)
        return xn, v1, hn

    def _forward_fused(s, x, pos, inv, mask, v1, cache):
        """forward() with each RMSNorm (and the residual add before n2) as one kernel; the FFN gets bf16 and fp32 inputs."""
        shp = x.shape
        D = shp[-1]
        xf = x.reshape(-1, D).contiguous()
        N = xf.size(0)
        h16 = torch.empty(N, D, device=x.device, dtype=s.attn.wo.weight.dtype)
        _k_rms[(N,)](xf, xf, s.n1.weight, xf, xf, h16, _EPS, D=D, DP=_np2(D), HAS_A=False, OUT32=False, OUT16=True)
        a, v1 = s.attn(h16.view(shp), pos, inv, mask, v1, cache)
        xn = torch.empty_like(xf)
        h32 = torch.empty_like(xf) if s.is_moe else xn
        _k_rms[(N,)](xf, a.reshape(N, D), s.n2.weight, xn, h32, h16, _EPS, D=D, DP=_np2(D), HAS_A=True, OUT32=s.is_moe, OUT16=True)
        y = s.ffn(h32, h16) if s.is_moe else _mlp_fused(s.ffn, h16)
        return xn.add_(y.reshape(N, D)).view(shp), v1

    def static_step(s, x, pos, inv, mask, v1, kb, vb, wpos, Lb):
        a, v1 = s.attn.static_step(s.n1(x), pos, inv, mask, v1, kb, vb, wpos, Lb)
        x = x + a
        return x + s.ffn(s.n2(x)), v1








# Generation options and their neutral values. The fast greedy / temperature path (EPODE_FAST_GEN) implements none of them, so a call
# that sets any of them to a non-neutral value goes to transformers' generate instead of having the option ignored.
_HF_ONLY_OPTIONS = {
    'logits_processor': None, 'repetition_penalty': 1.0, 'no_repeat_ngram_size': 0, 'encoder_repetition_penalty': 1.0,
    'top_k': None, 'top_p': 1.0, 'min_p': None, 'typical_p': 1.0, 'epsilon_cutoff': 0.0, 'eta_cutoff': 0.0,
    'min_length': 0, 'min_new_tokens': None, 'bad_words_ids': None, 'suppress_tokens': None, 'begin_suppress_tokens': None,
    'sequence_bias': None, 'forced_bos_token_id': None, 'forced_eos_token_id': None, 'prefix_allowed_tokens_fn': None,
    'stop_strings': None, 'exponential_decay_length_penalty': None, 'renormalize_logits': False, 'guidance_scale': None,
    'watermarking_config': None, 'output_scores': False, 'output_logits': False, 'return_dict_in_generate': False,
    'generation_config': None, 'assistant_model': None, 'prompt_lookup_num_tokens': None,
}


def fast_path_supports(kw):
    """True when none of the options in ``kw`` needs transformers' generate (unset or at its neutral value)."""
    for k, neutral in _HF_ONLY_OPTIONS.items():
        v = kw.get(k)
        if v is None or v == neutral:
            continue
        if k == 'logits_processor' and len(v) == 0:
            continue
        if k == 'top_k' and v == 0:
            continue
        if k == 'min_p' and v == 0:
            continue
        return False
    return True


class EpodeForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = EpodeConfig
    _no_split_modules = ['Block']
    _supports_cache_class = True
    _tied_weights_keys = {'head.weight': 'emb.weight'} if int(__import__('transformers').__version__.split('.')[0]) >= 5 else ['head.weight']

    def __init__(s, config):
        super().__init__(config)
        c = config
        s.emb = nn.Embedding(c.vocab_size, c.d)
        s.blocks = nn.ModuleList([Block(c, i) for i in range(c.n_layer)])
        s.norm = RMSNorm(c.d)
        s.head = nn.Linear(c.d, c.vocab_size, bias=False)
        s.head.weight = s.emb.weight
        s.post_init()

    def get_input_embeddings(s):
        return s.emb

    def get_output_embeddings(s):
        return s.head

    def _init_weights(s, m):
        pass                                    # weights always come from a checkpoint

    def _masks(s, attn_2d, B, T, past, device):
        """Boolean SDPA masks (B, 1, T, past+T): causal + padding, and the same with the sliding window."""
        S = past + T
        qp = torch.arange(past, S, device=device)[:, None]; kp = torch.arange(S, device=device)[None, :]
        causal = kp <= qp
        local = causal & (qp - kp < s.config.window)
        pad = attn_2d[:, None, None, :S].bool() if attn_2d is not None else torch.ones(B, 1, 1, S, dtype=torch.bool, device=device)
        g, l = causal[None, None] & pad, local[None, None] & pad
        # a fully masked row (left padding) would give NaN: let it see itself
        diag = (kp == qp)[None, None]
        return g | (diag & ~g.any(-1, keepdim=True)), l | (diag & ~l.any(-1, keepdim=True))

    def forward(s, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, use_cache=None,
                labels=None, cache_position=None, logits_to_keep=0, **kw):
        c = s.config
        B, T = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, past:past + T]
            else:
                position_ids = torch.arange(past, past + T, device=input_ids.device)[None].expand(B, T)
        if FUSED_PREFILL and FUSED_ATTN and input_ids.is_cuda:              # band-limited flash attention, no dense masks
            mg = ml = _FlashMask(attention_mask, past + T)
        else:
            mg, ml = s._masks(attention_mask, B, T, past, input_ids.device)
        inv = _rope(c, c.rope_theta, input_ids.device)
        inv_g = _rope(c, c.rope_theta_global or c.rope_theta, input_ids.device)
        x = s._embed(input_ids) * (c.d ** .5)
        v1 = None
        if FUSED_PREFILL and x.is_cuda:                   # residual + RMSNorm handed from layer to layer (one pass each)
            s._fp8_prepare()
            xf = x.reshape(B * T, c.d)
            h16 = torch.empty(B * T, c.d, device=x.device, dtype=s.head.weight.dtype)
            _k_rms[(B * T,)](xf, xf, s.blocks[0].n1.weight, xf, xf, h16, _EPS, D=c.d, DP=_np2(c.d), HAS_A=False, OUT32=False, OUT16=True)
            for i, b in enumerate(s.blocks):
                nw = s.blocks[i + 1].n1.weight if i + 1 < len(s.blocks) else s.norm.weight
                xf, v1, h16 = b.forward_handoff(xf, h16, nw, position_ids, inv_g if b.is_global else inv,
                                                mg if b.is_global else ml, v1, past_key_values if use_cache else None, (B, T, c.d))
            x = h16.view(B, T, c.d)                       # bf16(final norm(x)): what lin() feeds the head
        else:
            for b in s.blocks:
                x, v1 = b(x, position_ids, inv_g if b.is_global else inv, mg if b.is_global else ml, v1, past_key_values if use_cache else None)
            x = s.norm(x)
        if logits_to_keep:
            x = x[:, -logits_to_keep:]
        z = _lin(x, s.head.weight, s._head8) if getattr(s, '_emb8', False) else lin(x, s.head.weight)
        if FUSED_PREFILL and z.is_cuda:
            logits = torch.empty(z.shape, device=z.device, dtype=torch.float32)
            _k_softcap[(triton.cdiv(z.numel(), 4096),)](z, logits, float(c.softcap), z.numel(), BLOCK=4096)
        else:
            logits = c.softcap * torch.tanh(z.float() / c.softcap)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values if use_cache else None)


    def _graph_step(s, st, Lb):
        """One greedy decode step on the static state st (all device tensors), written so that it can be captured."""
        c = s.config
        kp = torch.arange(Lb, device=st['tok'].device)[None]
        valid = (kp >= st['pad'][:, None]) & (kp <= st['wpos'])
        mg = valid[:, None, None]; ml = (valid & (st['wpos'] - kp < c.window))[:, None, None]
        inv = _rope(c, c.rope_theta, kp.device); inv_g = _rope(c, c.rope_theta_global or c.rope_theta, kp.device)
        x = s._embed(st['tok']) * (c.d ** .5)
        v1 = None
        for i, b in enumerate(s.blocks):
            x, v1 = b.static_step(x, st['pos'], inv_g if b.is_global else inv, mg if b.is_global else ml, v1,
                                  st['k'][i], st['v'][i], st['wpos'], Lb)
        x = s.norm(x)
        logits = (_lin(x, s.head.weight, s._head8) if getattr(s, '_emb8', False) else lin(x, s.head.weight)).float()
        logits = c.softcap * torch.tanh(logits / c.softcap)
        if 'logits' in st:                                                 # parity checks only
            st['logits'].copy_(logits[:, -1])
        nxt = logits[:, -1].argmax(-1)
        st['out'].copy_(nxt); st['tok'].copy_(nxt[:, None]); st['pos'].add_(1); st['wpos'].add_(1)
        st['gen'].index_copy_(1, st['stepi'], nxt[:, None]); st['stepi'].add_(1)

    def _fused_prepare(s):
        """Once per model: each layer's [q; gate] and [k; v] weights become two views of one (5120, d) tensor, so the decoder
        runs one GEMM for all four (no extra memory; state_dict and the other paths see the same weights)."""
        if getattr(s, '_fused_ready', False):
            return
        for b in s.blocks:
            a = b.attn
            nq = a.wqg.weight.size(0)
            w = torch.cat([a.wqg.weight.data, a.wkv.weight.data], 0)
            a.wqg.weight.data, a.wkv.weight.data = w[:nq], w[nq:]
            a._wqkv = w
        s._fused_ready = True

    def _fp8_prepare(s):
        """Once per model with EPODE_FP8=1: float8 e4m3 copies (per output row scales) of every projection, expert and MLP
        weight, read by the fused paths through _lin / the expert kernels. The bf16 weights stay (other paths, checks)."""
        if not FP8 or getattr(s, '_fp8_ready', False):
            return
        if not s.norm.weight.is_cuda:                 # CPU-resident model: small tensors to the GPU, big ones quantized layer by layer
            for n_, p_ in s.named_parameters():
                if p_.dim() < 2 or n_.endswith('router'):
                    p_.data = p_.data.cuda()
            for n_, b_ in s.named_buffers():
                b_.data = b_.data.cuda()
        s._fused_prepare()
        with torch.no_grad():
            for b in s.blocks:
                a = b.attn
                nq = a.wqg.weight.size(0)
                q, sc = _fp8_quant(a._wqkv)
                a._qkv8, a._qg8, a._kv8 = (q, sc), (q[:nq], sc[:nq]), (q[nq:], sc[nq:])
                a._wo8 = _fp8_quant(a.wo.weight)
                if W8_OFFLOAD:
                    a._wqkv = _w8_off(a._wqkv); a.wqg.weight.data = a._wqkv[:nq]; a.wkv.weight.data = a._wqkv[nq:]; _w8_off(a.wo.weight)
                f = b.ffn
                if b.is_moe:
                    if MARLIN_EXP:
                        _marlin_prepare(f)
                    else:
                        f._w13_q, f._w13_s = _fp8_quant(f.w13)
                        f._w2_q, f._w2_s = _fp8_quant(f.w2)
                    f.shared._q13, f.shared._q2 = _fp8_quant(f.shared.w13.weight), _fp8_quant(f.shared.w2.weight)
                    for t in (f.w13, f.w2, f.shared.w13.weight, f.shared.w2.weight): _w8_off(t)
                else:
                    f._q13, f._q2 = _fp8_quant(f.w13.weight), _fp8_quant(f.w2.weight)
                    for t in (f.w13.weight, f.w2.weight): _w8_off(t)
                if W8_OFFLOAD:
                    torch.cuda.empty_cache()
        if W8_HEAD:
            s._head8 = _fp8_quant(s.head.weight.data)
            if EMB8:                                     # drop the bf16 table: lookups and logits use the INT8 copy
                s._emb8 = True; s.emb.weight.data = s.emb.weight.data.cpu(); torch.cuda.empty_cache()
        s._fp8_ready = True

    def _embed(s, ids):
        if getattr(s, '_emb8', False):
            q, sc = s._head8
            return q[ids].float() * sc[ids][..., None]
        return s.emb(ids).float()

    def _fused_step(s, st):
        """_graph_step with the Triton kernels: one new token per sequence over the static KV buffers st['k'][i], st['v'][i]
        (B, n_kv, L, D); attention reads slots [pad, wpos] (local layers: the last `window`), so one graph serves every
        position. Same state updates as _graph_step."""
        c = s.config
        B, D, HQ, HK, HD = st['tok'].size(0), c.d, c.n_head, c.n_kv, c.head_dim
        dev, NS = st['tok'].device, st['ns']
        s_w = 1 if st['wpos'].numel() > 1 else 0            # serving engine: one write slot per row (serve_epode.py)
        x = torch.empty(B, D, device=dev, dtype=torch.float32)
        h16 = torch.empty(B, D, device=dev, dtype=torch.bfloat16)
        h32 = torch.empty(B, D, device=dev, dtype=torch.float32)
        # INT8-activation GEMMs (EPODE_A8I_MIN): the norm kernels also write an INT8 copy of h16 (q8 rows, qs scales)
        a8 = bool(A8I_MIN) and B >= A8I_MIN and W8_INT8 and getattr(s, '_emb8', False)
        q8b = torch.empty(B, D, device=dev, dtype=torch.int8) if a8 else None
        qsb = torch.empty(B, device=dev, dtype=torch.float32) if a8 else None
        xq_ = (q8b, qsb) if a8 else None
        qk = dict(Q8=q8b, QS=qsb, Q8OUT=a8) if a8 else {}
        if getattr(s, '_emb8', False):
            _k_embed_rms8[(B,)](st['tok'], s._head8[0], s._head8[1], s.blocks[0].n1.weight, x, h16, float(c.d ** .5), _EPS, D=D, DP=_np2(D), **qk)
        else:
            _k_embed_rms[(B,)](st['tok'], s.emb.weight, s.blocks[0].n1.weight, x, h16, float(c.d ** .5), _EPS, D=D, DP=_np2(D))
        nb_ = len(s.blocks)
        ad = ATTN_DEC_BIG if B >= 128 else ATTN_DEC
        for i, b in enumerate(s.blocks):
            a = b.attn
            kc, vc = st['k'][i], st['v'][i]
            kv8 = 'ks' in st
            ks_, vs_ = (st['ks'][i], st['vs'][i]) if kv8 else (st['pad'][:1].view(1, 1), st['pad'][:1].view(1, 1))
            qkv = _lin(h16, a._wqkv, getattr(a, '_qkv8', None), xq_)
            q = torch.empty(B, HQ, HD, device=dev, dtype=torch.bfloat16)
            _k_prep[(B, HQ + 2 * HK)](qkv, a.qn.weight, a.kn.weight, st['pos'], st['inv_g'] if b.is_global else st['inv'],
                                      a.lam if a.lam is not None else a.qn.weight, st['v1'], q, kc, vc, st['wpos'],
                                      kc.stride(0), kc.stride(1), _EPS, s_w, ks_, vs_, ks_.stride(0), ks_.stride(1),
                                      HQ=HQ, HK=HK, HD=HD, FIRST=i == 0, RW=st['rw'][i], KV8=kv8)
            op = torch.empty(B * HQ * NS, HD, device=dev, dtype=torch.float32)
            mp = torch.empty(B * HQ * NS, device=dev, dtype=torch.float32)
            lp = torch.empty(B * HQ * NS, device=dev, dtype=torch.float32)
            _k_attn[(B, HK, NS)](q, kc, vc, st['pad'], st['wpos'], op, mp, lp, kc.stride(0), kc.stride(1), HD ** -0.5, c.window, s_w,
                                 ks_, vs_, ks_.stride(0), ks_.stride(1),
                                 HK=HK, G=HQ // HK, GP=max(16, HQ // HK), HD=HD, BN=ad['BN'], NS=NS, LOCAL=not b.is_global, RW=st['rw'][i],
                                 KV8=kv8, num_warps=ad['W'], num_stages=ad['S'])
            y = torch.empty(B, HQ * HD, device=dev, dtype=torch.bfloat16)
            if a8:                                     # whole-row merge that also writes the INT8 copy for wo
                yq = torch.empty(B, HQ * HD, device=dev, dtype=torch.int8)
                ys = torch.empty(B, device=dev, dtype=torch.float32)
                _k_attn_out_q8[(B,)](op, mp, lp, qkv, y, yq, ys, HQ=HQ, HK=HK, HD=HD, NS=NS, HQP=_np2(HQ), num_warps=4)
                o = _lin(y, a.wo.weight, getattr(a, '_wo8', None), (yq, ys))
            else:
                _k_attn_out[(B, HQ)](op, mp, lp, qkv, y, HQ=HQ, HK=HK, HD=HD, NS=NS, NSP=max(2, _np2(NS)))
                o = _lin(y, a.wo.weight, getattr(a, '_wo8', None))
            nw = s.blocks[i + 1].n1.weight if i + 1 < nb_ else s.norm.weight
            if b.is_moe:
                _k_rms[(B,)](x, o, b.n2.weight, x, h32, h16, _EPS, D=D, DP=_np2(D), HAS_A=True, OUT32=True, OUT16=True, **qk)
                side = st.get('side')
                if side is not None:                  # shared expert in parallel with routing + routed experts
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        sh = _mlp_fused(b.ffn.shared, h16, xq_)
                    out, wt = _moe_routed(b.ffn, h32, h16)
                    torch.cuda.current_stream().wait_stream(side)
                else:
                    out, wt = _moe_routed(b.ffn, h32, h16)
                    sh = _mlp_fused(b.ffn.shared, h16, xq_)
                _k_combine[(B,)](out, wt, sh, x, nw, x, h16, x, wt, _EPS, D=D, DP=_np2(D), K=wt.size(1), RESID=True, HAS_INV=False, **qk)
            else:
                _k_rms[(B,)](x, o, b.n2.weight, x, h32, h16, _EPS, D=D, DP=_np2(D), HAS_A=True, OUT32=False, OUT16=True, **qk)
                _k_rms[(B,)](x, _mlp_fused(b.ffn, h16, xq_), nw, x, h32, h16, _EPS, D=D, DP=_np2(D), HAS_A=True, OUT32=False, OUT16=True, **qk)
        logits = _lin(h16, s.head.weight, getattr(s, '_head8', None), xq_) if W8_HEAD else F.linear(h16, s.head.weight)  # bf16; softcap is monotonic and keeps bf16 ties, so the argmax is the same
        if 'logits' in st:                             # parity checks only
            st['logits'].copy_(c.softcap * torch.tanh(logits.float() / c.softcap))
        if 'temp' in st:                               # Gumbel-max sampling at temperature st['temp']
            lf = c.softcap * torch.tanh(logits.float() / c.softcap) / st['temp']
            u = torch.rand_like(lf).clamp_(1e-20, 1.0)
            nxt = (lf - torch.log(-torch.log(u))).argmax(-1)
        else:
            nxt = logits.argmax(-1)
        st['out'].copy_(nxt); st['tok'].copy_(nxt[:, None]); st['pos'].add_(1); st['wpos'].add_(1)
        if 'wmax' in st:                               # serving engine: idle rows stay inside their KV row
            st['wpos'].clamp_(max=st['wmax'])
        if 'gen' in st:
            st['gen'].index_copy_(1, st['stepi'], nxt[:, None]); st['stepi'].add_(1)

    def _static_state(s, input_ids, am, n_new, past, first):
        """Static decode state after the prompt: KV buffers (B, n_kv, T0 + n_new, D) holding the prompt's cache, positions,
        padding, output buffer; plus what the fused step needs (RoPE frequencies, layer-0 values, KV splits)."""
        c, dev, B, T0 = s.config, input_ids.device, input_ids.size(0), input_ids.size(1)
        L = T0 + n_new
        dt = s.head.weight.dtype
        st = dict(k=[], v=[], rw=[])
        if KV8: st['ks'], st['vs'] = [], []
        for li, lay in enumerate(past.layers):
            W = c.window
            ring = KV_RING and not s.blocks[li].is_global and L > W     # ring buffer: absolute slot j lives at j % W
            S = W if ring else L
            j = torch.arange(max(0, T0 - W), T0, device=dev) if ring else None
            if KV8:                                       # INT8 KV: per (row, head, slot) absmax / 127; empty slots 0 with scale 1e-12
                q8 = getattr(lay, 'q8', None) or (*_kv_q8(lay.keys), *_kv_q8(lay.values))
                lay.keys = lay.values = lay.q8 = None     # free the prompt cache layer by layer
                bufs = []
                for src, fill, dty in ((q8[0], 0, torch.int8), (q8[1], 1e-12, torch.float32), (q8[2], 0, torch.int8), (q8[3], 1e-12, torch.float32)):
                    b_ = torch.full((B, c.n_kv, S) + src.shape[3:], fill, device=dev, dtype=dty)
                    if ring: b_[:, :, j % W] = src[:, :, j]
                    else: b_[:, :, :T0] = src
                    bufs.append(b_)
                del q8
                kb, vb = bufs[0], bufs[2]; st['ks'].append(bufs[1]); st['vs'].append(bufs[3])
            elif ring:
                kb = torch.zeros(B, c.n_kv, W, c.head_dim, device=dev, dtype=dt); kb[:, :, j % W] = lay.keys[:, :, j]
                vb = torch.zeros(B, c.n_kv, W, c.head_dim, device=dev, dtype=dt); vb[:, :, j % W] = lay.values[:, :, j]
            else:
                kb = torch.zeros(B, c.n_kv, L, c.head_dim, device=dev, dtype=dt); kb[:, :, :T0] = lay.keys
                vb = torch.zeros(B, c.n_kv, L, c.head_dim, device=dev, dtype=dt); vb[:, :, :T0] = lay.values
            st['rw'].append(W if ring else 0)
            st['k'].append(kb); st['v'].append(vb)
        pad = (am == 0).sum(1)
        st.update(tok=first[:, None].clone(), pos=(T0 - pad)[:, None].clone(), wpos=torch.full((1,), T0, device=dev, dtype=torch.long),
                  pad=pad, out=first.clone(), gen=torch.full((B, n_new), 0, device=dev, dtype=torch.long),
                  stepi=torch.ones(1, device=dev, dtype=torch.long))
        st['gen'][:, 0] = first
        st['inv'] = _rope(c, c.rope_theta, dev)
        st['inv_g'] = _rope(c, c.rope_theta_global or c.rope_theta, dev)
        st['v1'] = torch.empty(B, c.n_kv, c.head_dim, device=dev, dtype=dt)
        st['side'] = torch.cuda.Stream(device=dev) if (dev.type == 'cuda' and DECODE_STREAMS) else None
        # KV splits: about 256 slots each, and enough (sequence, KV head, split) programs to fill the GPU at small batch
        st['ns'] = max(1, min(triton.cdiv(L, 256) if triton is not None else 1, -(-256 // (B * c.n_kv)), 32))
        return st

    @torch.no_grad()
    def generate(s, input_ids=None, attention_mask=None, max_length=None, max_new_tokens=None, stopping_criteria=None,
                 do_sample=False, **kw):
        if not fast_path_supports(kw):                       # options the CUDA-graph path does not implement: never drop them silently
            return super().generate(input_ids=input_ids, attention_mask=attention_mask, max_length=max_length,
                                    max_new_tokens=max_new_tokens, stopping_criteria=stopping_criteria, do_sample=do_sample, **kw)
        B = input_ids.size(0) if input_ids is not None else 0
        am = attention_mask if attention_mask is not None else (torch.ones_like(input_ids) if input_ids is not None else None)
        left = am is not None and bool((am.cummax(1).values == am).all())           # zeros only before the first one
        fused = FUSED_STEP and B <= FUSED_MAX_B
        samp = do_sample and FAST_SAMPLE and float(kw.get('temperature') or 1.0) > 0
        if (not FAST_GEN or input_ids is None or not input_ids.is_cuda or (do_sample and not samp) or kw.get('num_beams', 1) != 1
                or kw.get('num_return_sequences', 1) != 1 or not left or kw.get('streamer') is not None
                or not (fused or B <= MOE_DENSE_MAX)):
            return super().generate(input_ids=input_ids, attention_mask=attention_mask, max_length=max_length,
                                    max_new_tokens=max_new_tokens, stopping_criteria=stopping_criteria, do_sample=do_sample, **kw)
        c, dev, T0 = s.config, input_ids.device, input_ids.size(1)
        n_new = max_new_tokens if max_new_tokens is not None else (max_length - T0 if max_length else 20)
        if n_new <= 0:
            return input_ids
        eos = kw.get('eos_token_id', c.eos_token_id); eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) - {None}
        pad_id = kw.get('pad_token_id', c.pad_token_id) or 0
        rows = max(1, PREFILL_TOK // max(1, T0))
        if B > rows:                                   # chunked prefill: groups of rows, caches concatenated on the batch dim
            class _L: pass
            class _P: pass
            parts = []                                 # with KV8 each group's cache is quantized right away (bf16 copy freed)
            for i in range(0, B, rows):
                oi = s(input_ids=input_ids[i:i + rows], attention_mask=am[i:i + rows], use_cache=True, logits_to_keep=1)
                lays = []
                for l in oi.past_key_values.layers:
                    lays.append((*_kv_q8(l.keys), *_kv_q8(l.values)) if KV8 else (l.keys, l.values)); l.keys = l.values = None
                parts.append((oi.logits[:, -1:].clone(), lays)); del oi, lays
            o = _P(); o.logits = torch.cat([p_[0] for p_ in parts]); pk = _P(); pk.layers = []
            for li in range(len(parts[0][1])):
                l_ = _L(); cat = [torch.cat([p_[1][li][k] for p_ in parts]) for k in range(len(parts[0][1][li]))]
                for p_ in parts: p_[1][li] = None
                if KV8: l_.q8 = tuple(cat)
                else: l_.keys, l_.values = cat
                pk.layers.append(l_); del cat
            o.past_key_values = pk; del parts
        else:
            o = s(input_ids=input_ids, attention_mask=am, use_cache=True, logits_to_keep=1)
        if samp:
            T_ = float(kw.get('temperature') or 1.0); lf = o.logits[:, -1].float() / T_
            first = (lf - torch.log(-torch.log(torch.rand_like(lf).clamp_(1e-20, 1.0)))).argmax(-1)
        else:
            first = (o.logits[:, -1]).argmax(-1)
        L = T0 + n_new
        st = s._static_state(input_ids, am, n_new, o.past_key_values, first)
        if samp:
            st['temp'] = torch.full((1,), float(kw.get('temperature') or 1.0), device=dev)
        st['gen'].fill_(pad_id); st['gen'][:, 0] = first
        del o
        if fused:
            s._fused_prepare()
            s._fp8_prepare()
        # stop strings of lm-eval's MultiTokenEOSCriteria are checked on the decoded text every CHECK steps (GPU steps are
        # queued back to back in between); any other criterion is called on the token ids at the same points
        crit = list(stopping_criteria or [])
        seqs = [x.sequence for x in crit if hasattr(x, 'sequence') and hasattr(x, 'tokenizer')]
        dec = next((x.tokenizer for x in crit if hasattr(x, 'tokenizer')), None)
        other = [x for x in crit if not (hasattr(x, 'sequence') and hasattr(x, 'tokenizer'))]
        CHECK = 8
        graphs, pool, Lb, g, n_done = {}, torch.cuda.graph_pool_handle(), 0, None, 1

        def check(n):
            gen = st['gen'][:, :n].cpu()
            hit_eos = torch.zeros(B, dtype=torch.bool)
            for e in eos:
                hit_eos |= (gen == e).any(1)
            done = hit_eos.clone()
            if seqs and dec is not None:
                texts = dec.batch_decode(gen)
                done |= torch.tensor([any(q in t for q in seqs) for t in texts])
            if other:
                ids_ = torch.cat([input_ids.cpu(), gen], 1)
                done |= torch.as_tensor(other[0](ids_, None)).bool().expand(B) if len(other) == 1 else torch.as_tensor(
                    torch.stack([torch.as_tensor(o_(ids_, None)).bool().expand(B) for o_ in other]).any(0))
            return gen, bool(done.all())

        gen, stop = check(1)
        while not stop and n_done < n_new:
            for _ in range(min(CHECK, n_new - n_done)):
                w = T0 + n_done - 1                                        # position written by this step
                if (g is None) if fused else (w + 1 > Lb):
                    Lb = L if fused else min(L, ((w + 1 + 255) // 256) * 256)
                    step = s._fused_step if fused else (lambda st_, Lb_=Lb: s._graph_step(st_, Lb_))
                    snap = {k: st[k].clone() for k in ('tok', 'pos', 'wpos', 'out', 'stepi')}
                    side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        step(st)                                           # warm-up (its writes are redone below)
                    torch.cuda.current_stream().wait_stream(side)
                    for k, v in snap.items():
                        st[k].copy_(v)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool):
                        step(st)
                    graphs[Lb] = g
                g.replay(); n_done += 1
            gen, stop = check(n_done)
        del graphs, st
        out = gen.clone()
        for i in range(B):                                                 # like transformers: pad after a row's eos
            hits = [j for j in range(out.size(1)) if int(out[i, j]) in eos]
            if hits:
                out[i, hits[0] + 1:] = pad_id
        return torch.cat([input_ids.cpu(), out], 1).to(dev)


EpodeConfig.register_for_auto_class()
EpodeForCausalLM.register_for_auto_class('AutoModelForCausalLM')
