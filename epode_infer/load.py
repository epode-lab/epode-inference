"""Load Odyssey weights into the transformers model in modeling_epode.py.

``ckpt_path`` is a safetensors file or folder (preferred), or a ``.pt`` checkpoint ({"model": state_dict, ...}) read with a
weights-only load; see epode_infer.checkpoint for converting a training checkpoint that holds other objects.

Set the EPODE_* switches (for example EPODE_DEPLOY=1) in the environment before importing this module: they are read at import.
The 8-bit / 4-bit copies are built on the GPU from the bf16 weights loaded here.

device="cpu" (or EPODE_LOAD_CPU=1) keeps the bf16 weights in host memory (about 30 GB of RAM) and moves them to the GPU one layer at a
time to quantize, so only the quantized model (about 8.1 GiB) and one layer's bf16 weights are ever on the GPU: a 16-24 GB GPU is
enough. Needs an 8-bit configuration (EPODE_DEPLOY=1).
"""
import json
import os
import sys

import torch
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from .checkpoint import inference_weights, load_state_dict
except ImportError:                                          # loaded as a plain script, not as epode_infer.load
    from checkpoint import inference_weights, load_state_dict  # noqa: E402
from modeling_epode import EpodeConfig, EpodeForCausalLM  # noqa: E402


def load_odyssey(ckpt_path, config_path, tokenizer_path, device=None, trust_pickle=False):
    """Returns ``(model, tokenizer)``. ``trust_pickle=True`` allows a full unpickling of a ``.pt`` file you produced yourself."""
    device = device or ("cpu" if os.environ.get("EPODE_LOAD_CPU") == "1" else "cuda")
    with open(config_path) as f:
        cfg = json.load(f)
    sd = inference_weights(load_state_dict(ckpt_path, trust_pickle=trust_pickle))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            model = EpodeForCausalLM(EpodeConfig(vocab_size=cfg["vocab"], moe_top_k=cfg["top_k"],
                                                 **{k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")}))
    finally:
        torch.set_default_dtype(old)
    for name, p in model.named_parameters():                 # norms, scalars and the router stay fp32, as in training
        if p.dim() < 2 or name.endswith("router"):
            p.data = p.data.float()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not [m for m in missing if m != "head.weight"] and not unexpected, (missing, unexpected)
    for name, b in model.named_buffers():                    # MoE balancing biases
        if name.endswith("ffn.bias") and name in sd:
            b.data = sd[name].float().to(device)
    model.eval()
    if device == "cpu":                                      # quantize onto the GPU now (layer by layer), before any forward pass
        assert getattr(__import__("modeling_epode"), "FP8"), "loading on the CPU needs the 8-bit deployment configuration"
        with torch.no_grad():
            model._fp8_prepare()
    tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path, bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
    return model.eval(), tok
