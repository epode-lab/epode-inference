"""Load Odyssey weights into the transformers model in modeling_epode.py.

``ckpt_path`` is a safetensors file or folder (preferred), or a ``.pt`` checkpoint ({"model": state_dict, ...}) read with a
weights-only load; see epode_infer.checkpoint for converting a training checkpoint that holds other objects.

Set the EPODE_* switches (for example EPODE_DEPLOY=1) in the environment before importing this module: they are read at import.
The 8-bit / 4-bit copies are built on the GPU from the bf16 weights loaded here.

device="cpu" (or EPODE_LOAD_CPU=1) keeps the bf16 weights in host memory (about 30 GB of RAM) and moves them to the GPU one layer at a
time to quantize, so only the quantized model (about 8.1 GiB) and one layer's bf16 weights are ever on the GPU: a 16-24 GB GPU is
enough. Needs an 8-bit configuration (EPODE_DEPLOY=1).

cpu=True runs the model on the CPU in float32 (no GPU, no quantization): for small models such as Tiny Epode (make tiny in the epode
repository); far too slow for the 15B model.

The model configuration is the training format ({"vocab", "top_k", ...}, as config_odyssey15b.json) or the model's own keyword
arguments ({"vocab_size", "moe_top_k", ...}, as the "config" of an epode_checkpoint.json manifest).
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


def model_kwargs(cfg):
    """EpodeConfig keyword arguments from a training-format or a model-format configuration."""
    kw = {k: v for k, v in cfg.items() if k not in ("vocab", "aux_alpha", "top_k")}
    if "vocab" in cfg:
        kw["vocab_size"] = cfg["vocab"]
    if "top_k" in cfg:
        kw["moe_top_k"] = cfg["top_k"]
    return kw


def load_odyssey(ckpt_path, config_path, tokenizer_path, device=None, trust_pickle=False, cpu=False):
    """Returns ``(model, tokenizer)``. ``trust_pickle=True`` allows a full unpickling of a ``.pt`` file you produced yourself.
    ``config_path`` is a JSON file, or the configuration as a dict. ``cpu=True``: run on the CPU in float32."""
    device = "cpu" if cpu else device or ("cpu" if os.environ.get("EPODE_LOAD_CPU") == "1" else "cuda")
    if isinstance(config_path, dict):
        cfg = config_path
    else:
        with open(config_path) as f:
            cfg = json.load(f)
    sd = inference_weights(load_state_dict(ckpt_path, trust_pickle=trust_pickle))
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32 if cpu else torch.bfloat16)
    try:
        with torch.device(device):
            model = EpodeForCausalLM(EpodeConfig(**model_kwargs(cfg)))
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
    if cpu:
        model.float()
    elif device == "cpu":                                    # quantize onto the GPU now (layer by layer), before any forward pass
        assert getattr(__import__("modeling_epode"), "FP8"), "loading on the CPU needs the 8-bit deployment configuration"
        with torch.no_grad():
            model._fp8_prepare()
    tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path, bos_token="<|eot|>", eos_token="<|eot|>", pad_token="<|eot|>")
    return model.eval(), tok
