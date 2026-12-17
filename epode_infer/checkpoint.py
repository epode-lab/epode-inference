"""Loading and converting Epode checkpoints without running untrusted code.

A ``.pt`` file is a pickle, and unpickling can execute arbitrary code. ``load_state_dict`` therefore reads

  * safetensors (a single ``*.safetensors`` file, or a folder with ``model.safetensors`` or a
    ``model.safetensors.index.json`` and its shards): plain tensors, no code;
  * ``.pt`` files with ``torch.load(weights_only=True)``, which only rebuilds tensors and plain containers.

Training checkpoints sometimes hold other objects (optimizer or data-loader state). Those fail the restricted load on
purpose; convert such a file once, on a machine where you trust it, with

    python -m epode_infer.checkpoint convert training.pt out_dir --trust-pickle

and distribute or load ``out_dir`` from then on.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Optional

import torch

_DROP_SUFFIXES = (".load",)
_DROP_PREFIXES = ("mtp_",)


class UnsafeCheckpointError(RuntimeError):
    """The checkpoint holds objects that a weights-only load refuses to rebuild."""


def _safetensors_files(path: str):
    if os.path.isfile(path):
        return [path] if path.endswith(".safetensors") else None
    if not os.path.isdir(path):
        return None
    index = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
        return [os.path.join(path, s) for s in shards]
    single = os.path.join(path, "model.safetensors")
    return [single] if os.path.exists(single) else None


def load_state_dict(path: str, *, key: Optional[str] = "model", trust_pickle: bool = False, map_location: str = "cpu") -> Dict[str, torch.Tensor]:
    """Read the weights of a checkpoint as ``{name: tensor}``.

    ``key``: for ``.pt`` files that hold a dict such as ``{"model": state_dict, "step": ...}``, the entry with the weights;
    if the file is already a flat state dict it is returned as is. ``trust_pickle=True`` allows a full unpickling and
    must only be used for files you produced yourself.
    """
    st = _safetensors_files(path)
    if st:
        from safetensors.torch import load_file

        out: Dict[str, torch.Tensor] = {}
        for f in st:
            out.update(load_file(f, device=map_location))
        return out
    if os.path.isdir(path):
        raise FileNotFoundError(f"{path} holds neither model.safetensors nor model.safetensors.index.json")
    try:
        obj = torch.load(path, map_location=map_location, mmap=True, weights_only=not trust_pickle)
    except Exception as e:                                   # pickle.UnpicklingError and friends
        if trust_pickle:
            raise
        raise UnsafeCheckpointError(
            f"{path} contains objects other than tensors and plain containers, so it was not loaded. If you produced this "
            f"file yourself, convert it once with: python -m epode_infer.checkpoint convert {path} OUT_DIR --trust-pickle"
        ) from e
    if isinstance(obj, dict) and key is not None and key in obj and isinstance(obj[key], dict):
        obj = obj[key]
    if not isinstance(obj, dict) or not all(isinstance(v, torch.Tensor) for v in obj.values()):
        raise ValueError(f"{path}: expected a state dict of tensors (or a dict with key {key!r} holding one)")
    return obj


def inference_weights(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Drop what inference does not use (router load counters, multi-token-prediction heads, the tied head) and map the
    training names (``emb.base.*``) to the model's names."""
    return {k.replace("emb.base.", "emb."): v for k, v in sd.items()
            if not k.endswith(_DROP_SUFFIXES) and not k.startswith(_DROP_PREFIXES) and k != "head.weight"}


def save_safetensors(sd: Dict[str, torch.Tensor], out_dir: str, *, max_shard_bytes: int = 5 * 2 ** 30) -> list:
    """Write ``sd`` as ``model.safetensors`` or as shards plus ``model.safetensors.index.json``. Returns the file names.

    Tensors that share storage (a tied embedding and head) are written once each as independent copies, which is what
    the safetensors format requires.
    """
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    tensors = {k: v.detach().contiguous().clone() if _shares_storage(v, sd, k) else v.detach().contiguous() for k, v in sd.items()}
    shards, cur, size = [], {}, 0
    for k in sorted(tensors):
        nbytes = tensors[k].numel() * tensors[k].element_size()
        if cur and size + nbytes > max_shard_bytes:
            shards.append(cur)
            cur, size = {}, 0
        cur[k] = tensors[k]
        size += nbytes
    if cur or not shards:
        shards.append(cur)
    if len(shards) == 1:
        save_file(shards[0], os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        return ["model.safetensors"]
    names, weight_map, total = [], {}, 0
    for i, s in enumerate(shards):
        fn = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(s, os.path.join(out_dir, fn), metadata={"format": "pt"})
        names.append(fn)
        weight_map.update({k: fn for k in s})
        total += sum(t.numel() * t.element_size() for t in s.values())
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, f, indent=1, sort_keys=True)
    return names


def _shares_storage(t: torch.Tensor, sd: Dict[str, torch.Tensor], name: str) -> bool:
    ptr = t.untyped_storage().data_ptr()
    return any(k != name and v.untyped_storage().data_ptr() == ptr for k, v in sd.items())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_infer.checkpoint")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="checkpoint (.pt) -> safetensors folder with the inference weights")
    c.add_argument("src")
    c.add_argument("out_dir")
    c.add_argument("--key", default="model")
    c.add_argument("--trust-pickle", action="store_true", help="allow full unpickling; only for files you produced yourself")
    c.add_argument("--max-shard-gb", type=float, default=5.0)
    a = ap.parse_args(argv)
    sd = inference_weights(load_state_dict(a.src, key=a.key, trust_pickle=a.trust_pickle))
    files = save_safetensors(sd, a.out_dir, max_shard_bytes=int(a.max_shard_gb * 2 ** 30))
    n = sum(v.numel() for v in sd.values())
    print(f"wrote {len(sd)} tensors ({n / 1e9:.2f}B parameters) to {a.out_dir}: {', '.join(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
