"""Loading and converting Epode checkpoints without running untrusted code.

A ``.pt`` file is a pickle, and unpickling can execute arbitrary code. ``load_state_dict`` therefore reads

  * safetensors (a single ``*.safetensors`` file, or a folder with ``model.safetensors`` or a
    ``model.safetensors.index.json`` and its shards): plain tensors, no code;
  * ``.pt`` files with ``torch.load(weights_only=True)``, which only rebuilds tensors and plain containers.

Training checkpoints sometimes hold other objects (optimizer or data-loader state). Those fail the restricted load on
purpose; convert such a file once, on a machine where you trust it, with

    python -m epode_infer.checkpoint convert training.pt out_dir --trust-pickle

and distribute or load ``out_dir`` from then on. The converter also writes ``epode_checkpoint.json``, the manifest of the
Checkpoint specification (epode-lab/epode ``specs/checkpoint.md``): the weight files with their sizes and SHA-256 hashes,
tensor and parameter counts and, when given, the model configuration and the training step.
``python -m epode_infer.checkpoint verify DIR`` checks a folder against its manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Dict, List, Optional

import torch

MANIFEST, SCHEMA = "epode_checkpoint.json", "epode.checkpoint/1"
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


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(out_dir: str, files: List[str], sd: Dict[str, torch.Tensor], *, config: Optional[dict] = None,
                   step: Optional[int] = None) -> dict:
    """Write ``epode_checkpoint.json`` for the weight files just saved in ``out_dir`` and return it."""
    from . import __version__

    dtypes: Dict[str, int] = {}
    for v in sd.values():
        name = str(v.dtype).replace("torch.", "")
        dtypes[name] = dtypes.get(name, 0) + 1
    man = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "format": "safetensors",
           "weights": [{"file": f, "bytes": os.path.getsize(os.path.join(out_dir, f)), "sha256": _sha256(os.path.join(out_dir, f))}
                       for f in files],
           "tensors": len(sd), "parameters": int(sum(v.numel() for v in sd.values())), "dtypes": dtypes, "config": config,
           "source": {"step": int(step)} if step is not None else None, "writer": {"name": "epode-infer", "version": __version__}}
    with open(os.path.join(out_dir, MANIFEST), "w") as f:
        json.dump(man, f, indent=1)
    return man


def verify(path: str) -> List[str]:
    """Problems of a checkpoint folder against its manifest (an empty list when it is intact): a missing manifest, an unknown
    schema, missing or extra weight files, wrong sizes or hashes, and tensor or parameter counts that differ."""
    mpath = os.path.join(path, MANIFEST)
    if not os.path.exists(mpath):
        return [f"no {MANIFEST} (a folder without a manifest can be loaded, but cannot be verified)"]
    with open(mpath) as f:
        man = json.load(f)
    if not str(man.get("schema", "")).startswith(SCHEMA):                      # epode.checkpoint/1 and its minor versions (1.x)
        return [f"unknown schema {man.get('schema')!r} (this reader knows {SCHEMA})"]
    bad = []
    listed = {w["file"] for w in man.get("weights", [])}
    for w in man.get("weights", []):
        fp = os.path.join(path, w["file"])
        if not os.path.exists(fp):
            bad.append(f"missing weight file {w['file']}")
        elif os.path.getsize(fp) != w["bytes"]:
            bad.append(f"{w['file']}: {os.path.getsize(fp)} bytes, the manifest says {w['bytes']}")
        elif _sha256(fp) != w["sha256"]:
            bad.append(f"{w['file']}: SHA-256 differs from the manifest")
    extra = sorted(f for f in os.listdir(path) if f.endswith(".safetensors") and f not in listed)
    bad += [f"weight file {f} is not in the manifest" for f in extra]
    if not bad:
        sd = load_state_dict(path)
        if len(sd) != man.get("tensors") or int(sum(v.numel() for v in sd.values())) != man.get("parameters"):
            bad.append("tensor or parameter count differs from the manifest")
    return bad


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
    c.add_argument("--config", help="model configuration JSON to record in the manifest")
    c.add_argument("--step", type=int, help="training step of the checkpoint, recorded in the manifest")
    v = sub.add_parser("verify", help="check a checkpoint folder against its epode_checkpoint.json")
    v.add_argument("dir")
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        problems = verify(a.dir)
        for p in problems:
            print("FAIL " + p)
        if not problems:
            print(f"ok: {a.dir} matches its manifest")
        return 1 if problems else 0
    sd = inference_weights(load_state_dict(a.src, key=a.key, trust_pickle=a.trust_pickle))
    files = save_safetensors(sd, a.out_dir, max_shard_bytes=int(a.max_shard_gb * 2 ** 30))
    config = None
    if a.config:
        with open(a.config) as f:
            config = json.load(f)
    write_manifest(a.out_dir, files, sd, config=config, step=a.step)
    n = sum(v.numel() for v in sd.values())
    print(f"wrote {len(sd)} tensors ({n / 1e9:.2f}B parameters) to {a.out_dir}: {', '.join(files)} and {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
