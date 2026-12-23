"""epode_infer.checkpoint: safetensors round trips (single file and shards), weights-only loading of .pt files, and the
refusal of pickles that hold other objects unless explicitly trusted."""
import os

import pytest
import torch

pytest.importorskip("safetensors")

from epode_infer.checkpoint import (  # noqa: E402
    UnsafeCheckpointError,
    inference_weights,
    load_state_dict,
    main,
    save_safetensors,
)


class NotATensor:
    pass


def _sd():
    emb = torch.randn(10, 4)
    return {"emb.base.weight": emb, "head.weight": emb, "blocks.0.ffn.load": torch.zeros(3), "mtp_0.w": torch.ones(2),
            "blocks.0.attn.qg.weight": torch.randn(4, 4).to(torch.bfloat16), "norm.weight": torch.ones(4)}


def test_inference_weights_renames_and_drops():
    sd = inference_weights(_sd())
    assert set(sd) == {"emb.weight", "blocks.0.attn.qg.weight", "norm.weight"}


def test_pt_weights_only_and_key(tmp_path):
    sd = _sd()
    p = tmp_path / "ck.pt"
    torch.save({"model": sd, "step": 500, "cfg": {"d": 4}}, p)
    got = load_state_dict(str(p))
    assert set(got) == set(sd) and torch.equal(got["norm.weight"], sd["norm.weight"])
    flat = tmp_path / "flat.pt"
    torch.save(sd, flat)
    assert set(load_state_dict(str(flat))) == set(sd)


def test_pickle_with_other_objects_is_refused_unless_trusted(tmp_path):
    p = tmp_path / "bad.pt"
    torch.save({"model": _sd(), "extra": NotATensor()}, p)
    with pytest.raises(UnsafeCheckpointError, match="--trust-pickle"):
        load_state_dict(str(p))
    assert "norm.weight" in load_state_dict(str(p), trust_pickle=True)


@pytest.mark.parametrize("shard_bytes", [2 ** 40, 200])
def test_safetensors_round_trip(tmp_path, shard_bytes):
    sd = inference_weights(_sd())
    files = save_safetensors(sd, str(tmp_path), max_shard_bytes=shard_bytes)
    assert (len(files) == 1) == (shard_bytes == 2 ** 40)
    if len(files) > 1:
        assert os.path.exists(tmp_path / "model.safetensors.index.json")
    got = load_state_dict(str(tmp_path))
    assert set(got) == set(sd)
    for k in sd:
        assert got[k].dtype == sd[k].dtype and torch.equal(got[k], sd[k])


def test_tied_tensors_are_saved(tmp_path):
    emb = torch.randn(5, 3)
    save_safetensors({"a": emb, "b": emb}, str(tmp_path))
    got = load_state_dict(str(tmp_path / "model.safetensors"))
    assert torch.equal(got["a"], got["b"])


def test_convert_cli(tmp_path, capsys):
    src = tmp_path / "train.pt"
    torch.save({"model": _sd(), "opt": NotATensor()}, src)
    with pytest.raises(UnsafeCheckpointError):
        main(["convert", str(src), str(tmp_path / "out")])
    assert main(["convert", str(src), str(tmp_path / "out"), "--trust-pickle"]) == 0
    assert "wrote 3 tensors" in capsys.readouterr().out
    assert set(load_state_dict(str(tmp_path / "out"))) == {"emb.weight", "blocks.0.attn.qg.weight", "norm.weight"}


def test_missing_folder_content(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_state_dict(str(tmp_path))


def test_manifest_is_written_and_verified(tmp_path):
    import json

    from epode_infer.checkpoint import MANIFEST, SCHEMA, verify

    src, out, cfg = tmp_path / "train.pt", tmp_path / "out", tmp_path / "config.json"
    torch.save({"model": _sd(), "step": 7}, src)
    cfg.write_text(json.dumps({"vocab": 10, "d": 4}))
    assert main(["convert", str(src), str(out), "--config", str(cfg), "--step", "7"]) == 0
    man = json.loads((out / MANIFEST).read_text())
    assert man["schema"] == SCHEMA and man["format"] == "safetensors" and man["config"] == {"vocab": 10, "d": 4} and man["source"] == {"step": 7}
    assert [w["file"] for w in man["weights"]] == ["model.safetensors"] and len(man["weights"][0]["sha256"]) == 64
    assert man["tensors"] == 3 and man["parameters"] == 10 * 4 + 16 + 4 and man["dtypes"] == {"float32": 2, "bfloat16": 1}
    assert verify(str(out)) == [] and main(["verify", str(out)]) == 0
    # a changed weight file, an extra one and a missing manifest are all reported
    data = bytearray((out / "model.safetensors").read_bytes())
    data[-1] ^= 1
    (out / "model.safetensors").write_bytes(bytes(data))
    assert any("SHA-256" in p for p in verify(str(out))) and main(["verify", str(out)]) == 1
    (out / "extra.safetensors").write_bytes(b"x")
    assert any("not in the manifest" in p for p in verify(str(out)))
    (out / MANIFEST).unlink()
    assert "no epode_checkpoint.json" in verify(str(out))[0]


def test_manifest_follows_the_specification(tmp_path):
    """With EPODE_SPECS = the specs/ folder of epode-lab/epode: the manifest the converter writes validates against the schema of
    epode.checkpoint/1. Skipped only when EPODE_SPECS is not set (the cross-repository CI job sets it)."""
    import json

    specs = os.environ.get("EPODE_SPECS")
    if not specs:
        pytest.skip("EPODE_SPECS is not set")
    import jsonschema

    from epode_infer.checkpoint import MANIFEST

    with open(os.path.join(specs, "schemas", "checkpoint-manifest-1.schema.json")) as f:
        schema = json.load(f)
    src, out = tmp_path / "train.pt", tmp_path / "out"
    torch.save({"model": _sd()}, src)
    assert main(["convert", str(src), str(out), "--max-shard-gb", "0.00000001"]) == 0          # shards: several weight files
    man = json.loads((out / MANIFEST).read_text())
    assert len(man["weights"]) > 1 and man["schema"] == schema["title"]
    assert sorted(e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(man)) == []
