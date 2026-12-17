"""bench/record.py runs without a GPU and records no network addresses."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
from record import capture_env, summarize  # noqa: E402


def test_capture_env_without_gpu(monkeypatch):
    monkeypatch.setenv("EPODE_DEPLOY", "1")
    env = capture_env()
    assert env["epode_switches"]["EPODE_DEPLOY"] == "1" and env["python"] and env["utc"].endswith("Z")
    text = json.dumps(env)
    assert "hostname" not in text and "ip" not in {k.lower() for k in env}


def test_summarize():
    s = summarize([3.02, 2.99, 3.05])
    assert s["value"] == 2.99 and s["n"] == 3 and s["median"] == 3.02 and s["spread_pct"] == pytest.approx(1.99, abs=0.01)
    assert summarize([4.0], keep="median") == {"value": 4.0, "stat": "median", "n": 1, "samples": [4.0], "median": 4.0}
    with pytest.raises(ValueError):
        summarize([])
