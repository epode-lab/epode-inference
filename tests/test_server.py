"""epode_infer.server end to end on the tiny CPU model: OpenAI-shaped responses, streaming as server-sent events,
validation errors as 400, and agreement with generate_text."""
import json
import threading
import urllib.error
import urllib.request

import pytest

pytest.importorskip("transformers")

from epode_infer.generation import generate_text  # noqa: E402
from epode_infer.server import serve  # noqa: E402


@pytest.fixture
def server(tiny_model, tiny_tokenizer):
    httpd = serve(tiny_model, tiny_tokenizer, port=0, model_name="tiny", chat_template={
        "user": "w2 {content} ", "assistant": "w3 {content} ", "system": "w4 {content} ", "generation_prompt": "w3", "stop": ["w2"]})
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tiny_model, tiny_tokenizer
    httpd.shutdown()
    httpd.server_close()


def post(url, body, raw=False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode() if raw else json.loads(r.read())


def test_models_and_health(server):
    base, _, _ = server
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        assert json.loads(r.read())["data"][0]["id"] == "tiny"
    with urllib.request.urlopen(base + "/health", timeout=30) as r:
        assert json.loads(r.read()) == {"status": "ok"}


def test_completion_matches_generate_text(server):
    base, model, tok = server
    out = post(base + "/v1/completions", {"model": "tiny", "prompt": ["w5 w6", "w7"], "max_tokens": 6, "temperature": 0})
    assert out["object"] == "text_completion" and len(out["choices"]) == 2
    ref = generate_text(model, tok, ["w5 w6", "w7"], max_new_tokens=6)
    assert [c["text"] for c in out["choices"]] == ref
    assert all(c["finish_reason"] in ("stop", "length") for c in out["choices"])
    u = out["usage"]
    assert u["prompt_tokens"] == 3 and u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]


def test_chat_completion_and_stream(server):
    base, _, _ = server
    body = {"model": "tiny", "messages": [{"role": "user", "content": "w9 w10"}], "max_completion_tokens": 8, "temperature": 0}
    out = post(base + "/v1/chat/completions", body)
    text = out["choices"][0]["message"]["content"]
    assert out["object"] == "chat.completion" and out["choices"][0]["message"]["role"] == "assistant" and "w2" not in text.split()
    raw = post(base + "/v1/chat/completions", dict(body, stream=True), raw=True)
    events = [e[len("data: "):] for e in raw.strip().split("\n\n")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert streamed.strip() == text.strip()


@pytest.mark.parametrize("path, body, message", [
    ("/v1/completions", {"prompt": 5}, "prompt"),
    ("/v1/completions", {"prompt": "w2", "temperature": 7}, "temperature"),
    ("/v1/completions", {"prompt": "w2", "stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ("/v1/completions", {"prompt": "w2", "max_tokens": 0}, "max_tokens"),
    ("/v1/chat/completions", {"messages": [{"role": "robot", "content": "x"}]}, "role"),
])
def test_bad_requests_are_400(server, path, body, message):
    base, _, _ = server
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base + path, body)
    assert e.value.code == 400 and message in json.loads(e.value.read())["error"]["message"]
