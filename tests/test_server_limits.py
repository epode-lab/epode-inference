"""Limits of the server, on the tiny CPU model: the default token budget never exceeds the cap; the budget must be an integer; a
request over the admission limit is refused with 503 and Retry-After; a request that waits longer than the timeout gets 504 and, if
it had not started, is never generated."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("transformers")

from epode_infer.server import BadRequest, EpodeServer, serve  # noqa: E402

LAYOUT = {"user": "w2 {content} ", "assistant": "w3 {content} ", "system": "w4 {content} ", "generation_prompt": "w3", "stop": ["w2"]}


def post(url, body):
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


@pytest.fixture
def server(tiny_model, tiny_tokenizer):
    made = []

    def make(**kw):
        httpd = serve(tiny_model, tiny_tokenizer, port=0, model_name="tiny", chat_template=LAYOUT, **kw)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        made.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}", httpd.epode
    yield make
    for h in made:
        h.shutdown()
        h.server_close()


def test_default_budget_respects_the_cap_and_the_budget_must_be_an_integer(tiny_model, tiny_tokenizer):
    srv = EpodeServer(tiny_model, tiny_tokenizer, max_tokens_cap=64)
    assert srv._max_tokens({}, "max_tokens") == 64                       # was 256 whatever the cap
    assert EpodeServer(tiny_model, tiny_tokenizer, max_tokens_cap=4096)._max_tokens({}, "max_tokens") == 256
    assert srv._max_tokens({"max_tokens": 8}, "max_tokens") == 8
    for bad in (True, 3.7, 8.0, "8", 0, 65, [8]):
        with pytest.raises(BadRequest):
            srv._max_tokens({"max_tokens": bad}, "max_tokens")


def test_a_request_over_the_admission_limit_is_refused(server):
    url, srv = server(max_pending=1)
    assert srv.admit()                                                   # one request in flight takes the only slot
    try:
        code, body, headers = post(url, {"prompt": "w5 w6", "max_tokens": 2})
        assert code == 503 and headers.get("Retry-After") == "1" and "capacity" in body["error"]["message"]
    finally:
        srv.release()
    code, body, _ = post(url, {"prompt": "w5 w6", "max_tokens": 2})
    assert code == 200 and srv.in_flight == 0
    with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
        m = json.loads(r.read())
    assert m["errors"]["503"] == 1 and m["max_pending"] == 1 and m["in_flight"] == 0


@pytest.mark.parametrize("seeded", [False, True])
def test_a_request_that_waits_too_long_gets_504_and_is_not_generated(server, seeded):
    url, srv = server(request_timeout_s=0.3)
    srv.lock.acquire()                                                   # the model is busy with something else
    try:
        t0 = time.time()
        body = {"prompt": "w5 w6", "max_tokens": 2, **({"seed": 1} if seeded else {})}
        code, out, _ = post(url, body)
        assert code == 504 and time.time() - t0 < 5
    finally:
        srv.lock.release()
    time.sleep(0.5)                                                      # the batcher picks the cancelled job up and drops it
    assert srv.metrics.batches == 0 and srv.in_flight == 0
    code, _, _ = post(url, {"prompt": "w5 w6", "max_tokens": 2})
    assert code == 200 and srv.metrics.batches == 1


def test_models_list_reports_the_weights_being_served(server):
    url, _ = server(checkpoint={"schema": "epode.checkpoint/1", "sha256": ["a" * 64]})
    with urllib.request.urlopen(url + "/v1/models", timeout=10) as r:
        entry = json.loads(r.read())["data"][0]
    assert entry["id"] == "tiny" and entry["checkpoint"]["sha256"] == ["a" * 64]
    url2, _ = server()
    with urllib.request.urlopen(url2 + "/v1/models", timeout=10) as r:
        assert "checkpoint" not in json.loads(r.read())["data"][0]                # nothing claimed without a verified checkpoint


def test_command_line_refuses_a_checkpoint_that_does_not_match_its_manifest(tmp_path, tiny_model):
    from epode_infer.checkpoint import inference_weights, save_safetensors, write_manifest
    from epode_infer.server import main
    sd = inference_weights(tiny_model.state_dict())
    files = save_safetensors(sd, str(tmp_path))
    write_manifest(str(tmp_path), files, sd, config={"vocab_size": 64})
    (tmp_path / "tokenizer.json").write_text("{}")
    with open(tmp_path / files[0], "r+b") as f:                                   # one byte changed after the manifest was written
        f.seek(100)
        b = f.read(1)
        f.seek(100)
        f.write(bytes([b[0] ^ 1]))
    with pytest.raises(SystemExit):
        main(["--ckpt", str(tmp_path), "--cpu"])


def test_a_stream_that_waits_too_long_gets_a_plain_504(server):
    url, srv = server(request_timeout_s=0.3)
    srv.lock.acquire()
    try:
        t0 = time.time()
        code, body, headers = post(url, {"prompt": "w5 w6", "max_tokens": 2, "stream": True})
        assert code == 504 and "application/json" in headers.get("Content-Type", "") and time.time() - t0 < 5
    finally:
        srv.lock.release()
    assert srv.in_flight == 0


def test_token_counts_and_finish_reason_come_from_the_generation(tiny_model, tiny_tokenizer, server):
    from epode_infer.generation import generate_text
    d = generate_text(tiny_model, tiny_tokenizer, ["w5 w6", "w7"], max_new_tokens=3, details=True)
    assert [x["completion_tokens"] for x in d] == [3, 3] and {x["finish_reason"] for x in d} == {"length"}
    url, _ = server()
    code, body, _ = post(url, {"prompt": "w5 w6", "max_tokens": 3})
    assert code == 200 and body["usage"]["completion_tokens"] == 3 and body["choices"][0]["finish_reason"] == "length"
