"""Concurrent requests on the tiny CPU model: no reply is lost or mixed up, concurrent unseeded requests are batched and finish
faster than one at a time, seeded and streamed requests are unaffected, a failing batch fails each of its requests, and
GET /metrics counts it all."""
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("transformers")

from epode_infer.generation import generate_text  # noqa: E402
from epode_infer.server import EpodeServer, serve  # noqa: E402

LAYOUT = {"user": "w2 {content} ", "assistant": "w3 {content} ", "system": "w4 {content} ", "generation_prompt": "w3", "stop": ["w2"]}
PROMPTS = [" ".join(f"w{5 + (i * 7 + j) % 50}" for j in range(1 + i % 6)) for i in range(32)]


def post(url, body, raw=False):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode() if raw else json.loads(r.read())


@pytest.fixture
def make_server(tiny_model, tiny_tokenizer):
    made = []

    def make(**kw):
        httpd = serve(tiny_model, tiny_tokenizer, port=0, model_name="tiny", chat_template=LAYOUT, **kw)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        made.append(httpd)
        return f"http://127.0.0.1:{httpd.server_address[1]}"
    yield make
    for h in made:
        h.shutdown()
        h.server_close()


def streamed_text(raw):
    events = [e[len("data: "):] for e in raw.strip().split("\n\n")]
    assert events[-1] == "[DONE]"
    return "".join(json.loads(e)["choices"][0].get("text", "") for e in events[:-1])


def test_32_concurrent_requests_are_neither_lost_nor_mixed(make_server, tiny_model, tiny_tokenizer):
    base = make_server(max_batch=32, batch_wait_ms=50)
    ref = [generate_text(tiny_model, tiny_tokenizer, p, max_new_tokens=8)[0] for p in PROMPTS]

    def one(i):
        body = {"prompt": PROMPTS[i], "max_tokens": 8, "temperature": 0}
        if i % 4 == 3:                                               # every fourth request is streamed
            return i, streamed_text(post(base + "/v1/completions", dict(body, stream=True), raw=True))
        return i, post(base + "/v1/completions", body)["choices"][0]["text"]
    with ThreadPoolExecutor(32) as ex:
        got = dict(ex.map(one, range(32)))
    assert len(got) == 32
    for i in range(32):
        assert got[i].strip() == ref[i].strip(), (i, PROMPTS[i])
    m = json.loads(urllib.request.urlopen(base + "/metrics", timeout=30).read())
    assert m["requests"]["completions"] == 32 and m["streams"] == 8 and m["errors"]["500"] == 0
    assert m["mean_batch"] > 1                                       # concurrent unseeded requests were generated together
    assert m["latency_s"]["n"] == 32 and m["time_to_first_token_s"]["n"] == 8 and m["completion_tokens"] > 0


def test_batching_is_faster_than_one_at_a_time(make_server):
    def wall(url, n=24):
        body = {"prompt": "w5 w6 w7", "max_tokens": 24, "temperature": 0}
        post(url + "/v1/completions", body)                          # warm up
        t0 = time.time()
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(lambda _: post(url + "/v1/completions", body), range(n)))
        return time.time() - t0
    serial = wall(make_server(max_batch=1))
    batched = wall(make_server(max_batch=32, batch_wait_ms=30))
    assert batched < serial, (batched, serial)


def test_seeded_requests_do_not_depend_on_other_requests(make_server):
    base = make_server(max_batch=32, batch_wait_ms=50)
    body = {"prompt": "w9 w10", "max_tokens": 10, "temperature": 1.0, "seed": 7}
    alone = post(base + "/v1/completions", body)["choices"][0]["text"]
    with ThreadPoolExecutor(8) as ex:
        texts = list(ex.map(lambda i: post(base + "/v1/completions", body if i % 2 else {"prompt": "w11", "max_tokens": 10, "temperature": 0})
                            ["choices"][0]["text"], range(8)))
    assert [t for i, t in enumerate(texts) if i % 2] == [alone] * 4


def test_a_failing_batch_fails_every_request_in_it(tiny_model, tiny_tokenizer, monkeypatch):
    srv = EpodeServer(tiny_model, tiny_tokenizer, max_batch=8, batch_wait_ms=50)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("out of memory")
    monkeypatch.setattr("epode_infer.server.generate_text", boom)
    from epode_infer.sampling import SamplingConfig
    errors = []

    def one(_):
        try:
            srv.run(["w5"], 4, SamplingConfig(temperature=0.0), [], None)
        except RuntimeError as e:
            errors.append(str(e))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(one, range(4)))
    assert errors == ["out of memory"] * 4 and len(calls) <= 4
    monkeypatch.undo()
    assert srv.run(["w5"], 4, SamplingConfig(temperature=0.0), [], None)        # the batcher is still alive
