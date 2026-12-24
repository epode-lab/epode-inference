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
