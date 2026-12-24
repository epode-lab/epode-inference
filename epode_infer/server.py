"""A small OpenAI-compatible HTTP server for one model on one GPU.

    python -m epode_infer.server --ckpt odyssey15b_safetensors/ --tokenizer tokenizer.json --port 8000

Endpoints (request and response shapes follow the OpenAI API, so standard clients work; the exact subset is written down in
the Inference API specification, epode-lab/epode ``specs/``):

    GET  /v1/models
    POST /v1/completions          prompt (string or list of strings), max_tokens, temperature, top_p, stop, seed, stream
    POST /v1/chat/completions     messages, max_completion_tokens (or max_tokens), temperature, top_p, stop, seed, stream,
                                  tools, tool_choice ("auto" or "none")
    GET  /health
    GET  /metrics                 request, batch, latency and throughput counters (JSON)

Extensions accepted in the request body: top_k, min_p, repetition_penalty, no_repeat_ngram_size, dry_multiplier and
stop_token_ids (token ids that end the reply like the end token, for chat models whose end-of-turn token is not the
tokenizer's end token). ``frequency_penalty`` and ``presence_penalty`` are applied as in the OpenAI definition. Streaming
uses server-sent events ending with ``data: [DONE]``.

Tool calling follows the Hermes convention the Epode chat models are trained on. The function signatures of ``tools`` are
written into the system block inside <tools></tools>; assistant messages may carry ``tool_calls`` and ``tool`` messages
carry results, which are rendered as <tool_call> and <tool_response> blocks; <tool_call> blocks in the model's reply come
back as OpenAI ``tool_calls`` with ``finish_reason: "tool_calls"``. The server does not constrain decoding: whether the
model calls a tool, and whether the call is valid JSON, is up to the model. A reply with a block that cannot be read is
returned as plain text, unchanged. ``tool_choice`` values that would force a call are refused with 400, like every other
field the server knows but does not implement (n > 1, logprobs, a non-text response_format): nothing asked for is
dropped silently.

Concurrency. The model runs one generation at a time. Requests that are not streamed and carry no seed wait up to
``batch_wait_ms`` for others with the same settings (max tokens, sampling, stops) and are generated together as one batch,
up to ``max_batch`` prompts; streamed and seeded requests run on their own. The HTTP server is threaded, so a slow client
does not block the others. ``GET /metrics`` reports requests, errors, batches, latency and time-to-first-token percentiles
and generated tokens per second. Uses only the standard library on top of the model's dependencies.
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

from .generation import generate_text, stream_text
from .sampling import SamplingConfig

MAX_STOP = 4
MAX_STOP_IDS = 16
# A chat layout: one format string per role, the text that opens the reply, and the stop strings that end it. Optional:
# "bos" (text before the first turn) and "assistant_end" (text after an assistant turn of the history).
DEFAULT_CHAT = {"user": "<|user|>\n{content}", "assistant": "<|assistant|>\n{content}", "system": "<|system|>\n{content}",
                "generation_prompt": "<|assistant|>\n", "stop": ["<|user|>", "<|system|>"]}
# The layout the Epode chat models are trained on (the same text as compat/chat_template.jinja in epode-eval gives): a start
# token, and <|reserved_0|> after every assistant turn. Serve it with stop_token_ids 9 0 4 (--chat-format epode sets both).
EPODE_CHAT = dict(DEFAULT_CHAT, bos="<|eot|>", assistant_end="<|reserved_0|>")
EPODE_STOP_IDS = (9, 0, 4)

# Hermes-style tool prompt, byte for byte the text of the training renderer (epode-posttraining, data/ody_chat.py).
TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
              "signatures within <tools></tools> XML tags:\n<tools>")
TOOLS_TAIL = ("\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
              "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


class BadRequest(ValueError):
    pass


class Overloaded(RuntimeError):
    """More requests are in flight than the server admits (HTTP 503 with Retry-After)."""


class RequestTimeout(RuntimeError):
    """A request waited longer than the server's request timeout (HTTP 504); if it had not started, it is never generated."""


def sampling_from_request(body: Dict) -> SamplingConfig:
    def num(name, default, lo=None, hi=None, kind=float):
        v = body.get(name, default)
        if v is None:
            return default
        try:
            v = kind(v)
        except (TypeError, ValueError):
            raise BadRequest(f"{name} must be a number") from None
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise BadRequest(f"{name} must be between {lo} and {hi}")
        return v

    return SamplingConfig(
        temperature=num("temperature", 1.0, 0.0, 2.0),
        top_p=num("top_p", 1.0, 0.0, 1.0) or 1.0,
        top_k=num("top_k", 0, 0, None, int),
        min_p=num("min_p", 0.0, 0.0, 1.0),
        frequency_penalty=num("frequency_penalty", 0.0, -2.0, 2.0),
        presence_penalty=num("presence_penalty", 0.0, -2.0, 2.0),
        repetition_penalty=num("repetition_penalty", 1.0, 0.01, 10.0),
        no_repeat_ngram=num("no_repeat_ngram_size", 0, 0, None, int),
        dry_multiplier=num("dry_multiplier", 0.0, 0.0, 10.0),
    )


def stops_from_request(body: Dict) -> List[str]:
    stop = body.get("stop")
    if stop is None:
        return []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
        raise BadRequest("stop must be a string or a list of strings")
    if len(stop) > MAX_STOP:
        raise BadRequest(f"at most {MAX_STOP} stop sequences")
    return [s for s in stop if s]


def stop_ids_from_request(body: Dict, default: Tuple[int, ...] = ()) -> Tuple[int, ...]:
    ids = body.get("stop_token_ids")
    if ids is None:
        return tuple(default)
    if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in ids):
        raise BadRequest("stop_token_ids must be a list of token ids")
    if len(ids) > MAX_STOP_IDS:
        raise BadRequest(f"at most {MAX_STOP_IDS} stop_token_ids")
    return tuple(ids)


def check_supported(body: Dict) -> None:
    """Refuse what the server knows but does not implement, instead of answering as if it had been done."""
    if body.get("n") not in (None, 1):
        raise BadRequest("n must be 1")
    if body.get("logprobs") or body.get("top_logprobs"):
        raise BadRequest("logprobs are not supported")
    fmt = body.get("response_format")
    if fmt is not None and not (isinstance(fmt, dict) and fmt.get("type") in (None, "text")):
        raise BadRequest("response_format other than text is not supported")


def tools_from_request(body: Dict) -> Optional[List[Dict]]:
    """The function definitions to show the model, or None (no tools, or tool_choice "none")."""
    tools, choice = body.get("tools"), body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise BadRequest('tool_choice must be "auto" or "none": this server cannot force a tool call')
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise BadRequest("tools must be a list")
    for t in tools:
        if not isinstance(t, dict) or t.get("type", "function") != "function":
            raise BadRequest("each tool must be an object of type function")
        fn = t.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise BadRequest("each tool needs a function with a name")
    return list(tools) if tools and choice != "none" else None


def _text(content, what: str) -> str:
    """Message content as one string: a string, or OpenAI text parts joined."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str)
                                         for c in content):
        return "".join(c["text"] for c in content)
    raise BadRequest(f"{what} needs string content (or text parts)")


def check_messages(messages) -> List[Dict]:
    """Validated copies of the messages: roles system, user, assistant and tool; an assistant message may carry tool_calls
    instead of (or after) its text."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")
    out = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else None
        if role in ("system", "user"):
            out.append({"role": role, "content": _text(m.get("content"), f"a {role} message")})
        elif role == "tool":
            out.append({"role": "tool", "content": _text(m.get("content"), "a tool message")})
        elif role == "assistant":
            calls = m.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                raise BadRequest("tool_calls must be a list")
            norm = []
            for c in calls or []:
                fn = c.get("function") if isinstance(c, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    raise BadRequest("each tool call needs a function with a name")
                args = fn.get("arguments", {})
                if not isinstance(args, (str, dict)):
                    raise BadRequest("tool call arguments must be a JSON string or an object")
                norm.append({"id": c.get("id"), "type": "function", "function": {"name": fn["name"], "arguments": args}})
            content = m.get("content")
            text = "" if content is None and norm else _text(content, "an assistant message without tool_calls")
            out.append({"role": "assistant", "content": text, **({"tool_calls": norm} if norm else {})})
        else:
            raise BadRequest("each message needs a role (system, user, assistant or tool)")
    return out


def tool_call_text(calls: List[Dict]) -> str:
    def one(c):
        fn = c["function"]
        args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], ensure_ascii=False)
        return '<tool_call>\n{"name": "' + fn["name"] + '", "arguments": ' + (args or "{}") + "}\n</tool_call>"
    return "\n".join(one(c) for c in calls)


def render_builtin(messages: List[Dict], tools: Optional[List[Dict]], template: Dict) -> str:
    """Prompt text in a layout dict (DEFAULT_CHAT, EPODE_CHAT or the caller's), with tools in the Hermes convention."""
    msgs, system = list(messages), ""
    if msgs and msgs[0]["role"] == "system":
        system, msgs = msgs[0]["content"], msgs[1:]
    if tools:
        system = (system + "\n\n" if system else "") + TOOLS_HEAD + "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools) + TOOLS_TAIL
    parts = [template.get("bos", "")]
    if system:
        parts.append(template["system"].format(content=system))
    k = 0
    while k < len(msgs):
        m = msgs[k]
        if m["role"] == "assistant":
            text, calls = m["content"], m.get("tool_calls") or []
            if calls:
                text += ("\n" if text else "") + tool_call_text(calls)
            parts.append(template["assistant"].format(content=text) + template.get("assistant_end", ""))
            k += 1
        elif m["role"] == "tool":                             # consecutive results are one user turn
            seg = []
            while k < len(msgs) and msgs[k]["role"] == "tool":
                seg.append("<tool_response>\n" + msgs[k]["content"] + "\n</tool_response>")
                k += 1
            parts.append(template["user"].format(content="\n".join(seg)))
        else:
            parts.append(template[m["role"]].format(content=m["content"]))
            k += 1
    return "".join(parts) + template["generation_prompt"]


def render_chat(messages: List[Dict], tokenizer, template: Dict, tools: Optional[List[Dict]] = None) -> Tuple[str, List[str]]:
    """Prompt text for a chat request, and the stop strings that end the assistant's turn. A tokenizer that has its own
    chat template renders the request (tools included, if the template takes them); otherwise the layout dict does."""
    msgs = check_messages(messages)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(msgs, tools=tools or None, tokenize=False, add_generation_prompt=True), []
    return render_builtin(msgs, tools, template), list(template["stop"])


def parse_tool_calls(text: str) -> Tuple[str, Optional[List[Dict]]]:
    """(text without its <tool_call> blocks, the calls as [{"name", "arguments"}]) of a reply. Returns (text, None), text
    unchanged, when there is no block, when a block is not a JSON object with a string name and an arguments object, or
    when a <tool_call> is left open: the client then sees exactly what the model wrote."""
    blocks = TOOL_CALL.findall(text)
    if not blocks or "<tool_call>" in TOOL_CALL.sub("", text):
        return text, None
    calls = []
    for b in blocks:
        try:
            d = json.loads(b)
        except ValueError:
            return text, None
        if not isinstance(d, dict) or not isinstance(d.get("name"), str) or not isinstance(d.get("arguments", {}), dict):
            return text, None
        calls.append({"name": d["name"], "arguments": d.get("arguments", {})})
    return TOOL_CALL.sub("", text).strip(), calls


def assistant_message(text: str, finish: str, want_calls: bool) -> Tuple[Dict, str]:
    """The response message and finish reason of one reply; tool calls are read only when the request offered tools."""
    content, calls = parse_tool_calls(text) if want_calls else (text, None)
    if not calls:
        return {"role": "assistant", "content": text}, finish
    tc = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
           "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]
    return {"role": "assistant", "content": content or None, "tool_calls": tc}, "tool_calls"


def _pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4)


class Metrics:
    """Counters behind GET /metrics. Latencies are kept for the last `window` requests."""

    def __init__(self, window: int = 2048):
        self.lock, self.t0, self.window = threading.Lock(), time.time(), window
        self.requests = {"completions": 0, "chat": 0}
        self.errors = {"400": 0, "404": 0, "500": 0}
        self.streams = self.batches = self.batched_prompts = self.prompt_tokens = self.completion_tokens = 0
        self.latency: List[float] = []
        self.ttft: List[float] = []
        self.gen_seconds = 0.0

    def request(self, kind: str, seconds: float, prompt_tokens: int, completion_tokens: int, ttft: Optional[float] = None, stream=False):
        with self.lock:
            self.requests[kind] += 1
            self.streams += bool(stream)
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.latency = (self.latency + [seconds])[-self.window:]
            if ttft is not None:
                self.ttft = (self.ttft + [ttft])[-self.window:]

    def error(self, code: int):
        with self.lock:
            self.errors[str(code)] = self.errors.get(str(code), 0) + 1

    def batch(self, prompts: int, seconds: float):
        with self.lock:
            self.batches += 1
            self.batched_prompts += prompts
            self.gen_seconds += seconds

    def snapshot(self, queued: int = 0) -> Dict:
        with self.lock:
            lat, ttft = list(self.latency), list(self.ttft)
            return {"uptime_s": round(time.time() - self.t0, 1), "requests": dict(self.requests), "streams": self.streams, "errors": dict(self.errors),
                    "queued": queued, "batches": self.batches, "mean_batch": round(self.batched_prompts / self.batches, 2) if self.batches else None,
                    "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                    "generated_tokens_per_s": round(self.completion_tokens / self.gen_seconds, 2) if self.gen_seconds else None,
                    "latency_s": {"p50": _pct(lat, 0.5), "p90": _pct(lat, 0.9), "p99": _pct(lat, 0.99), "n": len(lat)},
                    "time_to_first_token_s": {"p50": _pct(ttft, 0.5), "p90": _pct(ttft, 0.9), "n": len(ttft)}}


class _Job:
    __slots__ = ("prompts", "key", "args", "done", "result", "error", "cancelled")

    def __init__(self, prompts, key, args):
        self.prompts, self.key, self.args, self.done, self.result, self.error = prompts, key, args, threading.Event(), None, None
        self.cancelled = False                     # set when the request timed out before it was generated: the batcher skips it


class EpodeServer:
    def __init__(self, model, tokenizer, model_name: str = "epode", chat_template: Optional[Dict] = None, max_tokens_cap: int = 4096,
                 stop_token_ids: Tuple[int, ...] = (), max_batch: int = 32, batch_wait_ms: float = 5.0, max_pending: int = 64,
                 request_timeout_s: float = 600.0, checkpoint: Optional[Dict] = None):
        """chat_template: a layout dict (see DEFAULT_CHAT); a tokenizer with its own Jinja chat_template takes precedence.
        stop_token_ids: applied to every request that does not send its own. max_batch, batch_wait_ms: batching of concurrent
        requests (max_batch=1 serves them one at a time). max_pending: requests admitted at once (waiting or generating); one more
        is refused with HTTP 503 instead of queueing without bound. request_timeout_s: how long a request may wait for its turn
        and its result (HTTP 504 after that; a request that had not started is skipped, one that had started finishes its batch).
        checkpoint: {"sha256": [...], "schema": ...} of the weights being served, listed on GET /v1/models so that clients can tell
        which weights answered (only pass what was verified against the files)."""
        self.model, self.tokenizer, self.name = model, tokenizer, model_name
        self.checkpoint = dict(checkpoint) if checkpoint else None
        self.template = chat_template or DEFAULT_CHAT
        self.cap = max_tokens_cap
        self.max_pending, self.timeout = max(1, int(max_pending)), float(request_timeout_s)
        self._slots = threading.BoundedSemaphore(self.max_pending)
        self._in_flight, self._flight_lock = 0, threading.Lock()
        self.stop_ids = tuple(stop_token_ids)
        self.lock = threading.Lock()
        self.max_batch, self.wait = max(1, int(max_batch)), max(0.0, batch_wait_ms) / 1000.0
        self.metrics = Metrics()
        # a fast tokenizer must not be used by two threads at once ("Already borrowed"): the model's copy is used only under
        # self.lock (generation), and token counting in the request threads has its own copy and lock
        try:
            import copy

            self._count_tok = copy.deepcopy(tokenizer)
        except Exception:
            self._count_tok = tokenizer
        self._count_lock = threading.Lock() if self._count_tok is not tokenizer else self.lock
        self.jobs: "queue.Queue[_Job]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._worker_lock = threading.Lock()

    def admit(self) -> bool:
        """Take a request slot if one is free (never waits)."""
        if not self._slots.acquire(blocking=False):
            return False
        with self._flight_lock:
            self._in_flight += 1
        return True

    def release(self):
        with self._flight_lock:
            self._in_flight -= 1
        self._slots.release()

    @property
    def in_flight(self) -> int:
        return self._in_flight

    def _max_tokens(self, body: Dict, *keys: str) -> int:
        """The token budget of a request: an integer (not a boolean, a fraction or a string) from 1 to the server's cap; without one,
        256 or the cap if that is lower."""
        for k in keys:
            if body.get(k) is not None:
                n = body[k]
                if isinstance(n, bool) or not isinstance(n, int):
                    raise BadRequest(f"{k} must be an integer")
                if not 1 <= n <= self.cap:
                    raise BadRequest(f"{k} must be between 1 and {self.cap}")
                return n
        return min(256, self.cap)

    def _count(self, text: str) -> int:
        if not text:
            return 0
        with self._count_lock:
            return len(self._count_tok(text, add_special_tokens=False)["input_ids"])

    def complete(self, body: Dict):
        prompts = body.get("prompt")
        prompts = [prompts] if isinstance(prompts, str) else prompts
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
            raise BadRequest("prompt must be a string or a non-empty list of strings")
        check_supported(body)
        return prompts, self._max_tokens(body, "max_tokens"), sampling_from_request(body), stops_from_request(body)

    def chat(self, body: Dict):
        """(prompt, max tokens, sampling, stop strings, whether tool calls are to be read from the reply)."""
        check_supported(body)
        tools = tools_from_request(body)
        prompt, extra_stop = render_chat(body.get("messages"), self.tokenizer, self.template, tools)
        stops = stops_from_request(body)
        return (prompt, self._max_tokens(body, "max_completion_tokens", "max_tokens"), sampling_from_request(body), (stops + extra_stop),
                bool(tools))

    def _generate(self, prompts, max_tokens, cfg, stops, seed, stop_ids, wait=None):
        if not self.lock.acquire(timeout=-1 if wait is None else max(0.0, wait)):
            raise RequestTimeout(f"the request waited more than {self.timeout:g} s for the model")
        try:
            return self._generate_locked(prompts, max_tokens, cfg, stops, seed, stop_ids)
        finally:
            self.lock.release()

    def _generate_locked(self, prompts, max_tokens, cfg, stops, seed, stop_ids):
        t0 = time.time()
        out = generate_text(self.model, self.tokenizer, prompts, max_new_tokens=max_tokens, sampling=cfg, stop=stops, seed=seed,
                            stop_token_ids=stop_ids, details=True)
        self.metrics.batch(len(prompts), time.time() - t0)
        return [(d["text"], d["finish_reason"], d["completion_tokens"]) for d in out]    # from the generation, not a re-count of the text

    def run(self, prompts: List[str], max_tokens: int, cfg: SamplingConfig, stops: List[str], seed, stop_ids: Tuple[int, ...] = ()):
        """Returns [(text, finish_reason, completion_tokens)]: "stop" when a stop string or an end token ended the text, "length" when
        the token limit did; the token count is what the model generated.
        Unseeded requests go through the batcher; seeded ones (whose result must not depend on other requests) run alone."""
        args = (max_tokens, cfg, list(stops), None, tuple(stop_ids))
        if seed is not None or self.max_batch == 1:
            return self._generate(prompts, max_tokens, cfg, stops, seed, stop_ids, wait=self.timeout)
        job = _Job(list(prompts), (max_tokens, repr(cfg), tuple(stops), tuple(stop_ids)), args)
        self._start_worker()
        self.jobs.put(job)
        if not job.done.wait(self.timeout):
            job.cancelled = True
            raise RequestTimeout(f"no result within {self.timeout:g} s")
        if job.error is not None:
            raise job.error
        return job.result

    def _start_worker(self):
        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._batch_loop, name="epode-batcher", daemon=True)
                self._worker.start()

    def _batch_loop(self):
        held: List[_Job] = []                                # jobs taken from the queue that did not fit the last batch
        while True:
            first = held.pop(0) if held else self.jobs.get()
            if first.cancelled:                              # its client has stopped waiting: do not generate it
                first.done.set()
                continue
            group, n = [first], len(first.prompts)
            deadline = time.time() + self.wait
            while n < self.max_batch:
                rest = [j for j in held if j.key == first.key]
                if rest:
                    j = rest[0]
                    held.remove(j)
                else:
                    left = deadline - time.time()
                    if left <= 0:
                        break
                    try:
                        j = self.jobs.get(timeout=left)
                    except queue.Empty:
                        break
                    if j.cancelled:
                        j.done.set()
                        continue
                    if j.key != first.key:
                        held.append(j)
                        continue
                if n + len(j.prompts) > self.max_batch:
                    held.insert(0, j)
                    break
                group.append(j)
                n += len(j.prompts)
            with self.lock:                                  # waiting for the model; a job that timed out meanwhile is dropped here
                live = [j for j in group if not j.cancelled]
                try:
                    if live:
                        out = self._generate_locked([p for j in live for p in j.prompts], *first.args)
                        k = 0
                        for j in live:
                            j.result, k = out[k:k + len(j.prompts)], k + len(j.prompts)
                except BaseException as e:                   # every waiting request gets the error, the worker keeps going
                    for j in live:
                        j.error = e
            for j in group:
                j.done.set()

    def stream(self, prompt: str, max_tokens: int, cfg: SamplingConfig, stops: List[str], seed, stop_ids: Tuple[int, ...] = (), details=None):
        """Pieces of one completion; waits at most the request timeout for the model (RequestTimeout before any piece)."""
        if not self.lock.acquire(timeout=self.timeout):
            raise RequestTimeout(f"the request waited more than {self.timeout:g} s for the model")
        try:
            yield from self.stream_locked(prompt, max_tokens, cfg, stops, seed, stop_ids, details)
        finally:
            self.lock.release()

    def stream_locked(self, prompt, max_tokens, cfg, stops, seed, stop_ids=(), details=None):
        """stream() for a caller that already holds self.lock; no wait for a piece is longer than the request timeout."""
        yield from stream_text(self.model, self.tokenizer, prompt, max_new_tokens=max_tokens, sampling=cfg, stop=stops, seed=seed,
                               timeout=self.timeout, stop_token_ids=stop_ids, details=details)


def _handler(srv: EpodeServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):            # quiet by default
            pass

        def _json(self, code: int, obj: Dict, headers: Optional[Dict] = None):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, msg: str, headers: Optional[Dict] = None):
            srv.metrics.error(code)
            self._json(code, {"error": {"message": msg, "type": "invalid_request_error" if code == 400 else "server_error"}}, headers)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path == "/metrics":
                return self._json(200, dict(srv.metrics.snapshot(srv.jobs.qsize()), in_flight=srv.in_flight, max_pending=srv.max_pending))
            if self.path == "/v1/models":
                entry = {"id": srv.name, "object": "model", "owned_by": "epode"}
                if srv.checkpoint:
                    entry["checkpoint"] = srv.checkpoint
                return self._json(200, {"object": "list", "data": [entry]})
            self._error(404, "not found")

        def do_POST(self):
            t_start = time.time()
            admitted = False
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise BadRequest("the request body must be a JSON object")
                want_calls = False
                if self.path == "/v1/completions":
                    prompts, mt, cfg, stops = srv.complete(body)
                    chat = False
                elif self.path == "/v1/chat/completions":
                    prompt, mt, cfg, stops, want_calls = srv.chat(body)
                    prompts, chat = [prompt], True
                else:
                    return self._error(404, "not found")
                seed = body.get("seed")
                stop_ids = stop_ids_from_request(body, srv.stop_ids)
                if not srv.admit():                     # bounded: refuse now instead of queueing without limit
                    return self._error(503, f"the server is at capacity ({srv.max_pending} requests in flight); retry later",
                                       {"Retry-After": "1"})
                admitted = True
                if body.get("stream"):
                    if len(prompts) != 1:
                        raise BadRequest("streaming takes one prompt")
                    return self._stream(prompts[0], mt, cfg, stops, seed, chat, stop_ids, want_calls, t_start)
                results = srv.run(prompts, mt, cfg, stops, seed, stop_ids)
            except BadRequest as e:
                return self._error(400, str(e))
            except RequestTimeout as e:
                return self._error(504, str(e))
            except json.JSONDecodeError:
                return self._error(400, "the request body is not valid JSON")
            except Exception as e:                       # never leak a traceback to the client
                return self._error(500, f"{type(e).__name__}")
            finally:
                if admitted:
                    srv.release()
            rid, now = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}", int(time.time())
            p_tok = sum(srv._count(p) for p in prompts)
            c_tok = sum(n for _, _, n in results)
            usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}
            srv.metrics.request("chat" if chat else "completions", time.time() - t_start, p_tok, c_tok)
            if chat:
                choices = []
                for i, (t, r, _) in enumerate(results):
                    msg, finish = assistant_message(t, r, want_calls)
                    choices.append({"index": i, "message": msg, "finish_reason": finish})
                return self._json(200, {"id": rid, "object": "chat.completion", "created": now, "model": srv.name,
                                        "choices": choices, "usage": usage})
            choices = [{"index": i, "text": t, "finish_reason": r, "logprobs": None} for i, (t, r, _) in enumerate(results)]
            self._json(200, {"id": rid, "object": "text_completion", "created": now, "model": srv.name, "choices": choices, "usage": usage})

        def _stream(self, prompt, mt, cfg, stops, seed, chat, stop_ids=(), want_calls=False, t_start=None):
            """Streams one completion. Every wait (for the model, or for the whole reply when tools are on) ends before the
            response headers are sent, so a request that times out gets a plain 504, never a broken stream."""
            t_start = t_start or time.time()
            whole = None
            if want_calls:
                whole = srv.run([prompt], mt, cfg, stops, seed, stop_ids)[0]       # RequestTimeout -> 504 in do_POST
            elif not srv.lock.acquire(timeout=srv.timeout):
                raise RequestTimeout(f"the request waited more than {srv.timeout:g} s for the model")
            try:
                return self._send_stream(prompt, mt, cfg, stops, seed, chat, stop_ids, want_calls, t_start, whole)
            finally:
                if not want_calls:
                    srv.lock.release()

        def _send_stream(self, prompt, mt, cfg, stops, seed, chat, stop_ids, want_calls, t_start, whole):
            first = [None]
            details = {}
            rid, now = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}", int(time.time())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            obj = "chat.completion.chunk" if chat else "text_completion"

            def send(payload):
                self.wfile.write(b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()

            def chunk(delta_text=None, finish=None, role=False, calls=None):
                if chat:
                    delta = {"role": "assistant"} if role else ({"content": delta_text} if delta_text is not None else {})
                    if calls:
                        delta = {"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]}
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                else:
                    choice = {"index": 0, "text": delta_text or "", "finish_reason": finish}
                return {"id": rid, "object": obj, "created": now, "model": srv.name, "choices": [choice]}

            produced = []
            if chat:
                send(chunk(role=True))
            try:
                if want_calls:
                    # with tools the reply is generated whole and then sent: whether a piece of text is an answer or the
                    # start of a call is only known at the end, and a call is sent as one complete tool_calls delta
                    text, finish, ntok = whole
                    details.update(completion_tokens=ntok)
                    msg, finish = assistant_message(text, finish, True)
                    first[0] = time.time() - t_start
                    if msg.get("content"):
                        send(chunk(msg["content"]))
                    if msg.get("tool_calls"):
                        send(chunk(calls=msg["tool_calls"]))
                    send(chunk(None, finish))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    produced.append(text)
                else:
                    t_gen = time.time()
                    for piece in srv.stream_locked(prompt, mt, cfg, stops, seed, stop_ids, details):
                        if first[0] is None:
                            first[0] = time.time() - t_start
                        produced.append(piece)
                        send(chunk(piece))
                    srv.metrics.batch(1, time.time() - t_gen)
                    finish = details.get("finish_reason", "stop")                     # from the generation itself
                    send(chunk(None, finish))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            srv.metrics.request("chat" if chat else "completions", time.time() - t_start, srv._count(prompt),
                                details.get("completion_tokens", srv._count("".join(produced))),
                                ttft=first[0], stream=True)
            self.close_connection = True

    return Handler


class _Server(ThreadingHTTPServer):
    # the standard library listens with a backlog of 5 connections: more clients connecting at once are reset by the kernel
    request_queue_size = 256


def serve(model, tokenizer, host: str = "127.0.0.1", port: int = 8000, **kw) -> ThreadingHTTPServer:
    """Create the server (not started); call ``serve_forever()`` on it, or run it in a thread. ``httpd.epode`` is its EpodeServer."""
    srv = EpodeServer(model, tokenizer, **kw)
    httpd = _Server((host, port), _handler(srv))
    httpd.epode = srv
    httpd.daemon_threads = True
    return httpd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_infer.server")
    ap.add_argument("--ckpt", required=True, help="safetensors file or folder (or a .pt checkpoint, weights-only load)")
    ap.add_argument("--config", help="model config JSON (default: the config in the folder's epode_checkpoint.json, else the Odyssey 15B "
                                     "config shipped with the package)")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: tokenizer.json in the checkpoint folder)")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU in float32, no GPU: for small models such as Tiny Epode")
    ap.add_argument("--no-verify", action="store_true", help="do not check the folder against its epode_checkpoint.json (reads every weight "
                                                             "file once); the server then reports no weights identity")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only behind your own access control")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--name", default="odyssey-15b")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--chat-format", choices=("default", "epode"), default="default",
                    help="chat layout: default, or epode = the layout of the Epode chat models (start token, <|reserved_0|> after "
                         "assistant turns, stop token ids 9 0 4)")
    ap.add_argument("--chat-template", help="a Jinja chat template file (for example compat/chat_template.jinja of epode-eval); replaces --chat-format")
    ap.add_argument("--stop-token-ids", default=None, help="comma-separated token ids that end a reply, for requests that send none")
    ap.add_argument("--max-batch", type=int, default=32, help="prompts generated together from concurrent requests (1 = one at a time)")
    ap.add_argument("--batch-wait-ms", type=float, default=5.0, help="how long a request waits for others to batch with")
    ap.add_argument("--max-pending", type=int, default=64, help="requests admitted at once; one more gets HTTP 503 with Retry-After")
    ap.add_argument("--request-timeout", type=float, default=600.0, help="seconds a request may wait for its result (then HTTP 504)")
    a = ap.parse_args(argv)
    import os

    from .load import load_odyssey

    cfg = a.config
    manifest = os.path.join(a.ckpt, "epode_checkpoint.json")
    if cfg is None and os.path.isfile(manifest):
        with open(manifest) as f:
            cfg = json.load(f).get("config")
    if cfg is None:
        cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_odyssey15b.json")
    tokenizer = a.tokenizer or os.path.join(a.ckpt, "tokenizer.json")
    if not os.path.isfile(tokenizer):
        ap.error(f"no tokenizer: pass --tokenizer (there is no {tokenizer})")
    checkpoint = None
    if os.path.isfile(manifest) and not a.no_verify:               # the weights' identity, checked against the files, for /v1/models
        from .checkpoint import verify
        problems = verify(a.ckpt)
        if problems:
            ap.error("the checkpoint does not match its manifest: " + "; ".join(problems[:3]) + " (or pass --no-verify)")
        with open(manifest) as f:
            man = json.load(f)
        checkpoint = {"schema": man.get("schema"), "sha256": [w["sha256"] for w in man.get("weights", [])]}
    model, tok = load_odyssey(a.ckpt, cfg, tokenizer, cpu=a.cpu)
    if a.chat_template:
        with open(a.chat_template) as f:
            tok.chat_template = f.read()
    stop_ids = tuple(int(x) for x in a.stop_token_ids.split(",")) if a.stop_token_ids else (EPODE_STOP_IDS if a.chat_format == "epode" else ())
    httpd = serve(model, tok, a.host, a.port, model_name=a.name, max_tokens_cap=a.max_tokens,
                  chat_template=EPODE_CHAT if a.chat_format == "epode" else None, stop_token_ids=stop_ids, max_batch=a.max_batch,
                  batch_wait_ms=a.batch_wait_ms, max_pending=a.max_pending, request_timeout_s=a.request_timeout, checkpoint=checkpoint)
    print(f"serving {a.name} on http://{a.host}:{a.port}/v1", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
