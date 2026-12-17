"""A small OpenAI-compatible HTTP server for one model on one GPU.

    python -m epode_infer.server --ckpt odyssey15b_safetensors/ --tokenizer tokenizer.json --port 8000

Endpoints (request and response shapes follow the OpenAI API, so standard clients work):

    GET  /v1/models
    POST /v1/completions          prompt (string or list of strings), max_tokens, temperature, top_p, stop, seed, stream
    POST /v1/chat/completions     messages, max_completion_tokens (or max_tokens), temperature, top_p, stop, seed, stream
    GET  /health

Extensions accepted in the request body: top_k, min_p, repetition_penalty, no_repeat_ngram_size, dry_multiplier.
``frequency_penalty`` and ``presence_penalty`` are applied as in the OpenAI definition. Streaming uses server-sent events
ending with ``data: [DONE]``.

Requests are served one at a time (the model is not shared between threads); the server itself is threaded so that a
slow client does not block the listener. Uses only the standard library on top of the model's dependencies.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

from .generation import generate_text, stream_text
from .sampling import SamplingConfig

MAX_STOP = 4
DEFAULT_CHAT = {"user": "<|user|>\n{content}", "assistant": "<|assistant|>\n{content}", "system": "<|system|>\n{content}",
                "generation_prompt": "<|assistant|>\n", "stop": ["<|user|>", "<|system|>"]}


class BadRequest(ValueError):
    pass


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


def render_chat(messages: List[Dict], tokenizer, template: Dict) -> Tuple[str, List[str]]:
    """Prompt text for a chat request, and the stop strings that end the assistant's turn."""
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str):
            raise BadRequest("each message needs a role (system, user or assistant) and string content")
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True), []
    parts = [template[m["role"]].format(content=m["content"]) for m in messages]
    return "".join(parts) + template["generation_prompt"], list(template["stop"])


class EpodeServer:
    def __init__(self, model, tokenizer, model_name: str = "epode", chat_template: Optional[Dict] = None, max_tokens_cap: int = 4096):
        self.model, self.tokenizer, self.name = model, tokenizer, model_name
        self.template = chat_template or DEFAULT_CHAT
        self.cap = max_tokens_cap
        self.lock = threading.Lock()

    def _max_tokens(self, body: Dict, *keys: str) -> int:
        for k in keys:
            if body.get(k) is not None:
                try:
                    n = int(body[k])
                except (TypeError, ValueError):
                    raise BadRequest(f"{k} must be an integer") from None
                if not 1 <= n <= self.cap:
                    raise BadRequest(f"{k} must be between 1 and {self.cap}")
                return n
        return 256

    def _count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"]) if text else 0

    def complete(self, body: Dict):
        prompts = body.get("prompt")
        prompts = [prompts] if isinstance(prompts, str) else prompts
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
            raise BadRequest("prompt must be a string or a non-empty list of strings")
        return prompts, self._max_tokens(body, "max_tokens"), sampling_from_request(body), stops_from_request(body)

    def chat(self, body: Dict):
        prompt, extra_stop = render_chat(body.get("messages"), self.tokenizer, self.template)
        stops = stops_from_request(body)
        return prompt, self._max_tokens(body, "max_completion_tokens", "max_tokens"), sampling_from_request(body), (stops + extra_stop)

    def run(self, prompts: List[str], max_tokens: int, cfg: SamplingConfig, stops: List[str], seed):
        """Returns [(text, finish_reason)]: "stop" when a stop string or the end token ended the text, else "length"."""
        with self.lock:
            texts = generate_text(self.model, self.tokenizer, prompts, max_new_tokens=max_tokens, sampling=cfg, stop=stops, seed=seed)
        out = []
        for t in texts:
            out.append((t, "length" if self._count(t) >= max_tokens else "stop"))
        return out

    def stream(self, prompt: str, max_tokens: int, cfg: SamplingConfig, stops: List[str], seed):
        with self.lock:
            yield from stream_text(self.model, self.tokenizer, prompt, max_new_tokens=max_tokens, sampling=cfg, stop=stops, seed=seed, timeout=600)


def _handler(srv: EpodeServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):            # quiet by default
            pass

        def _json(self, code: int, obj: Dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, msg: str):
            self._json(code, {"error": {"message": msg, "type": "invalid_request_error" if code == 400 else "server_error"}})

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": srv.name, "object": "model", "owned_by": "epode"}]})
            self._error(404, "not found")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise BadRequest("the request body must be a JSON object")
                if self.path == "/v1/completions":
                    prompts, mt, cfg, stops = srv.complete(body)
                    chat = False
                elif self.path == "/v1/chat/completions":
                    prompt, mt, cfg, stops = srv.chat(body)
                    prompts, chat = [prompt], True
                else:
                    return self._error(404, "not found")
                seed = body.get("seed")
                if body.get("stream"):
                    if len(prompts) != 1:
                        raise BadRequest("streaming takes one prompt")
                    return self._stream(prompts[0], mt, cfg, stops, seed, chat)
                results = srv.run(prompts, mt, cfg, stops, seed)
            except BadRequest as e:
                return self._error(400, str(e))
            except json.JSONDecodeError:
                return self._error(400, "the request body is not valid JSON")
            except Exception as e:                       # never leak a traceback to the client
                return self._error(500, f"{type(e).__name__}")
            rid, now = f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex[:24]}", int(time.time())
            p_tok = sum(srv._count(p) for p in prompts)
            c_tok = sum(srv._count(t) for t, _ in results)
            usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}
            if chat:
                choices = [{"index": i, "message": {"role": "assistant", "content": t}, "finish_reason": r}
                           for i, (t, r) in enumerate(results)]
                return self._json(200, {"id": rid, "object": "chat.completion", "created": now, "model": srv.name,
                                        "choices": choices, "usage": usage})
            choices = [{"index": i, "text": t, "finish_reason": r, "logprobs": None} for i, (t, r) in enumerate(results)]
            self._json(200, {"id": rid, "object": "text_completion", "created": now, "model": srv.name, "choices": choices, "usage": usage})

        def _stream(self, prompt, mt, cfg, stops, seed, chat):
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

            def chunk(delta_text=None, finish=None, role=False):
                if chat:
                    delta = {"role": "assistant"} if role else ({"content": delta_text} if delta_text is not None else {})
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                else:
                    choice = {"index": 0, "text": delta_text or "", "finish_reason": finish}
                return {"id": rid, "object": obj, "created": now, "model": srv.name, "choices": [choice]}

            produced = []
            if chat:
                send(chunk(role=True))
            try:
                for piece in srv.stream(prompt, mt, cfg, stops, seed):
                    produced.append(piece)
                    send(chunk(piece))
                finish = "length" if srv._count("".join(produced)) >= mt else "stop"
                send(chunk(None, finish))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True

    return Handler


def serve(model, tokenizer, host: str = "127.0.0.1", port: int = 8000, **kw) -> ThreadingHTTPServer:
    """Create the server (not started); call ``serve_forever()`` on it, or run it in a thread."""
    httpd = ThreadingHTTPServer((host, port), _handler(EpodeServer(model, tokenizer, **kw)))
    httpd.daemon_threads = True
    return httpd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m epode_infer.server")
    ap.add_argument("--ckpt", required=True, help="safetensors file or folder (or a .pt checkpoint, weights-only load)")
    ap.add_argument("--config", help="model config JSON (default: the Odyssey 15B config shipped with the package)")
    ap.add_argument("--tokenizer", required=True, help="tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only behind your own access control")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--name", default="odyssey-15b")
    ap.add_argument("--max-tokens", type=int, default=4096)
    a = ap.parse_args(argv)
    import os

    from .load import load_odyssey

    cfg = a.config or os.path.join(os.path.dirname(os.path.abspath(__file__)), "config_odyssey15b.json")
    model, tok = load_odyssey(a.ckpt, cfg, a.tokenizer)
    httpd = serve(model, tok, a.host, a.port, model_name=a.name, max_tokens_cap=a.max_tokens)
    print(f"serving {a.name} on http://{a.host}:{a.port}/v1", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
