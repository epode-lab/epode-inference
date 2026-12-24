# Changelog

## 0.3.0 (2026-12-25)

- `finish_reason` and `completion_tokens` come from the generation itself (`generate_text(..., details=True)`, `stream_text(...,
  details=)`), not from encoding the decoded text again.
- Streamed requests wait for the model at most the request timeout, before any byte is sent (a plain 504, not a broken stream).
  This includes streamed requests with tools, which are generated whole first.

- `GET /v1/models` lists `checkpoint: {"schema", "sha256"}` for weights loaded from a folder with an `epode_checkpoint.json`. The
  command line checks the folder against its manifest before serving (a mismatch stops it; `--no-verify` skips the check and
  lists nothing). `EpodeServer(checkpoint=...)`.

Correctness (each with a test):

- **The default token budget respects the cap**: 256 or the cap if lower (it was 256 even with `--max-tokens 64`). A budget must be
  an integer: `true`, `3.7`, `8.0` and `"8"` are refused with 400.
- **Bounded load.** `--max-pending` (default 64) requests are admitted at once; one more gets 503 with `Retry-After`.
  `--request-timeout` (default 600 s): a request that waits longer gets 504, and if it had not started it is dropped before
  generation, also when the batcher had already taken it. `/metrics` reports `in_flight` and `max_pending`. `serve()` exposes its
  `EpodeServer` as `httpd.epode`.

- `python -m epode_infer.server --cpu`: run on the CPU in float32, for small models such as Tiny Epode. Without `--config` the
  configuration comes from the checkpoint folder's `epode_checkpoint.json`; without `--tokenizer` the tokenizer is the folder's
  `tokenizer.json`.
- `load_odyssey(..., cpu=True)`. The configuration may also be a dict, in the training format (`vocab`, `top_k`) or as the
  model's own keyword arguments (the manifest's `config`).
- Packaging: SPDX licence, classifiers for Python 3.10–3.12, project URLs, an upper bound on every dependency. CI installs the
  built wheel alone and uses it on 3.10, 3.11 and 3.12. On a tag, the release files and `SHA256SUMS` are attached to the GitHub
  release.

## 0.2.0 (2026-12-24)

- **Tool calling in the server.** `/v1/chat/completions` takes `tools`, `tool_choice` (`auto`, `none`), assistant messages with
  `tool_calls` and `tool` messages, and returns `<tool_call>` blocks of the reply as OpenAI `tool_calls` with
  `finish_reason: "tool_calls"`. Before, `tools` was ignored and a `tool` message was refused.
- Concurrent requests are batched (`--max-batch`, `--batch-wait-ms`); `GET /metrics` reports requests, errors, batches,
  latency and time-to-first-token percentiles and generated tokens per second. Fixed: token counting in concurrent request
  threads shared the model's fast tokenizer, which fails when two threads use it at once; it now has its own copy. The listener accepts a backlog of 256 connections instead of the standard library's 5,
  which reset clients when more than a few connected at once.
- `stop_token_ids` in requests, and `--stop-token-ids`, `--chat-format epode` and `--chat-template` on the command line.
- Fields the server does not implement are refused with status 400 instead of ignored: `tool_choice` values that force a call,
  `n` > 1, `logprobs`, a non-text `response_format`.
- `python -m epode_infer.checkpoint convert` writes `epode_checkpoint.json` (`epode.checkpoint/1`: files, sizes, SHA-256,
  counts, optional configuration and step); `verify DIR` checks a folder against it.
- CPU tests of the tool protocol on a tiny model fitted to make one call, and a cross-repository test with the agent harness
  and the evaluation backend.

Tool calling through this server is tested on CPU for protocol and rendering; it has not yet been measured on Odyssey weights.

## 0.1.0

First release.
