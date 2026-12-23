# Changelog

## 0.2.0 (not yet released)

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
