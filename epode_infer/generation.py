"""Text in, text out: generation with sampling controls and stop strings on top of ``model.generate``.

    from epode_infer.generation import generate_text, stream_text
    from epode_infer.sampling import SamplingConfig

    cfg = SamplingConfig(temperature=0.7, top_p=0.9, dry_multiplier=0.8)
    print(generate_text(model, tok, ["The capital of France is"], max_new_tokens=64, sampling=cfg, stop=["\\n\\n"])[0])
    for piece in stream_text(model, tok, "Write a haiku about rain.", max_new_tokens=64, sampling=cfg):
        print(piece, end="", flush=True)

Plain greedy decoding without penalties keeps the model's fast CUDA-graph path; any penalty or truncation sends the call
through transformers' generate with the processors from epode_infer.sampling, so nothing that was asked for is ignored.
"""

from __future__ import annotations

import threading
from typing import Iterator, List, Optional, Sequence, Union

import torch

from .sampling import SamplingConfig, StopStrings


def _generate_kwargs(sampling: SamplingConfig, max_new_tokens: int, tokenizer) -> dict:
    kw = dict(max_new_tokens=max_new_tokens, do_sample=not sampling.greedy, pad_token_id=tokenizer.pad_token_id,
              eos_token_id=tokenizer.eos_token_id)
    procs = sampling.processors()
    if not sampling.greedy and len(procs) <= 1 and all(type(p).__name__ == "Temperature" for p in procs):
        # temperature only: pass it as such, so that the call can stay on the CUDA-graph path, which samples from the
        # full distribution (top_k=0 makes transformers' fallback do the same instead of applying its default top-k 50)
        kw.update(temperature=sampling.temperature, top_k=0, top_p=1.0)
        return kw
    if procs:
        from transformers import LogitsProcessorList

        kw["logits_processor"] = LogitsProcessorList(procs)
    if not sampling.greedy:
        # temperature, top-k, top-p and min-p are already in the processor list; neutralise transformers' own defaults
        # (top_k=50 in a default GenerationConfig) so that they are not applied a second time.
        kw.update(temperature=1.0, top_k=0, top_p=1.0)
    return kw


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompts: Union[str, Sequence[str]],
    *,
    max_new_tokens: int = 256,
    sampling: Optional[SamplingConfig] = None,
    stop: Sequence[str] = (),
    seed: Optional[int] = None,
) -> List[str]:
    """Complete each prompt; returns the generated text only (prompt removed, cut before the first stop string)."""
    single = isinstance(prompts, str)
    texts = [prompts] if single else list(prompts)
    sampling = sampling or SamplingConfig()
    if seed is not None:
        torch.manual_seed(seed)
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"                          # rows end together, so the new tokens line up
    try:
        enc = tokenizer(texts, return_tensors="pt", padding=True)
    finally:
        tokenizer.padding_side = old_side
    dev = next(model.parameters()).device
    out = model.generate(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev),
                         **_generate_kwargs(sampling, max_new_tokens, tokenizer))
    new = out[:, enc["input_ids"].size(1):]
    results = []
    for row in new.tolist():
        if tokenizer.eos_token_id in row:
            row = row[:row.index(tokenizer.eos_token_id)]
        s = StopStrings(stop)
        text, _ = s.feed(tokenizer.decode(row, skip_special_tokens=True))
        results.append(text if s.finished else text + s.flush())
    return results


def stream_text(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 256,
    sampling: Optional[SamplingConfig] = None,
    stop: Sequence[str] = (),
    seed: Optional[int] = None,
    timeout: Optional[float] = None,
) -> Iterator[str]:
    """Yield the completion of one prompt piece by piece as it is decoded, cut before the first stop string.

    Generation runs in a background thread and stops early when a stop string appears. Streaming always uses
    transformers' generate (the CUDA-graph path returns all tokens at once).
    """
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    sampling = sampling or SamplingConfig()
    if seed is not None:
        torch.manual_seed(seed)
    dev = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=timeout)
    halt = threading.Event()

    class _Halt(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.full((input_ids.size(0),), halt.is_set(), dtype=torch.bool, device=input_ids.device)

    kw = _generate_kwargs(sampling, max_new_tokens, tokenizer)
    kw.update(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev), streamer=streamer,
              stopping_criteria=StoppingCriteriaList([_Halt()]))
    errors: List[BaseException] = []

    def _run():
        try:
            with torch.no_grad():
                model.generate(**kw)
        except BaseException as e:                           # surfaced in the caller's thread below
            errors.append(e)
            streamer.end()

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    stops = StopStrings(stop)
    exhausted = False
    try:
        for piece in streamer:
            text, done = stops.feed(piece)
            if text:
                yield text
            if done:
                break
        else:
            exhausted = True
            rest = stops.flush()
            if rest:
                yield rest
    finally:
        halt.set()                                           # the worker stops at its next token
        if not exhausted:
            for _ in streamer:                               # drain until the worker signals the end
                pass
        worker.join()
    if errors:
        raise errors[0]
