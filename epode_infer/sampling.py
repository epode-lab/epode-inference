"""Sampling controls for text generation: logits processors, stop strings and a reference decoding loop.

Everything here is plain PyTorch and independent of the model code, so it runs (and is tested) on CPU.

Logits processors are callables ``processor(input_ids, scores) -> scores`` with ``input_ids`` of shape (batch, length)
and ``scores`` of shape (batch, vocab). That is the signature transformers' ``generate`` expects, so each of them can be
passed in a ``LogitsProcessorList``, and ``generate`` below applies them in the same way without transformers.

    RepetitionPenalty      divide (positive) or multiply (negative) the logits of tokens already in the context
    FrequencyPresence      subtract a penalty that grows with how often a token already occurred
    NoRepeatNgram          forbid any token that would repeat an n-gram of the context
    Dry                    penalise tokens that would extend a sequence the context already contains; the penalty grows
                           exponentially with the length of the repeat, so quoting two words is free and looping is not
    Temperature, TopK, TopP, MinP   the usual truncation and scaling steps

``SamplingConfig.processors()`` builds them in a sensible order: penalties on the raw logits first, then temperature,
then truncation.

``StopStrings`` cuts a decoded text stream at the first stop string and never emits a partial stop string.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

Processor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
NEG_INF = float("-inf")


class Temperature:
    def __init__(self, temperature: float) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be positive; use greedy decoding for temperature 0")
        self.temperature = float(temperature)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        return scores / self.temperature


class TopK:
    def __init__(self, k: int) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = int(k)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        k = min(self.k, scores.size(-1))
        kth = torch.topk(scores, k, dim=-1).values[..., -1:]
        return scores.masked_fill(scores < kth, NEG_INF)


class TopP:
    """Nucleus sampling: keep the smallest set of tokens whose probability mass reaches ``p`` (at least one token)."""

    def __init__(self, p: float) -> None:
        if not 0.0 < p <= 1.0:
            raise ValueError("p must be in (0, 1]")
        self.p = float(p)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.p >= 1.0:
            return scores
        sorted_scores, order = torch.sort(scores, dim=-1, descending=True)
        probs = torch.softmax(sorted_scores.float(), dim=-1)
        before = torch.cumsum(probs, dim=-1) - probs           # mass of the tokens ranked above each token
        drop_sorted = before >= self.p                         # the first token always has before == 0
        drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
        return scores.masked_fill(drop, NEG_INF)


class MinP:
    """Keep tokens whose probability is at least ``min_p`` times the probability of the most likely token."""

    def __init__(self, min_p: float) -> None:
        if not 0.0 <= min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        self.min_p = float(min_p)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.min_p == 0.0:
            return scores
        probs = torch.softmax(scores.float(), dim=-1)
        floor = probs.max(dim=-1, keepdim=True).values * self.min_p
        return scores.masked_fill(probs < floor, NEG_INF)


class RepetitionPenalty:
    """The CTRL penalty: logits of tokens seen in the context are divided by ``penalty`` if positive and multiplied
    by it if negative. ``window`` limits the context to its last tokens; ``ignore`` lists ids that are never penalised
    (padding, and usually punctuation or newline ids, which a text cannot avoid repeating).
    """

    def __init__(self, penalty: float, window: Optional[int] = None, ignore: Iterable[int] = ()) -> None:
        if penalty <= 0:
            raise ValueError("penalty must be positive")
        if window is not None and window < 1:
            raise ValueError("window must be at least 1")
        self.penalty, self.window, self.ignore = float(penalty), window, sorted(set(int(i) for i in ignore))

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.penalty == 1.0 or input_ids.size(1) == 0:
            return scores
        ctx = input_ids if self.window is None else input_ids[:, -self.window:]
        picked = scores.gather(1, ctx)
        penalised = torch.where(picked < 0, picked * self.penalty, picked / self.penalty)
        out = scores.scatter(1, ctx, penalised)
        if self.ignore:
            idx = torch.tensor(self.ignore, device=scores.device)
            out[:, idx] = scores[:, idx]
        return out


class FrequencyPresence:
    """``logit -= frequency * count + presence * (count > 0)`` where count is how often the token is in the context."""

    def __init__(self, frequency: float = 0.0, presence: float = 0.0) -> None:
        self.frequency, self.presence = float(frequency), float(presence)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if (self.frequency == 0.0 and self.presence == 0.0) or input_ids.size(1) == 0:
            return scores
        counts = torch.zeros_like(scores, dtype=torch.float32).scatter_add_(1, input_ids, torch.ones_like(input_ids, dtype=torch.float32))
        return scores - (self.frequency * counts + self.presence * (counts > 0)).to(scores.dtype)


class NoRepeatNgram:
    """Forbid every token that would complete an n-gram already present in the context."""

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = int(n)

    @staticmethod
    def banned(seq: Sequence[int], n: int) -> List[int]:
        if len(seq) < n:
            return []
        prefix = tuple(seq[len(seq) - n + 1:]) if n > 1 else ()
        return sorted({seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix})

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        out = scores
        for row, seq in enumerate(input_ids.tolist()):
            ban = self.banned(seq, self.n)
            if ban:
                if out is scores:
                    out = scores.clone()
                out[row, ban] = NEG_INF
        return out


class Dry:
    """Penalise continuing a repeat. If the context ends with a sequence that occurred before, the token that followed
    it then is penalised by ``multiplier * base ** (match_length - allowed_length)``, for match lengths of at least
    ``allowed_length``. Short repeats (names, common phrases) cost nothing; a loop becomes exponentially unlikely.
    ``breakers`` are token ids that end a match (newline, sentence punctuation), so that list items and dialogue turns
    that start alike are not punished.
    """

    def __init__(self, multiplier: float = 0.8, base: float = 1.75, allowed_length: int = 2, breakers: Iterable[int] = (), max_match: int = 50) -> None:
        if multiplier < 0 or base < 1 or allowed_length < 1 or max_match < allowed_length:
            raise ValueError("need multiplier >= 0, base >= 1, allowed_length >= 1 and max_match >= allowed_length")
        self.multiplier, self.base, self.allowed_length = float(multiplier), float(base), int(allowed_length)
        self.breakers, self.max_match = frozenset(int(b) for b in breakers), int(max_match)

    def penalties(self, seq: Sequence[int]) -> Dict[int, float]:
        """Token id -> penalty for one context."""
        n = len(seq)
        if n < 2 or seq[-1] in self.breakers:
            return {}
        last = seq[-1]
        best: Dict[int, int] = {}
        for i in range(n - 1):
            if seq[i] != last:
                continue
            k = 1                                              # seq[i] matches the last token
            while k < self.max_match and i - k >= 0 and seq[i - k] == seq[n - 1 - k] and seq[i - k] not in self.breakers:
                k += 1
            nxt = seq[i + 1]
            if k > best.get(nxt, 0):
                best[nxt] = k
        return {t: self.multiplier * self.base ** (k - self.allowed_length) for t, k in best.items() if k >= self.allowed_length}

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.multiplier == 0.0:
            return scores
        out = scores
        for row, seq in enumerate(input_ids.tolist()):
            pen = self.penalties(seq)
            if pen:
                if out is scores:
                    out = scores.clone()
                idx = torch.tensor(list(pen), device=scores.device)
                out[row, idx] -= torch.tensor(list(pen.values()), device=scores.device, dtype=scores.dtype)
        return out


@dataclass
class SamplingConfig:
    """Decoding settings. The defaults are plain greedy decoding with nothing applied."""

    temperature: float = 0.0                 # 0 = greedy
    top_k: int = 0                           # 0 = off
    top_p: float = 1.0                       # 1 = off
    min_p: float = 0.0                       # 0 = off
    repetition_penalty: float = 1.0          # 1 = off
    repetition_window: Optional[int] = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    no_repeat_ngram: int = 0                 # 0 = off
    dry_multiplier: float = 0.0              # 0 = off
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_breakers: Tuple[int, ...] = ()
    penalty_ignore: Tuple[int, ...] = field(default_factory=tuple)

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    def processors(self) -> List[Processor]:
        """Penalties first (they are defined on raw logits), then temperature, then truncation."""
        ps: List[Processor] = []
        if self.repetition_penalty != 1.0:
            ps.append(RepetitionPenalty(self.repetition_penalty, self.repetition_window, self.penalty_ignore))
        if self.frequency_penalty or self.presence_penalty:
            ps.append(FrequencyPresence(self.frequency_penalty, self.presence_penalty))
        if self.dry_multiplier:
            ps.append(Dry(self.dry_multiplier, self.dry_base, self.dry_allowed_length, self.dry_breakers))
        if self.no_repeat_ngram:
            ps.append(NoRepeatNgram(self.no_repeat_ngram))
        if not self.greedy:
            if self.temperature != 1.0:
                ps.append(Temperature(self.temperature))
            if self.top_k:
                ps.append(TopK(self.top_k))
            if self.top_p < 1.0:
                ps.append(TopP(self.top_p))
            if self.min_p > 0.0:
                ps.append(MinP(self.min_p))
        return ps


def choose(scores: torch.Tensor, *, greedy: bool, generator: Optional[torch.Generator] = None, fallback: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Pick one token per row from processed scores of shape (batch, vocab).

    If the processors removed every token of a row (all scores are -inf), the row falls back to the argmax of
    ``fallback`` (the unprocessed logits) instead of producing NaN probabilities.
    """
    dead = ~torch.isfinite(scores).any(dim=-1)
    if dead.any():
        if fallback is None:
            raise ValueError("every token of a row was removed and no fallback logits were given")
        scores = torch.where(dead[:, None], fallback, scores)
    if greedy:
        return scores.argmax(dim=-1)
    picked = torch.multinomial(torch.softmax(scores.float(), dim=-1), 1, generator=generator).squeeze(-1)
    return torch.where(dead, scores.argmax(dim=-1), picked)


@torch.no_grad()
def generate(
    step_fn: Callable[[torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    config: Optional[SamplingConfig] = None,
    processors: Optional[Sequence[Processor]] = None,
    eos_token_ids: Iterable[int] = (),
    pad_token_id: int = 0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference decoding loop.

    ``step_fn(ids)`` takes the token ids so far, shape (batch, length), and returns the next-token logits, shape
    (batch, vocab). It is called once per new token with the full sequence, so it suits tests, small models and
    checking a fast path against; a production path keeps a key-value cache instead.

    Returns ``(ids, new_lengths)``: the prompts with the generated tokens appended, and per row the number of generated
    tokens up to and including its end-of-sequence token. Rows that finished early are filled with ``pad_token_id``.
    """
    if input_ids.dim() != 2:
        raise ValueError("input_ids must have shape (batch, length)")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must not be negative")
    cfg = config or SamplingConfig()
    procs = list(processors) if processors is not None else cfg.processors()
    eos = torch.tensor(sorted(set(int(e) for e in eos_token_ids)), device=input_ids.device, dtype=torch.long)
    ids = input_ids
    batch = ids.size(0)
    done = torch.zeros(batch, dtype=torch.bool, device=ids.device)
    lengths = torch.zeros(batch, dtype=torch.long, device=ids.device)
    for _ in range(max_new_tokens):
        raw = step_fn(ids)
        scores = raw
        for p in procs:
            scores = p(ids, scores)
        nxt = choose(scores, greedy=cfg.greedy, generator=generator, fallback=raw)
        nxt = torch.where(done, torch.full_like(nxt, pad_token_id), nxt)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        lengths += (~done).long()
        if eos.numel():
            done = done | torch.isin(nxt, eos)
        if bool(done.all()):
            break
    return ids, lengths


class StopStrings:
    """Cut a stream of decoded text at the first stop string.

    Feed the text pieces as they are decoded. ``feed`` returns the part that is safe to show: text that could still turn
    out to be the beginning of a stop string is held back until the next piece settles it.

        stops = StopStrings(["\\nUser:", "</answer>"])
        for piece in stream:
            text, finished = stops.feed(piece)
            emit(text)
            if finished:
                break
        else:
            emit(stops.flush())
    """

    def __init__(self, stops: Iterable[str]) -> None:
        self.stops = [s for s in stops if s]
        self._buf = ""
        self.finished = False
        self.matched: Optional[str] = None

    def feed(self, piece: str) -> Tuple[str, bool]:
        if self.finished:
            return "", True
        self._buf += piece
        first, which = -1, None
        for s in self.stops:
            i = self._buf.find(s)
            if i != -1 and (first == -1 or i < first):
                first, which = i, s
        if first != -1:
            out, self._buf, self.finished, self.matched = self._buf[:first], "", True, which
            return out, True
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self._buf)), hold, -1):
                if self._buf.endswith(s[:k]):
                    hold = k
                    break
        cut = len(self._buf) - hold
        out, self._buf = self._buf[:cut], self._buf[cut:]
        return out, False

    def flush(self) -> str:
        """Text still held back when the stream ends without a stop string."""
        out, self._buf = self._buf, ""
        return out
