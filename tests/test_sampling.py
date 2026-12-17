"""epode_infer.sampling on CPU: every processor against hand-computed values, the decoding loop on a toy model, and the
stop-string cutter on awkward piece boundaries."""
import pytest
import torch

from epode_infer.sampling import (
    Dry,
    FrequencyPresence,
    MinP,
    NoRepeatNgram,
    RepetitionPenalty,
    SamplingConfig,
    StopStrings,
    Temperature,
    TopK,
    TopP,
    choose,
    generate,
)

NEG = float("-inf")
EMPTY = torch.zeros((1, 0), dtype=torch.long)


def logp(*probs):
    return torch.tensor([probs]).log()


def test_temperature_top_k_top_p_min_p():
    s = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    assert torch.equal(Temperature(2.0)(EMPTY, s), s / 2)
    assert Temperature(0.5)(EMPTY, s)[0, 0] == 4.0
    assert TopK(2)(EMPTY, s).tolist() == [[2.0, 1.0, NEG, NEG]]
    assert torch.equal(TopK(10)(EMPTY, s), s)
    p = logp(0.5, 0.3, 0.15, 0.05)
    assert torch.isfinite(TopP(0.5)(EMPTY, p)).tolist() == [[True, False, False, False]]     # 0.5 already reaches the mass
    assert torch.isfinite(TopP(0.79)(EMPTY, p)).tolist() == [[True, True, False, False]]
    assert torch.isfinite(TopP(0.81)(EMPTY, p)).tolist() == [[True, True, True, False]]
    assert torch.equal(TopP(1.0)(EMPTY, p), p)
    shuffled = logp(0.05, 0.5, 0.15, 0.3)                                                    # order must not matter
    assert torch.isfinite(TopP(0.79)(EMPTY, shuffled)).tolist() == [[False, True, False, True]]
    assert torch.isfinite(MinP(0.2)(EMPTY, p)).tolist() == [[True, True, True, False]]       # floor 0.1
    assert torch.isfinite(MinP(0.4)(EMPTY, p)).tolist() == [[True, True, False, False]]      # floor 0.2
    for bad in (lambda: Temperature(0), lambda: TopK(0), lambda: TopP(0.0), lambda: MinP(1.5)):
        with pytest.raises(ValueError):
            bad()


def test_repetition_penalty_sign_window_and_ignore():
    s = torch.tensor([[2.0, -2.0, 1.0, 3.0]])
    ids = torch.tensor([[0, 1, 1, 3]])
    out = RepetitionPenalty(2.0)(ids, s)
    assert out.tolist() == [[1.0, -4.0, 1.0, 1.5]]                 # positive halved, negative doubled, unseen untouched
    assert s.tolist() == [[2.0, -2.0, 1.0, 3.0]]                   # the input is not modified
    assert RepetitionPenalty(2.0, window=1)(ids, s).tolist() == [[2.0, -2.0, 1.0, 1.5]]
    assert RepetitionPenalty(2.0, ignore=[3])(ids, s).tolist() == [[1.0, -4.0, 1.0, 3.0]]
    assert RepetitionPenalty(1.0)(ids, s) is s


def test_frequency_presence_penalty():
    s = torch.zeros((1, 4))
    ids = torch.tensor([[1, 1, 1, 2]])
    out = FrequencyPresence(frequency=0.5, presence=1.0)(ids, s)
    assert out.tolist() == [[0.0, -2.5, -1.5, 0.0]]


def test_no_repeat_ngram():
    assert NoRepeatNgram.banned([1, 2, 3, 1, 2], 3) == [3]         # "1 2" was followed by 3
    assert NoRepeatNgram.banned([1, 2, 1, 3, 1], 2) == [2, 3]
    assert NoRepeatNgram.banned([1, 2], 3) == []
    assert NoRepeatNgram.banned([4, 5, 4], 1) == [4, 5]            # n = 1: no token may occur twice
    s = torch.zeros((2, 6))
    out = NoRepeatNgram(3)(torch.tensor([[1, 2, 3, 1, 2], [0, 1, 2, 3, 4]]), s)
    assert out[0].tolist() == [0, 0, 0, NEG, 0, 0] and out[1].tolist() == [0] * 6


def test_dry_penalty_grows_with_the_repeat_and_respects_breakers():
    dry = Dry(multiplier=1.0, base=2.0, allowed_length=2)
    # context "... 5 6 7 8 | 5 6 7": continuing with 8 extends a repeat of length 3
    assert dry.penalties([5, 6, 7, 8, 5, 6, 7]) == {8: 2.0}        # 1.0 * 2 ** (3 - 2)
    assert dry.penalties([5, 6, 7, 8, 9, 6, 7]) == {8: 1.0}        # repeat of length 2
    assert dry.penalties([5, 6, 7, 8, 9, 9, 7]) == {}              # length 1 is below the allowed length
    assert dry.penalties([1, 2, 3, 4]) == {}
    # a token with two different continuations: each gets the penalty of its own longest match
    assert dry.penalties([1, 2, 3, 9, 2, 3, 8, 1, 2, 3]) == {9: 2.0, 8: 1.0}
    # a breaker inside the repeat stops the match from growing past it
    assert Dry(1.0, 2.0, 2, breakers=[6]).penalties([5, 6, 7, 8, 5, 6, 7]) == {}
    assert Dry(1.0, 2.0, 2, breakers=[7]).penalties([5, 6, 7, 8, 5, 6, 7]) == {}
    s = torch.zeros((1, 10))
    assert dry(torch.tensor([[5, 6, 7, 8, 5, 6, 7]]), s)[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 0, -2.0, 0]
    assert Dry(multiplier=0.0)(torch.tensor([[1, 2, 1]]), s) is s


def test_config_builds_processors_in_order():
    assert SamplingConfig().processors() == [] and SamplingConfig().greedy
    cfg = SamplingConfig(temperature=0.7, top_k=40, top_p=0.9, min_p=0.05, repetition_penalty=1.1, no_repeat_ngram=4, dry_multiplier=0.8)
    names = [type(p).__name__ for p in cfg.processors()]
    assert names == ["RepetitionPenalty", "Dry", "NoRepeatNgram", "Temperature", "TopK", "TopP", "MinP"]
    # greedy decoding keeps the penalties and drops the sampling steps
    names = [type(p).__name__ for p in SamplingConfig(temperature=0.0, top_k=40, repetition_penalty=1.2).processors()]
    assert names == ["RepetitionPenalty"]


def test_choose_handles_rows_with_no_token_left():
    raw = torch.tensor([[0.0, 5.0, 1.0], [3.0, 0.0, 1.0]])
    scores = torch.tensor([[NEG, NEG, NEG], [3.0, NEG, NEG]])
    assert choose(scores, greedy=True, fallback=raw).tolist() == [1, 0]
    g = torch.Generator().manual_seed(0)
    assert choose(scores, greedy=False, generator=g, fallback=raw).tolist() == [1, 0]
    with pytest.raises(ValueError):
        choose(scores, greedy=True)


class Cycle:
    """Toy model over a vocabulary of V tokens: after token t it prefers (t + 1) % V, strongly."""

    def __init__(self, vocab=8, sharp=6.0):
        self.vocab, self.sharp = vocab, sharp

    def __call__(self, ids):
        nxt = (ids[:, -1] + 1) % self.vocab
        return torch.nn.functional.one_hot(nxt, self.vocab).float() * self.sharp


def test_generate_greedy_eos_and_padding():
    model = Cycle(vocab=8)
    prompt = torch.tensor([[0], [5]])
    ids, n = generate(model, prompt, max_new_tokens=6, eos_token_ids=[7], pad_token_id=0)
    assert ids.tolist() == [[0, 1, 2, 3, 4, 5, 6], [5, 6, 7, 0, 0, 0, 0]]      # row 1 stops at 7 and is padded
    assert n.tolist() == [6, 2]
    ids, n = generate(model, torch.tensor([[5]]), max_new_tokens=10, eos_token_ids=[7])
    assert ids.tolist() == [[5, 6, 7]] and n.tolist() == [2]                    # the loop ends when every row is done
    ids, n = generate(model, prompt, max_new_tokens=0)
    assert torch.equal(ids, prompt) and n.tolist() == [0, 0]


def test_generate_sampling_is_seeded_and_processors_change_the_output():
    model = Cycle(vocab=6, sharp=1.0)
    prompt = torch.zeros((4, 1), dtype=torch.long)
    cfg = SamplingConfig(temperature=1.0)
    a, _ = generate(model, prompt, max_new_tokens=20, config=cfg, generator=torch.Generator().manual_seed(1))
    b, _ = generate(model, prompt, max_new_tokens=20, config=cfg, generator=torch.Generator().manual_seed(1))
    c, _ = generate(model, prompt, max_new_tokens=20, config=cfg, generator=torch.Generator().manual_seed(2))
    assert torch.equal(a, b) and not torch.equal(a, c)
    # top_k = 1 makes sampling deterministic and equal to greedy
    k1, _ = generate(model, prompt, max_new_tokens=12, config=SamplingConfig(temperature=1.0, top_k=1))
    greedy, _ = generate(model, prompt, max_new_tokens=12)
    assert torch.equal(k1, greedy)
    # the greedy cycle 0 1 2 3 4 5 0 1 ... repeats trigrams; forbidding repeated trigrams must break it
    free, _ = generate(model, prompt[:1], max_new_tokens=12, config=SamplingConfig(no_repeat_ngram=3))
    seq = free[0].tolist()
    grams = [tuple(seq[i:i + 3]) for i in range(len(seq) - 2)]
    assert len(grams) == len(set(grams)) and seq[:7] == [0, 1, 2, 3, 4, 5, 0] and seq != greedy[0].tolist()


def test_stop_strings_across_piece_boundaries():
    s = StopStrings(["\nUser:", "</answer>"])
    out = []
    for piece in ["The answer", " is 4.\n", "Us", "er: next question"]:
        text, done = s.feed(piece)
        out.append(text)
        if done:
            break
    assert "".join(out) == "The answer is 4." and s.finished and s.matched == "\nUser:"
    assert out[1] == " is 4." and out[2] == ""                                   # "\n" and "\nUs" were held back
    assert s.feed("more") == ("", True)

    s = StopStrings(["</answer>"])
    assert s.feed("a < b and </ans") == ("a < b and ", False)                     # a lone "<" earlier is not held
    assert s.feed("wer") == ("", False)
    assert s.feed("s> no stop after all") == ("</answers> no stop after all", False)
    assert s.flush() == ""

    s = StopStrings(["STOP"])
    assert s.feed("xxS") == ("xx", False) and s.flush() == "S"                    # stream ended inside a possible stop
    assert StopStrings([]).feed("anything") == ("anything", False)
    assert StopStrings(["ab", "b"]).feed("xab") == ("x", True)                    # the earliest match wins
