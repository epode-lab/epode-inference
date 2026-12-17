"""generate_text and stream_text on the tiny CPU model: greedy equals model.generate, processors are applied, stop strings
cut the text, streaming yields the same text as the batch call."""
import pytest

pytest.importorskip("transformers")

from epode_infer.generation import generate_text, stream_text  # noqa: E402
from epode_infer.sampling import SamplingConfig  # noqa: E402


def _words(text):
    return text.split()


def test_greedy_matches_model_generate(tiny_model, tiny_tokenizer):
    prompt = "w3 w7 w11"
    got = generate_text(tiny_model, tiny_tokenizer, prompt, max_new_tokens=8)
    ids = tiny_tokenizer(prompt, return_tensors="pt")
    ref = tiny_model.generate(input_ids=ids["input_ids"], attention_mask=ids["attention_mask"], max_new_tokens=8, do_sample=False,
                              pad_token_id=0, eos_token_id=1)
    ref_ids = ref[0, ids["input_ids"].size(1):].tolist()
    if 1 in ref_ids:
        ref_ids = ref_ids[:ref_ids.index(1)]
    assert got == [tiny_tokenizer.decode(ref_ids, skip_special_tokens=True)]


def test_batch_of_prompts_with_different_lengths(tiny_model, tiny_tokenizer):
    prompts = ["w3", "w5 w9 w13 w20 w21"]
    batch = generate_text(tiny_model, tiny_tokenizer, prompts, max_new_tokens=6)
    single = [generate_text(tiny_model, tiny_tokenizer, p, max_new_tokens=6)[0] for p in prompts]
    assert batch == single


def test_no_repeat_ngram_is_applied(tiny_model, tiny_tokenizer):
    out = generate_text(tiny_model, tiny_tokenizer, "w2 w4", max_new_tokens=40, sampling=SamplingConfig(no_repeat_ngram=2))[0]
    toks = ["w2", "w4"] + _words(out)
    pairs = list(zip(toks, toks[1:]))
    assert len(pairs) == len(set(pairs))


def test_sampling_is_reproducible_with_a_seed(tiny_model, tiny_tokenizer):
    cfg = SamplingConfig(temperature=1.0, top_p=0.95)
    a = generate_text(tiny_model, tiny_tokenizer, ["w2", "w5"], max_new_tokens=12, sampling=cfg, seed=4)
    b = generate_text(tiny_model, tiny_tokenizer, ["w2", "w5"], max_new_tokens=12, sampling=cfg, seed=4)
    assert a == b


def test_stop_strings_cut_the_output(tiny_model, tiny_tokenizer):
    full = generate_text(tiny_model, tiny_tokenizer, "w3 w7", max_new_tokens=12)[0]
    words = _words(full)
    assert len(words) >= 4
    stop = " ".join(words[2:4])
    cut = generate_text(tiny_model, tiny_tokenizer, "w3 w7", max_new_tokens=12, stop=[stop])[0]
    assert cut == full[:full.index(stop)] and stop not in cut


def test_stream_text_matches_generate_text(tiny_model, tiny_tokenizer):
    full = generate_text(tiny_model, tiny_tokenizer, "w9 w2", max_new_tokens=10)[0]
    pieces = list(stream_text(tiny_model, tiny_tokenizer, "w9 w2", max_new_tokens=10, timeout=60))
    assert "".join(pieces).strip() == full.strip()
    words = _words(full)
    stop = words[3]
    streamed = "".join(stream_text(tiny_model, tiny_tokenizer, "w9 w2", max_new_tokens=10, stop=[stop], timeout=60))
    assert stop not in streamed and full.startswith(streamed.strip())


def test_stream_text_surfaces_errors(tiny_model, tiny_tokenizer):
    with pytest.raises(ValueError):                          # raised in the worker thread, re-raised here
        list(stream_text(tiny_model, tiny_tokenizer, "w2", max_new_tokens=-5, timeout=30))


def test_temperature_only_stays_eligible_for_the_fast_path(tiny_tokenizer):
    from epode_infer.generation import _generate_kwargs
    from epode_infer.modeling_epode import fast_path_supports

    kw = _generate_kwargs(SamplingConfig(temperature=0.7), 16, tiny_tokenizer)
    assert kw["do_sample"] and kw["temperature"] == 0.7 and "logits_processor" not in kw and fast_path_supports(kw)
    kw = _generate_kwargs(SamplingConfig(temperature=0.7, top_p=0.9), 16, tiny_tokenizer)
    assert "logits_processor" in kw and not fast_path_supports(kw)
    assert fast_path_supports(_generate_kwargs(SamplingConfig(), 16, tiny_tokenizer))      # plain greedy
