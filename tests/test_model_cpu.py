"""The model code itself on CPU (no Triton, no GPU): a tiny random model must give finite logits, the key-value cache must
reproduce the full forward pass inside and beyond the sliding window, and left padding must not change a row's result."""
import pytest
import torch

pytest.importorskip("transformers")

from epode_infer.modeling_epode import fast_path_supports  # noqa: E402


def test_forward_shapes_and_finite(tiny_model):
    ids = torch.randint(2, 64, (3, 12))
    out = tiny_model(input_ids=ids)
    assert out.logits.shape == (3, 12, 64) and torch.isfinite(out.logits).all()
    assert out.logits.abs().max() <= 30.0 + 1e-4                       # soft-capped at 30


@pytest.mark.parametrize("length", [6, 20])                            # inside and beyond the 8-token window
def test_kv_cache_matches_full_forward(tiny_model, length):
    torch.manual_seed(1)
    ids = torch.randint(2, 64, (2, length))
    full = tiny_model(input_ids=ids).logits
    past, steps = None, []
    for t in range(length):
        o = tiny_model(input_ids=ids[:, t:t + 1], past_key_values=past, use_cache=True)
        past = o.past_key_values
        steps.append(o.logits[:, -1])
    assert torch.allclose(torch.stack(steps, 1), full, atol=1e-4, rtol=1e-4)


def test_sliding_window_limits_what_local_layers_see(tiny_model):
    torch.manual_seed(2)
    a = torch.randint(2, 64, (1, 40))
    b = a.clone()
    b[0, 0] = (a[0, 0] + 7) % 62 + 2                                   # change only the first token
    la, lb = tiny_model(input_ids=a).logits, tiny_model(input_ids=b).logits
    assert not torch.allclose(la[0, -1], lb[0, -1])                    # global layers still see token 0


def test_left_padding_does_not_change_a_row(tiny_model):
    torch.manual_seed(3)
    short = torch.randint(2, 64, (1, 5))
    long = torch.randint(2, 64, (1, 9))
    pad = torch.cat([torch.zeros(1, 4, dtype=torch.long), short], 1)
    ids = torch.cat([pad, long], 0)
    mask = torch.cat([torch.cat([torch.zeros(1, 4), torch.ones(1, 5)], 1), torch.ones(1, 9)], 0).long()
    batch = tiny_model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=6, do_sample=False, pad_token_id=0, eos_token_id=1)
    alone = tiny_model.generate(input_ids=short, attention_mask=torch.ones_like(short), max_new_tokens=6, do_sample=False,
                                pad_token_id=0, eos_token_id=1)
    assert batch[0, 9:].tolist()[:alone.size(1) - 5] == alone[0, 5:].tolist()


def test_fast_path_supports_only_options_it_implements():
    assert fast_path_supports({})
    assert fast_path_supports({"temperature": 0.7, "eos_token_id": 1, "pad_token_id": 0})
    assert fast_path_supports({"repetition_penalty": 1.0, "top_k": 0, "top_p": 1.0, "logits_processor": []})
    for k, v in [("repetition_penalty", 1.1), ("top_k", 40), ("top_p", 0.9), ("min_p", 0.05), ("no_repeat_ngram_size", 3),
                 ("logits_processor", [lambda i, s: s]), ("stop_strings", ["\n"]), ("min_new_tokens", 5),
                 ("generation_config", object()), ("output_scores", True)]:
        assert not fast_path_supports({k: v}), k
