"""Shared fixtures: a tiny randomly initialised Epode model and a word-level tokenizer, both on CPU."""
import pytest
import torch


def _tiny_model(seed=0, **over):
    pytest.importorskip("transformers")   # only the model tests need it; the rest run without
    from epode_infer.modeling_epode import EpodeConfig, EpodeForCausalLM

    cfg = dict(vocab_size=64, d=64, n_layer=4, n_head=4, n_kv=2, head_dim=16, n_dense=1, dense_ff=128, n_exp=8, moe_top_k=2,
               exp_ff=32, shared_ff=32, seq=256, window=8, global_every=2, eos_token_id=1, pad_token_id=0, bos_token_id=0)
    cfg.update(over)
    torch.manual_seed(seed)
    m = EpodeForCausalLM(EpodeConfig(**cfg))
    with torch.no_grad():
        for _, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.08)
            else:
                p.fill_(1.0)
        for name, b in m.named_buffers():
            if name.endswith("ffn.bias"):
                b.zero_()
    return m.eval()


@pytest.fixture
def tiny_model():
    return _tiny_model()


@pytest.fixture
def tiny_tokenizer():
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<eos>"] + [f"w{i}" for i in range(62)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    from tokenizers import decoders

    tok.decoder = decoders.WordPiece(prefix="##")             # joins words with spaces
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
