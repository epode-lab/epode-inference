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


# ---- a tiny model that makes one tool call (for the protocol tests of the server and of the clients that talk to it) ----
TOOL_WORDS = ["<pad>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
              "<tools>", "</tools>", '{"name":', '"calculator",', '"arguments":', '{"expression":', '"6*7"}}', "42", "The", "answer", "is", "What", "6*7?"]
# A chat layout whose markers are whole words, so that the word-level tokenizer below sees them.
TOOL_LAYOUT = {"system": "<|system|> {content} ", "user": "<|user|> {content} ", "assistant": "<|assistant|> {content} ",
               "generation_prompt": "<|assistant|>", "stop": ["<|user|>"]}
TOOL_CALL_TEXT = '<tool_call> {"name": "calculator", "arguments": {"expression": "6*7"}} </tool_call>'
TOOL_ANSWER_TEXT = "The answer is 42"


@pytest.fixture(scope="session")
def tool_tokenizer():
    """Word-level tokenizer (96 words) whose words include the pieces of one calculator call and of its answer."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = TOOL_WORDS + [f"w{i}" for i in range(96 - len(TOOL_WORDS))]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.WordPiece(prefix="##")
    return PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")


@pytest.fixture(scope="session")
def fit_replies(tool_tokenizer):
    """fit(pairs) -> the tiny model after a few seconds of fitting on CPU, so that it continues each prompt of
    pairs = [(prompt text, reply text)] with its reply and the end token. A random model cannot write a tool call; a fitted one
    lets the tests drive the real generate path, server and clients through a complete call. This tests the wire protocol and the
    rendering, not what a model can do."""
    def fit(pairs, max_steps=600):
        tok = tool_tokenizer
        model = _tiny_model(vocab_size=96, seq=1024)
        data = [(tok(p)["input_ids"], tok(r)["input_ids"] + [tok.eos_token_id]) for p, r in pairs]
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for _ in range(max_steps):
            loss = 0.0
            for p, t in data:
                logits = model(input_ids=torch.tensor([p + t])).logits[0]
                loss = loss + torch.nn.functional.cross_entropy(logits[len(p) - 1:-1], torch.tensor(t))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if loss.item() < 0.01:
                break
        model.eval()
        from epode_infer.generation import generate_text

        got = generate_text(model, tok, [p for p, _ in pairs], max_new_tokens=24)
        assert got == [r for _, r in pairs], f"the tiny model did not fit its replies: {got}"
        return model
    return fit
