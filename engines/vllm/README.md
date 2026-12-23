# Odyssey 15B in vLLM

A port of Odyssey 15B to vLLM 0.34 ([`epode_vllm.py`](epode_vllm.py)), adapted from vLLM's AfMoE model. It is used here to compare
engines on the same checkpoint; it is not needed to run the model with this repository's engine.

```bash
python convert_to_hf.py odyssey15b.pt ../../epode_infer/config_odyssey15b.json tokenizer.json odyssey15b-hf
VLLM_ENABLE_V1_MULTIPROCESSING=0 python ppl_vllm.py odyssey15b-hf heldout.txt [fp8]
EPODE_VLLM=$PWD/epode_vllm.py VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 python ../../bench/vllm_bench.py odyssey15b-hf odyssey out.json fp8
```

`register()` must run in every process that builds the engine (in-process engine: `VLLM_ENABLE_V1_MULTIPROCESSING=0`).

A second port, used for sampling and RL, is in the post-training repository
([`odyssey/posttrain/serving/vllm_plugin`](https://github.com/epode-lab/epode-posttraining/tree/main/odyssey/posttrain/serving/vllm_plugin)). It keeps the residual stream and norms in fp32 exactly as the
evaluation model does, registers itself as a vLLM plugin, can reload trained weights in a running server, and runs tensor parallel and
expert parallel. Measurements on two GPUs: [`BENCHMARKS.md`](../../BENCHMARKS.md), section 9.

What differs from AfMoE: no post-attention / post-MLP norms; RoPE on every layer with separate bases for sliding-window and global
layers; a value residual (v = (1 − λ) v + λ v₀ for layers after the first); a final logit softcap of 30.

Check on 32,704 held-out tokens (scored as `llama-perplexity` does): PyTorch reference 6.9286; vLLM BF16 6.9328 (+0.06 %, vLLM keeps the
residual stream in BF16); vLLM FP8 weights and activations 6.9463 (+0.26 %).
