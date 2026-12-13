#!/bin/bash
# run_all.sh CKPT TOKENIZER TEXT_DIR QWEN_DIR [OUT_DIR] - reproduce the comparison in ../README.md on one GPU, back to back:
# Odyssey (deployment configuration) -> Qwen2.5-7B in vLLM (FP8 weights + FP8 KV) -> Odyssey again; 512- and 4096-token prompts.
set -eu
CKPT=$1; TOKENIZER=$2; TEXT=$3; QWEN=$4; OUT=${5:-results/run_$(date +%Y%m%d_%H%M)}; mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd); CFG=$HERE/../epode_infer/config_odyssey15b.json
ours(){ EPODE_DEPLOY=1 DEC_T=512 python "$HERE/decode_bench.py" "$CKPT" "$CFG" "$TOKENIZER" "$TEXT" "$OUT/ours_$1_short.json"
        EPODE_DEPLOY=1 DEC_T=4096 DEC_BS=8,32,64 python "$HERE/decode_bench.py" "$CKPT" "$CFG" "$TOKENIZER" "$TEXT" "$OUT/ours_$1_long.json"; }
ours a
KV8=1 python "$HERE/vllm_bench.py" "$QWEN" qwen25_7b_fp8 "$OUT/qwen_short.json" fp8
KV8=1 DEC_T=4096 DEC_BS=8,32,64 NO_PREFILL=1 python "$HERE/vllm_bench.py" "$QWEN" qwen25_7b_fp8 "$OUT/qwen_long.json" fp8
ours b
echo "results in $OUT"
