#!/usr/bin/env bash
# v3 pipeline: label -> filter -> mix -> train -> evaluate. Run after transcription has finished.
#   bash run_v3.sh 2>&1 | tee log_v3.txt
set -euo pipefail
cd "$(dirname "$0")"
PY=venv/bin/python

$PY gen_contrastive.py --filter-only
$PY build_external.py collect
$PY build_external.py annotate --batch-size 12
$PY build_external.py filter
$PY build_external.py mix

if [ -f ../external_datasets/accent_calls/manifest.jsonl ]; then
  $PY transcribe_calls.py --dir ../external_datasets/accent_calls/wav --language en --out data/ext/accent_transcripts.jsonl
  $PY build_external.py accent
fi

$PY train_qlora.py --train data/v3/mix_train.jsonl --val data/v3/mix_val.jsonl \
    --epochs 2 --rag-prob 0.25 --output artifacts/qwen25_7b_scamshield_qlora_v3

# evaluate v3 (and v1 for comparison on the new test sets) without RAG, as the demo runs
head -n 300 data/ext/test_robocall_en.jsonl > data/ext/test_robocall_en_300.jsonl
for T in test_tw:data/test_tw.jsonl team:data/test.jsonl calls_zh:data/ext/test_calls_zh.jsonl \
         calls_en:data/ext/test_calls_en.jsonl sms_en:data/ext/test_sms_en.jsonl \
         robocall:data/ext/test_robocall_en_300.jsonl accent:data/ext/test_accent_en.jsonl; do
  NAME=${T%%:*}; FILE=${T#*:}
  [ -f "$FILE" ] || continue
  $PY eval_ablation.py --test "$FILE" --setups qlora --adapter artifacts/qwen25_7b_scamshield_qlora_v3 --tag "${NAME}_v3"
  if [ "$NAME" != test_tw ] && [ "$NAME" != team ]; then
    $PY eval_ablation.py --test "$FILE" --setups qlora --adapter artifacts/qwen25_7b_scamshield_qlora --tag "${NAME}_v1"
  fi
done
echo "v3 done"
