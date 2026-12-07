# ScamShield model results (2026-12-03)

Base model: Qwen2.5-7B-Instruct, 4-bit QLoRA, RTX 4080 SUPER 16 GB.

| Model | Trained on |
|---|---|
| v1 | team data: 152 examples, 38 conversations, 8 categories |
| v2 | team data + 549 generated examples (`generate_data.py`, seeds from the HF scam-detector set, rules grounded on 165 material) |

## Test 1: 300 real-style Taiwan messages (`data/test_tw.jsonl`, never used for training)

| Setup | Accuracy | Scam F1 | Missed scams | False alarms on legit | Full schema | s / message |
|---|---|---|---|---|---|---|
| Plain Qwen | 93.7% | 0.937 | 9 / 151 | 6.7% | 89% | 1.8 |
| Plain Qwen + RAG | 91.7% | 0.916 | 15 / 151 | 6.7% | 93% | 2.2 |
| v1 | 96.3% | 0.963 | 7 / 151 | 2.7% | 100% | 5.2 |
| v1 + RAG | 93.3% | 0.932 | 15 / 151 | 3.4% | 100% | 5.7 |
| v2 | 96.3% | 0.963 | 10 / 151 | **0.7%** | 100% | **4.4** |
| v2 + RAG | 95.3% | 0.952 | 13 / 151 | 0.7% | 100% | 4.6 |

## Test 2: team's 20 held-out conversations (`data/test.jsonl`)

| Setup | Accuracy | False alarms | Risk-score error |
|---|---|---|---|
| Plain Qwen + RAG | 95% | 1 / 6 | 8.9 |
| v1 / v1 + RAG | 95% / 95% | 0 / 6 | 7.5 / 3.7 |
| v2 / v2 + RAG | 90% / 95% | 1 / 6 | 12.2 / 8.6 |

20 examples only: one mistake = 5 points.

## What we learned

- Fine-tuning beats plain Qwen on unseen messages, with fewer false alarms and always-valid output.
- RAG makes the scam/legit decision worse. The 165 passages are mostly "this rumor is false" articles and push the model toward "legitimate". Use RAG for `cited_rule` only.
- v2 made the model more careful about flagging. It has almost no false alarms (1 of 149) and is faster, but it misses more scams.
  - Its new misses are **fake government subsidy texts with look-alike links** (`gov-help2025.org`, `epidemic-aid.mohw.org`). The legitimate "twin" examples taught it that official-sounding notices are safe. It never learned to check the link's domain.
- v2 still misses LINE_Friend_Hijack on test 2, and so did v1.

## Decision

For an anti-scam tool a missed scam costs more than a false alarm, so the **demo stays on v1** (`artifacts/qwen25_7b_scamshield_qlora`). v2 is saved at `artifacts/qwen25_7b_scamshield_qlora_v2`.

Next data fix (v3):
1. Generate scam examples that copy official wording but use fake domains (gov-look-alike, .org/.com instead of .gov.tw).
2. Make the legitimate twins point only to real domains (.gov.tw, the bank's own site).
3. Have a teammate spot-check `data/gen/train.jsonl`. Categories are noisy (258 names), and a few test_tw labels look wrong (e.g. "請轉帳至 700-1234-5678" labeled normal).
