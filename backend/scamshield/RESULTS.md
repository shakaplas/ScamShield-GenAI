# ScamShield model results (updated 2026-12-08)

Base model: Qwen2.5-7B-Instruct, 4-bit QLoRA, RTX 4080 SUPER 16 GB.
**The demos (`app_demo.py`, `live_call.py`) now use v3, without RAG.**

| Model | Trained on |
|---|---|
| v1 | team data: 152 examples, 38 conversations, 8 categories |
| v2 | team data + 549 generated examples (`generate_data.py`, seeds from the HF scam-detector set, rules grounded on 165 material) |
| **v3** | 7,847 examples: v2's data with cleaned categories, plus targeted examples for the v2 blind spots, plus real phone calls and SMS (details below) |

## v3 (2026-12-08)

### Training data
| Part | Examples | Source |
|---|---|---|
| Team data | 152 (repeated 3×) | `data/train.jsonl` |
| Generated (v2), categories cleaned | 549 | `data/v3/gen_train.jsonl` (`normalize_categories.py`: 259 names → fixed list in `common.py`) |
| Domain twins | 500 = 250 pairs (repeated 2×) | `gen_contrastive.py`: same notice twice. The scam links to a look-alike domain (real ones from the 165 fake-website list, or built from its patterns); the real one links only to the official domain. 20 real organizations (MOF, NHI, NIA, MVDIS, ETC, Post, banks, Shopee, 7-11...) |
| LINE chats | 162 = 101 hijack scams + 61 real friend chats (repeated 2×) | `gen_contrastive.py`: hijacked friend asks to borrow money, forward an SMS code, vote, or buy game points; plus real friend chats about money |
| Chinese phone calls | 1,158 | TeleAntiFraud-28k audio, transcribed with Whisper (`transcribe_calls.py`), converted to Traditional |
| English phone calls | 2,943 | BothBosu scam-dialogue / single-agent / multi-agent |
| English SMS | 1,417 | SmishTank (real reported smishing, 2022-24) + Mendeley SMS phishing (smishing + normal SMS) |

Copilot fields (risk, category, tactics, cited_rule, safe_replies) for the external data were written by Qwen given the true label (`build_external.py annotate`). 2,811 were filtered out (near-duplicates, inconsistent risk, invented rule numbers, long cited_rule). Training: 2 epochs, 2.3 h.

### Results (accuracy; none of these test sets was used for training)
| Test set | n | v1 | v2 | **v3** | Notes |
|---|---|---|---|---|---|
| Taiwan messages (`test_tw`) | 300 | 96.3% | 96.3% | **97.0%** | v3: missed scams 7 (same as v1), false alarms 1.3% |
| Team conversations (`test`) | 20 | 95% | 90% | **95%** | |
| Chinese phone calls (TeleAntiFraud test split) | 400 | 96.5% | – | **98.2%** | v3 false alarms 3.5% → 0% |
| English phone calls (BothBosu held out) | 400 | 95.5% | – | **100%** | |
| English SMS, real (SmishTank + Mendeley held out) | 221 | 95.0% | – | **96.8%** | scam recall 93.8% → 97.3% |
| Chinese-accented English calls (`make_accent_calls.py`) | 200 | 87.5% | – | **99.0%** | v1 flagged 26% of normal calls; v3 2% |
| Real US robocall recordings (NCSU, all scams) | 300 | **96.7%** | – | 88.7% | see limitations |

Average time per check: 4.2 s with v3 (v1 5.2 s). Valid JSON with all fields: 100% on every test set.

### Known limitations of v3
1. **"Press 1" robocalls aimed at Chinese speakers.** Of the 34 robocall misses: 15 are one campaign ("FedEx: your parcel was delivered twice, press 1 for English, 2 for Chinese"), 8 are fake "Chinese Consulate / embassy notice" calls, 7 are fake utility shut-off or billing calls, and 4 are garbled audio or not really scams (a sales ad, a call-screening message). The first two are classic scams against Chinese-speaking students. These are short automated intros with no link, and v3 learned that an official-sounding notice without a link is legitimate. In a real call the scam becomes obvious after "press 1" (a person asks for ID or a fee), and on full conversations v3 scored 98–100%. Still, the opening message should already raise an alarm.
2. **Look-alike domains: partly fixed.** v3 now catches `gov-help2025.org`, but still misses `epidemic-aid.mohw.org` (real: `mohw.gov.tw`) and `health.g0v.tw` (zero for "o"). The generator never made "real name + wrong ending" or digit-swap domains.
3. **Few Chinese scam calls in training.** The duplicate filter removed most TeleAntiFraud scam calls (many are near-identical scripts): only 256 scam vs 902 normal made it in.
4. The robocall recordings (CC BY-ND) are used only as a test set, never for training.

### Next fix (v3.1, about 4.5 h, not started)
1. About 150 generated "press 1" robocall scripts (parcel, customs, consulate / embassy, utility shut-off, bank) in English and Chinese, paired with real automated notices.
2. Two more look-alike patterns: real agency name with a wrong ending (`mohw.org`, `nhi.com`), and digit swaps (`g0v`, `paypa1`).
3. Loosen the duplicate filter for Chinese calls (~1,000 scam calls instead of 256).

### Reproduce
```bash
python normalize_categories.py
python gen_contrastive.py --pairs 300 --line 200
python build_external.py labels
python transcribe_calls.py --zip <TeleAntiFraud audio.zip> --list data/ext/tele_audio_list.txt --language zh --out data/ext/tele_transcripts.jsonl
python transcribe_calls.py --dir <robocall audio folder> --language en --out data/ext/robocall_transcripts.jsonl
python make_accent_calls.py --limit 200          # optional test set, needs internet
bash run_v3.sh                                   # collect, label, filter, mix, train, evaluate
```
External datasets are not in git (size and licenses); see "External datasets" in README.md for where to get them.

---

# Earlier results (2026-12-03)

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

## Decision (2026-12-03, replaced by v3 on 2026-12-08)

For an anti-scam tool a missed scam costs more than a false alarm, so the **demo stayed on v1** (`artifacts/qwen25_7b_scamshield_qlora`). v2 is saved at `artifacts/qwen25_7b_scamshield_qlora_v2`.

Next data fix (v3):
1. Generate scam examples that copy official wording but use fake domains (gov-look-alike, .org/.com instead of .gov.tw).
2. Make the legitimate twins point only to real domains (.gov.tw, the bank's own site).
3. Have a teammate spot-check `data/gen/train.jsonl`. Categories are noisy (258 names), and a few test_tw labels look wrong (e.g. "請轉帳至 700-1234-5678" labeled normal).
