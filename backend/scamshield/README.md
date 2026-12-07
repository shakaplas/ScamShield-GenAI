# ScamShield-GenAI: model code

Fine-tunes Qwen2.5-7B-Instruct (4-bit QLoRA) into a scam copilot. For a message or
conversation it outputs `is_scam`, `risk_score`, `category`, `psychological_tactics`,
`cited_rule` and `safe_replies`: the same fields as the team data in `../data/`.

It also includes a live call module. It transcribes a call with Whisper and checks it
after every sentence. A phone can be used as the microphone and screen.

Results so far: see [RESULTS.md](RESULTS.md).
Run every command from this `scamshield/` folder. Needs an NVIDIA GPU (tested on a 16 GB
RTX 4080 SUPER; 8 GB cards get smaller settings automatically).

## Files
| File | What it does |
|---|---|
| `common.py` | Prompt, output format, parser, data loader, model loading. Shared by all scripts |
| `prepare_data.py` | Team data (`../data/`) -> `data/train|val|test.jsonl`: removes duplicates, splits by conversation, copies `rag_docs` |
| `prepare_scam_detector.py` | Splits the HF scam-detector messages into the test set `data/test_tw.jsonl` and generation seeds `data/seeds/` (near-duplicates never cross) |
| `fetch_165.py` | Downloads the 165 Fraud Rumor Refutation Zone (data.gov.tw #38262) into `rag_docs` |
| `build_rag.py` | Builds the bge-m3 / FAISS index from `data/rag_docs/` |
| `generate_data.py` | Generates training data from the seeds with Qwen, then filters it (schema, label, Simplified Chinese, copied text, test-set overlap) |
| `train_qlora.py` | QLoRA fine-tuning (accepts several comma-separated train/val files) |
| `eval_ablation.py` | base / base+RAG / QLoRA / QLoRA+RAG on a test set |
| `app_demo.py` | Message checker web page (http://127.0.0.1:7860) |
| `live_call.py` | Live call checker web page (http://127.0.0.1:7862), phone mode, terminal test mode |

## Data in this folder
| Path | What |
|---|---|
| `data/test_tw.jsonl` | 300 Taiwan-style messages (151 scam / 149 legit) held out for testing. **Never train on it** |
| `data/seeds/scam_detector.jsonl` | 368 messages used as seeds for `generate_data.py` |
| `data/gen/train.jsonl`, `val.jsonl` | 619 generated copilot examples (549 / 70), split by seed |
| `data/gen/rejected.jsonl` | Generated examples the filters threw out, with the reason |

The first two come from the Hugging Face Space `jerrynnms/scam-detector`
(`NorANDScamInfo_data1.csv`, MIT License, Copyright (c) 2025 jerrynnm).
Generated examples were written by Qwen2.5-7B-Instruct and have **not been fully checked
by a person yet**. Known issues: noisy category names, and some weak `safe_replies`.

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# live_call.py also needs: ffmpeg and parec (Ubuntu: sudo apt install ffmpeg pulseaudio-utils)
```

## Train and evaluate
```bash
python prepare_data.py --repo ..                 # team data -> data/train|val|test.jsonl
python build_rag.py
python train_qlora.py                            # v1: team data only
python train_qlora.py --train data/train.jsonl,data/gen/train.jsonl \
                      --val data/val.jsonl,data/gen/val.jsonl \
                      --output artifacts/qwen25_7b_scamshield_qlora_v2      # v2: + generated data
python eval_ablation.py --tag v1                                            # team test set (20)
python eval_ablation.py --test data/test_tw.jsonl --tag tw_v1               # 300 Taiwan messages
```
Rebuild the generated data (about 1 hour on one GPU):
```bash
python generate_data.py                 # first pass
python generate_data.py --annotate      # annotate messages the model returned without labels
```

## Demos
```bash
python app_demo.py --rag-k 0            # check a message (no RAG = better accuracy in our tests)
python live_call.py                     # live call check on this PC
python live_call.py --phone             # open https://<PC-IP>:7862 on a phone on the same Wi-Fi
python live_call.py --share             # public https link for any network (audio goes via Gradio's servers)
python live_call.py --cli --file call.mp3 --speed 4    # test with a recording in the terminal
```
A phone can't analyze a call that's happening on that same phone: Android and iOS mute
other apps' microphones during calls. Put the call on speaker next to a second device
that runs the page.

Trained adapters (`artifacts/`) are not in git (about 160 MB each). Train them with the
commands above, or ask for a copy.
