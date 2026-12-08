# ScamShield-GenAI: model code and API server

Fine-tunes Qwen2.5-7B-Instruct (4-bit QLoRA) into a scam copilot. For a message, call
transcript or live call it outputs `is_scam`, `risk_score`, `category`, `psychological_tactics`,
`cited_rule` and `safe_replies`. Current model: **v3** (results in [RESULTS.md](RESULTS.md)).

Run every command from this `backend/scamshield/` folder. Needs an NVIDIA GPU (tested on a
16 GB RTX 4080 SUPER; 8 GB cards get smaller settings automatically).

## Connecting the frontend

The frontend (`index.html`, `main-dashboard.html` in the repo root) talks to `api_server.py`.

```bash
python api_server.py            # http://localhost:8000, loads Whisper + the v3 model (~30 s)
```
Open the frontend, switch **Demo mode → Live mode**, and keep the server URL `http://localhost:8000`.
If the server runs on another computer on the same network, use `http://<that-PC's-IP>:8000`.

| Endpoint | Request | Response |
|---|---|---|
| `POST /predict/sms` | JSON `{"text": "..."}` | `{"segments": [Segment], "verdict": {...}}` |
| `POST /predict/audio` | multipart form, field `file` (mp3/wav/m4a/webm...) | `{"segments": [Segment, ...], "verdict": {...}, "transcript": [...]}`: the call is checked at 3 points, one segment each |
| `WS /ws/live` | binary audio chunks (browser `MediaRecorder`, e.g. every 2.5 s) | one Segment (JSON text message) per new piece of speech |
| `GET /metrics` | | `{"precision", "recall", "f1", "fpr", "channels": {"sms", "audio", "live"}, "confusion": {"tp", "fn", "fp", "tn"}}` from the saved v3 test results |
| `GET /health` | | `{"ok": true}` |

```jsonc
// Segment
{
  "text": "USPS: Your parcel is on hold. An unpaid fee of $1.99 is required...",
  "score": 85,                       // model risk 0-100 for everything so far; the UI treats >= 65 as scam
  "signals": [55, 85, 55, 90],       // impersonation, urgency, money or code ask, link reputation (0-100)
  "flags": ["usps-redelivery.top/track", "within 12 hours", "USPS", "fee"],   // phrases to highlight
  "is_scam": true,
  "category": "Customs_Parcel_Phishing",
  "tactics": ["Artificial Urgency", "Phishing Domain Spoofing"],
  "cited_rule": "USPS does not request fees via unsecured websites...",
  "safe_replies": ["I will check my tracking information on the official USPS website...", "..."]
}
```
- `score`, `is_scam`, `category`, `tactics`, `cited_rule` and `safe_replies` come from the model.
  `signals` and `flags` are explanations for the UI (keyword rules plus the model's tactics), not a second model.
- About 4-6 s per check on the GPU. An audio clip takes about 3 checks plus transcription.
- CORS is open (`*`), and the server sends `Access-Control-Allow-Private-Network`, so the
  GitHub Pages site can call a server on `localhost`.
- `/metrics` channels: `sms` = Taiwan messages + real English SMS, `audio` = transcribed phone calls
  (zh + en), `live` = calls through Whisper (Chinese-accented English + real robocall recordings).

**The trained model is not in git** (`artifacts/`, about 160 MB). Without it the server won't start.
Either run the server on the PC that has it (and connect over the network as above), or ask for a
copy of `artifacts/qwen25_7b_scamshield_qlora_v3/` and put it in the same place.

## Other demos
```bash
python app_demo.py                      # message checker web page (http://127.0.0.1:7860)
python live_call.py                     # live call check on this PC
python live_call.py --phone             # open https://<PC-IP>:7862 on a phone on the same Wi-Fi
python live_call.py --share             # public https link for any network (audio goes via Gradio's servers)
python live_call.py --cli --file call.mp3 --speed 4    # test with a recording in the terminal
```
A phone can't analyze a call that's happening on that same phone: Android and iOS mute other apps'
microphones during calls. Put the call on speaker next to a second device that runs the page.
All demos use v3 without RAG by default; `--adapter artifacts/qwen25_7b_scamshield_qlora` runs v1.

## Files
| File | What it does |
|---|---|
| `common.py` | Prompt, output format, category list, parser, data loader, model loading. Shared by all scripts |
| `api_server.py` | **API for the frontend** (FastAPI: SMS, audio upload, live WebSocket, metrics) |
| `app_demo.py`, `live_call.py` | Gradio demos (message checker; live call checker with phone mode) |
| `prepare_data.py` | Team data (`../data/`) -> `data/train|val|test.jsonl`: removes duplicates, splits by conversation, copies `rag_docs` |
| `prepare_scam_detector.py` | Splits the HF scam-detector messages into the test set `data/test_tw.jsonl` and generation seeds `data/seeds/` |
| `fetch_165.py`, `build_rag.py` | 165 Fraud Rumor Refutation Zone download; bge-m3 / FAISS index |
| `generate_data.py` | v2 data: generates copilot examples from the seeds with Qwen, then filters them |
| `normalize_categories.py` | v3: maps the 259 generated category names onto the fixed list in `common.py` |
| `gen_contrastive.py` | v3: domain twins (same notice, fake vs real domain) and LINE friend-hijack chats |
| `transcribe_calls.py` | Batch Whisper transcription of call recordings (zip or folder) |
| `build_external.py` | v3: external call / SMS datasets -> labelled training and test files (`labels`, `collect`, `annotate`, `filter`, `accent`, `mix`) |
| `make_accent_calls.py` | Test set: English calls with a Chinese-accented caller (Edge TTS, phone-line filter) |
| `train_qlora.py` | QLoRA fine-tuning (accepts several comma-separated train/val files) |
| `eval_ablation.py` | base / base+RAG / QLoRA / QLoRA+RAG on a test set |
| `run_v3.sh`, `progress_v3.py` | Whole v3 pipeline in one command; live progress screen |

## Data in this folder
| Path | What |
|---|---|
| `data/test_tw.jsonl` | 300 Taiwan-style messages held out for testing. **Never train on it** |
| `data/seeds/scam_detector.jsonl` | 368 messages used as seeds for `generate_data.py` |
| `data/gen/` | v2 generated examples (549 train / 70 val) and the rejected ones with the reason |
| `data/v3/gen_*.jsonl` | the same generated examples with cleaned categories |
| `data/v3/contrastive_*.jsonl` | 733 domain twins and LINE chats (662 train / 71 val) |

The seeds and `test_tw` come from the Hugging Face Space `jerrynnms/scam-detector`
(`NorANDScamInfo_data1.csv`, MIT License, Copyright (c) 2025 jerrynnm). Generated examples were
written by Qwen2.5-7B-Instruct and have **not been fully checked by a person**. Some scam domains in
`contrastive_*` are real reported scam sites from the 165 fake-website list (data.gov.tw #160055):
do not open them.

## External datasets (v3, not in git)
Put them in an `external_datasets/` folder next to this `scamshield/` folder (the scripts read `../external_datasets/`, i.e. `backend/external_datasets/`), or change `ROOT` in `build_external.py`. Do not commit them.

| Dataset | Use | License |
|---|---|---|
| [TeleAntiFraud-28k](https://huggingface.co/datasets/JimmyMa99/TeleAntiFraud) (gated: accept on HF) | Chinese call audio, transcribed with Whisper | Apache-2.0 |
| [BothBosu scam-dialogue](https://huggingface.co/datasets/BothBosu/scam-dialogue), single-agent, multi-agent | English call dialogues | Apache-2.0 |
| [SmishTank](https://smishtank.com/dataset) | Real reported smishing SMS | see site |
| Mendeley SMS Phishing (doi 10.17632/f45bkkt8pr.1) | English smishing + normal SMS | CC BY 4.0 |
| [NCSU robocall audio](https://github.com/wspr-ncsu/robocall-audio-dataset) | **Test only** | CC BY-ND 4.0 |
| 165 fake investment websites (data.gov.tw #160055) | Real scam domains for domain twins | Government open data |

## Setup
```bash
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# audio also needs ffmpeg (Ubuntu: sudo apt install ffmpeg pulseaudio-utils)
```

## Train and evaluate
```bash
python prepare_data.py --repo ..                 # team data -> data/train|val|test.jsonl
python build_rag.py
python train_qlora.py                            # v1: team data only
bash run_v3.sh                                   # v3: see RESULTS.md "Reproduce" for the steps before it
python eval_ablation.py --test data/test_tw.jsonl --setups qlora \
    --adapter artifacts/qwen25_7b_scamshield_qlora_v3 --tag tw_v3
```
