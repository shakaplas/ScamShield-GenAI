"""HTTP + WebSocket API for the ScamShield frontend (index.html / main-dashboard.html).

    python api_server.py                     # http://localhost:8000 (loads Whisper + the v3 model, ~30 s)
    python api_server.py --port 8000 --host 0.0.0.0 --adapter artifacts/qwen25_7b_scamshield_qlora_v3

Endpoints (the contract the frontend already uses):
  POST /predict/sms     JSON {"text": "..."}             -> {"segments": [Segment], "verdict": {...}}
  POST /predict/audio   multipart form, field "file"     -> {"segments": [Segment, ...], "verdict": {...}}
  WS   /ws/live         send audio chunks (MediaRecorder, any format ffmpeg reads), receive one Segment
                        per new piece of speech
  GET  /metrics         precision / recall / f1 / fpr, per-channel accuracy, confusion matrix
                        (computed from the saved v3 evaluation results)
  GET  /health

Segment = {"text": str, "score": 0-100, "signals": [impersonation, urgency, money_or_code, link] (0-100 each),
           "flags": [phrases to highlight], "is_scam": bool, "category": str, "tactics": [...],
           "cited_rule": str, "safe_replies": [...]}
"score" is the model's risk_score for everything heard so far; the frontend treats >= 65 as a scam.
"signals" and "flags" are explanations for the UI: keyword rules plus the model's tactics, not a second model.
"""
import argparse
import asyncio
import json
import re
import subprocess
import threading
from pathlib import Path

import numpy as np

from common import ARTIFACTS, DEMO_ADAPTER, build_messages, generate, hardware_profile, load_quantized_base, load_tokenizer, parse_output

MAX_MODEL_CHARS = 1400  # same window as live_call.py

# ----------------------------------------------------------------------------------------------
# Explanations for the UI: the 4 signal bars and the highlighted phrases
# ----------------------------------------------------------------------------------------------
SIGNAL_RULES = [
    ("impersonation",
     r"\b(officer|police|detective|agent|IRS|SSA|social security|customs|immigration|consulate|embassy|"
     r"government|ministry|court|prosecutor|bank|FedEx|UPS|USPS|DHL|Amazon|Apple|Microsoft|PayPal|Netflix|"
     r"support team|customer service|security department|billing department)\b|"
     r"警察|警官|檢察官|法院|移民署|海關|財政部|國稅局|健保署|監理|銀行|客服|專員|領事館|大使館|郵局|【[^】]{2,12}】",
     ("impersonat", "authority", "official", "trust", "credib", "brand", "pretext")),
    ("urgency",
     r"\b(urgent|urgently|immediately|right now|today|within \d+ ?(hours?|minutes?|days?)|final notice|last notice|"
     r"last time|expires?|suspend(ed)?|locked|frozen|arrest|warrant|legal action|deadline|act now)\b|"
     r"立即|立刻|馬上|今天|今日|盡快|逾期|停用|凍結|註銷|最後一次|限時|小時內|拘提|通緝|否則|異常|涉嫌|洗錢|風險",
     ("urgen", "time", "threat", "fear", "pressure", "scarcity", "panic", "deadline")),
    ("money_or_code",
     r"\b(pay|payment|fee|fine|transfer|wire|deposit|gift ?cards?|bitcoin|crypto|refund|OTP|verification code|"
     r"code|password|PIN|card number|bank account|account number|SSN|social security number|press \d|"
     r"invest(ment)?|returns?|profit|guaranteed|personal (information|details))\b|"
     r"轉帳|匯款|付款|繳費|繳納|手續費|保證金|點數|禮品卡|驗證碼|驗證|密碼|卡號|帳號|帳戶|賬戶|身分證|身份證|個資|基本資訊|個人資料|ATM|解除分期|監管|投資|收益|獲利|穩賺|保本|高報酬|按\s*[一二1-9]",
     ("money", "payment", "financial", "credential", "personal information", "data", "otp", "code", "greed", "reward")),
]
URL_RE = re.compile(r"(?:https?://)?(?:www\.)?((?:[a-z0-9-]+\.)+[a-z]{2,})(/[^\s，。、)）]*)?", re.I)
OFFICIAL = re.compile(r"(\.gov\.tw|\.edu\.tw|\.gov|^(?:www\.)?(mof|etax\.nat|nhi|mohw|mol|immigration|mvdis|npa|165\.npa|"
                      r"post|water)\.gov\.tw|fetc\.net\.tw|taipower\.com\.tw|cht\.com\.tw|cathaybk\.com\.tw|esunbank\.com|"
                      r"ctbcbank\.com|bot\.com\.tw|shopee\.tw|7-11\.com\.tw|t-cat\.com\.tw|line\.me|usps\.com|fedex\.com|"
                      r"amazon\.com|apple\.com|paypal\.com|irs\.gov|ssa\.gov)$", re.I)
_COMPILED = [(name, re.compile(rx, re.I), cues) for name, rx, cues in SIGNAL_RULES]


def explain(text, verdict):
    """-> (signals [4 ints], flags [str]) for the UI."""
    tactics = " ".join(verdict.get("psychological_tactics") or []).lower()
    scam = bool(verdict.get("is_scam"))
    signals, flags = [], []
    for name, rx, cues in _COMPILED:
        hits = [m.group(0) for m in rx.finditer(text)]
        val = (40 + 15 * min(len(set(h.lower() for h in hits)), 3)) if hits else 0
        if any(c in tactics for c in cues):
            val += 30
        if not scam:
            val *= 0.35
        signals.append(int(min(100, val)))
        flags += hits[:3]
    domains = [m.group(1).lower() for m in URL_RE.finditer(text) if "." in m.group(1) and not m.group(1)[0].isdigit()]
    if domains:
        bad = [d for d in domains if not OFFICIAL.search(d)]
        link = (90 if scam else 45) if bad else 8
        flags += [m.group(0) for m in URL_RE.finditer(text) if m.group(1).lower() in bad][:2]
    else:
        link = 0
    signals.append(link)
    seen, out = set(), []
    for f in flags:  # unique, longest first so highlighting does not split phrases
        if f.strip() and f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return signals, sorted(out, key=len, reverse=True)[:8]


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, adapter, whisper_size, language):
        import torch  # noqa: F401  (load before ctranslate2 so cuDNN is found)
        from faster_whisper import WhisperModel
        from opencc import OpenCC
        from peft import PeftModel
        print("Loading Whisper ...", flush=True)
        self.whisper = WhisperModel(whisper_size, device="cuda", compute_type="int8_float16")
        print(f"Loading ScamShield model ({adapter}) ...", flush=True)
        cfg = hardware_profile()
        self.tok = load_tokenizer()
        self.model = PeftModel.from_pretrained(load_quantized_base(cfg["dtype"]), adapter)
        self.model.eval()
        self.s2t = OpenCC("s2twp")
        self.language = language
        self.gpu = threading.Lock()  # one GPU job at a time

    def check(self, turns):
        """Model verdict for the conversation so far (the latest turns that fit the window)."""
        tail, total = [], 0
        for t in reversed(turns):
            if total + len(t) > MAX_MODEL_CHARS and tail:
                break
            tail.insert(0, t)
            total += len(t)
        with self.gpu:
            raw, _ = generate(self.model, self.tok, build_messages(tail, None))
        v = parse_output(raw) or {"is_scam": False, "risk_score": 0, "category": "unknown",
                                  "psychological_tactics": [], "cited_rule": "", "safe_replies": [],
                                  "error": "model answer was not valid JSON"}
        r = v.get("risk_score")
        v["risk_score"] = int(r) if isinstance(r, (int, float)) and not isinstance(r, bool) else (90 if v["is_scam"] else 10)
        return v

    def transcribe(self, audio):
        with self.gpu:
            segs, info = self.whisper.transcribe(audio, language=self.language, beam_size=1, vad_filter=True,
                                                 condition_on_previous_text=False)
            sents = [s.text.strip() for s in segs if s.text.strip() and not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
        if (info.language or "").startswith("zh"):
            sents = [self.s2t.convert(s) for s in sents]
        return sents


def segment(text, verdict, context_text=None):
    signals, flags = explain(context_text or text, verdict)
    flags = [f for f in flags if f in text]  # highlight only what is in this piece
    return {"text": text, "score": verdict["risk_score"], "signals": signals, "flags": flags,
            "is_scam": verdict["is_scam"], "category": verdict.get("category"),
            "tactics": verdict.get("psychological_tactics", []), "cited_rule": verdict.get("cited_rule", ""),
            "safe_replies": verdict.get("safe_replies", [])}


def decode(data: bytes) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                          "-ar", "16000", "pipe:1"], input=data, capture_output=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


# ----------------------------------------------------------------------------------------------
# Metrics for the dashboard (from saved evaluation predictions)
# ----------------------------------------------------------------------------------------------
CHANNEL_SETS = {  # which held-out test sets stand for which frontend channel
    "sms": ["test_tw_v3", "sms_en_v3"],          # Taiwan messages + real English SMS
    "audio": ["calls_zh_v3", "calls_en_v3"],     # transcribed phone calls (zh + en)
    "live": ["accent_v3", "robocall_v3"],        # calls through Whisper: accented English + real robocalls
}


def compute_metrics():
    def counts(tag):
        p = ARTIFACTS / f"eval_predictions_{tag}.jsonl"
        c = dict(tp=0, fn=0, fp=0, tn=0)
        if not p.exists():
            return c
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("setup") != "qlora":
                continue
            pred = bool(r.get("pred"))
            c[("tp" if pred else "fn") if r["label"] else ("fp" if pred else "tn")] += 1
        return c

    total = dict(tp=0, fn=0, fp=0, tn=0)
    channels = {}
    for ch, tags in CHANNEL_SETS.items():
        c = dict(tp=0, fn=0, fp=0, tn=0)
        for t in tags:
            for k, v in counts(t).items():
                c[k] += v
        n = sum(c.values())
        channels[ch] = round((c["tp"] + c["tn"]) / n, 4) if n else 0
        for k in total:
            total[k] += c[k]
    tp, fn, fp, tn = total["tp"], total["fn"], total["fp"], total["tn"]
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0,
            "fpr": round(fp / (fp + tn), 4) if fp + tn else 0,
            "channels": channels, "confusion": total,
            "model": "v3", "test_sets": CHANNEL_SETS}


# ----------------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------------
def create_app(engine, audio_checkpoints=3):
    from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    app = FastAPI(title="ScamShield API")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def private_network(request, call_next):  # lets the https GitHub Pages site call localhost
        resp = await call_next(request)
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp

    class SmsIn(BaseModel):
        text: str

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/metrics")
    def metrics():
        return compute_metrics()

    @app.post("/predict/sms")
    async def predict_sms(body: SmsIn):
        text = body.text.strip()
        if not text:
            return {"segments": [], "verdict": None}
        v = await asyncio.to_thread(engine.check, [text])
        return {"segments": [segment(text, v)], "verdict": v}

    @app.post("/predict/audio")
    async def predict_audio(file: UploadFile = File(...)):
        audio = decode(await file.read())
        if len(audio) < 8000:
            return {"segments": [], "verdict": None, "error": "could not read audio"}
        sents = await asyncio.to_thread(engine.transcribe, audio)
        if not sents:
            return {"segments": [], "verdict": None, "transcript": []}
        # check the call at a few points, like a live call: each segment shows the risk at that moment
        k = min(audio_checkpoints, len(sents))
        cuts = sorted({round(len(sents) * (i + 1) / k) for i in range(k)})
        segs, start, v = [], 0, None
        for c in cuts:
            v = await asyncio.to_thread(engine.check, sents[:c])
            segs.append(segment(" ".join(sents[start:c]), v, " ".join(sents[:c])))
            start = c
        return {"segments": segs, "verdict": v, "transcript": sents}

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        buf = bytearray()          # MediaRecorder chunks only decode as one growing file
        done_samples = 0
        turns = []
        new_data = asyncio.Event()
        closed = False

        async def worker():
            nonlocal done_samples
            while not closed:
                await new_data.wait()
                new_data.clear()
                audio = await asyncio.to_thread(decode, bytes(buf))
                fresh = audio[done_samples:]
                if len(fresh) < 16000 * 1.5:   # wait for at least 1.5 s of new audio
                    continue
                done_samples = len(audio)
                sents = await asyncio.to_thread(engine.transcribe, fresh)
                text = " ".join(sents).strip()
                if len(text.replace(" ", "")) < 2:
                    continue
                turns.append(text)
                v = await asyncio.to_thread(engine.check, turns)
                await ws.send_text(json.dumps(segment(text, v, " ".join(turns)), ensure_ascii=False))

        task = asyncio.create_task(worker())
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data:
                    buf.extend(data)
                    new_data.set()
        except WebSocketDisconnect:
            pass
        finally:
            closed = True
            new_data.set()
            task.cancel()

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--adapter", default=str(DEMO_ADAPTER))
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--language", default=None, help="force Whisper language (zh / en); default: auto")
    ap.add_argument("--audio-checkpoints", type=int, default=3, help="model checks per uploaded audio clip")
    args = ap.parse_args()
    if not Path(args.adapter).exists():
        raise SystemExit(f"adapter not found: {args.adapter} (train it, or ask the model owner for a copy)")
    import uvicorn
    engine = Engine(args.adapter, args.whisper, args.language)
    uvicorn.run(create_app(engine, args.audio_checkpoints), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
