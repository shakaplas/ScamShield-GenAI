"""Make English phone-call audio with a Chinese-accented caller (test set for live_call.py).

No public English scam-call audio with Chinese-accented speakers exists, so this builds it:
the BothBosu dialogue scripts (held-out test split only) are spoken with Microsoft
Edge neural voices. The CALLER (scammer, or the legitimate caller) uses a Mandarin /
Taiwanese / Cantonese voice reading English, which gives Chinese-accented English; the
person receiving the call uses a native English voice. The result is band-limited to
300-3400 Hz at 8 kHz with light line noise, like a real phone call.

Needs internet (edge-tts sends the script text, which is public dataset text, to Microsoft).

    python make_accent_calls.py --limit 10          # try a few
    python make_accent_calls.py                     # all test-split dialogues (~480)
Output: ../external_datasets/accent_calls/{wav/*.wav, manifest.jsonl}
"""
import argparse
import asyncio
import json
import random
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

from build_external import ROOT, read_jsonl, split_dialogue  # noqa: F401  (same splits as training)
from common import DATA_DIR

OUT = ROOT / "accent_calls"
CALLER_VOICES = ["zh-CN-YunxiNeural", "zh-CN-YunjianNeural", "zh-CN-YunyangNeural", "zh-CN-XiaoxiaoNeural",
                 "zh-CN-XiaoyiNeural", "zh-TW-HsiaoChenNeural", "zh-TW-HsiaoYuNeural",
                 "zh-HK-WanLungNeural", "zh-HK-HiuMaanNeural", "zh-HK-HiuGaaiNeural"]
RECEIVER_VOICES = ["en-US-GuyNeural", "en-US-JennyNeural", "en-US-AriaNeural", "en-GB-RyanNeural",
                   "en-GB-SoniaNeural", "en-IN-NeerjaNeural", "en-AU-NatashaNeural"]
TAGGED = re.compile(r"\s*\b(caller|receiver|suspect|innocent)\s*:\s*", re.I)
FILES = {"scam-dialogue": ("scam-dialogue_all.csv", "label"),
         "single-agent-scam-dialogue": ("single-agent-scam-dialogue_all.csv", "labels"),
         "agent": ("agent_conversation_all.csv", "labels")}


def tagged_turns(text):
    parts = TAGGED.split(text)
    out = []
    for i in range(1, len(parts) - 1, 2):
        who = parts[i].lower()
        utt = parts[i + 1].strip()
        if utt:
            out.append(("caller" if who in ("caller", "suspect") else "receiver", utt))
    return out


def decode(data):
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                          "-ar", "16000", "pipe:1"], input=data, capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0


def phone_line(x, rng):
    sos = butter(4, [300, 3400], btype="band", fs=16000, output="sos")
    y = sosfilt(sos, x)
    y = resample_poly(resample_poly(y, 1, 2), 2, 1)  # through 8 kHz and back
    y = y + rng.normal(0, 0.004, len(y))
    return np.clip(y / (np.abs(y).max() + 1e-9) * 0.8, -1, 1)


async def tts(text, voice, tries=4):
    import edge_tts
    for k in range(tries):
        try:
            buf = b""
            async for chunk in edge_tts.Communicate(text, voice).stream():
                if chunk["type"] == "audio":
                    buf += chunk["data"]
            if buf:
                return buf
        except Exception:
            pass
        await asyncio.sleep(1.5 * (k + 1))
    raise RuntimeError(f"TTS failed for {voice}")


async def make_call(item, sem, rng):
    async with sem:
        caller_v = rng.choice(CALLER_VOICES)
        recv_v = rng.choice(RECEIVER_VOICES)
        pieces = []
        for who, utt in item["tagged"]:
            voice = caller_v if who == "caller" else recv_v
            try:
                audio = decode(await tts(utt, voice))
            except RuntimeError:
                if who == "caller":  # fall back to another accented voice
                    caller_v = rng.choice([v for v in CALLER_VOICES if v != caller_v])
                    audio = decode(await tts(utt, caller_v))
                else:
                    raise
            pieces += [audio, np.zeros(int(16000 * rng.uniform(0.3, 0.8)), np.float32)]
        wav = phone_line(np.concatenate(pieces), np.random.default_rng(rng.randint(0, 10**9)))
        path = OUT / "wav" / f"{item['id']}.wav"
        wavfile.write(path, 16000, (wav * 32767).astype(np.int16))
        return {"file": f"wav/{path.name}", "id": item["id"], "is_scam": item["is_scam"], "type": item["type"],
                "caller_voice": caller_v, "receiver_voice": recv_v, "duration": round(len(wav) / 16000, 1),
                "caller_text": [u for w, u in item["tagged"] if w == "caller"]}


async def run(items, workers, seed):
    sem = asyncio.Semaphore(workers)
    rng = random.Random(seed)
    done = {r["id"] for r in read_jsonl(OUT / "manifest.jsonl")}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} calls, {len(todo)} to make", flush=True)
    with (OUT / "manifest.jsonl").open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), workers * 2):
            results = await asyncio.gather(*(make_call(it, sem, rng) for it in todo[b:b + workers * 2]),
                                           return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    print("  failed:", str(r)[:100])
                else:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(b + workers * 2, len(todo))}/{len(todo)}", flush=True)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    (OUT / "wav").mkdir(parents=True, exist_ok=True)

    test_ids = {r["id"] for r in read_jsonl(DATA_DIR / "ext" / "bare.jsonl")
                if r["source"].startswith("bothbosu") and r["split"] == "test"}
    items = []
    for prefix, (fname, col) in FILES.items():
        df = pd.read_csv(ROOT / "bothbosu" / fname)
        for i, r in df.iterrows():
            rid = f"bb-{fname.split('_')[0]}-{i}"
            if rid in test_ids:
                tagged = tagged_turns(str(r["dialogue"]))
                if tagged and any(w == "caller" for w, _ in tagged):
                    items.append({"id": rid, "is_scam": bool(int(r[col])), "type": r["type"], "tagged": tagged})
    random.Random(args.seed).shuffle(items)
    asyncio.run(run(items[: args.limit], args.workers, args.seed))
    m = read_jsonl(OUT / "manifest.jsonl")
    print(f"{len(m)} calls in {OUT}/manifest.jsonl ({sum(r['is_scam'] for r in m)} scam), "
          f"{sum(r['duration'] for r in m) / 3600:.1f} h audio")


if __name__ == "__main__":
    main()
