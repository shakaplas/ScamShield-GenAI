"""Transcribe call recordings with faster-whisper (for building training / test data).

Sources:
  --zip  audio.zip --list paths.txt   files inside a zip (TeleAntiFraud), names from a list
  --dir  folder                       every .wav/.mp3 in a folder (robocall dataset, TTS calls)

Output: one JSON line per file {"audio", "language", "duration", "sentences": [...]}.
Resumable: files already in the output are skipped.

    python transcribe_calls.py --zip ../external_datasets/teleantifraud/audio_zip/audio.zip \
        --list data/ext/tele_audio_list.txt --language zh --out data/ext/tele_transcripts.jsonl
    python transcribe_calls.py --dir ../external_datasets/robocall/robocall-audio-dataset/audio-wav-16khz \
        --language en --out data/ext/robocall_transcripts.jsonl
"""
import argparse
import json
import subprocess
import zipfile
from pathlib import Path

import torch  # noqa: F401  (loads the cuDNN that ctranslate2 needs)
import numpy as np


def decode(data: bytes) -> np.ndarray:
    """Any audio bytes -> 16 kHz mono float32 (via ffmpeg)."""
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=data, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip")
    ap.add_argument("--list", help="text file with one path (inside the zip) per line")
    ap.add_argument("--dir")
    ap.add_argument("--language", default=None, help="zh / en / None = auto")
    ap.add_argument("--out", required=True)
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    from faster_whisper import BatchedInferencePipeline, WhisperModel

    zf = zipfile.ZipFile(args.zip) if args.zip else None
    if zf:
        names = [l.strip() for l in open(args.list, encoding="utf-8") if l.strip()]
        index = {n.split("audio/", 1)[-1]: n for n in zf.namelist()}
        items = [(n, index.get(n.split("audio/", 1)[-1])) for n in names]
        missing = [n for n, z in items if z is None]
        if missing:
            print(f"{len(missing)} listed files are not in the zip, e.g. {missing[:2]}")
        items = [(n, z) for n, z in items if z]
    else:
        items = [(str(p.relative_to(args.dir)), p) for p in sorted(Path(args.dir).rglob("*"))
                 if p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["audio"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    todo = [it for it in items if it[0] not in done][: args.limit]
    print(f"{len(items)} files, {len(done)} done, {len(todo)} to transcribe", flush=True)

    model = WhisperModel(args.whisper, device="cuda", compute_type="int8_float16")
    pipe = BatchedInferencePipeline(model)
    with out.open("a", encoding="utf-8") as f:
        for i, (name, src) in enumerate(todo, 1):
            try:
                data = zf.read(src) if zf else Path(src).read_bytes()
                audio = decode(data)
                segs, info = pipe.transcribe(audio, language=args.language, batch_size=args.batch_size,
                                             beam_size=1, vad_filter=True, condition_on_previous_text=False)
                sents = [s.text.strip() for s in segs if s.text.strip()]
                rec = {"audio": name, "language": info.language, "duration": round(len(audio) / 16000, 1),
                       "sentences": sents}
            except Exception as e:  # keep going; a bad file must not stop a 10-hour run
                rec = {"audio": name, "error": str(e)[:200], "sentences": []}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(todo):
                f.flush()
                print(f"  {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
