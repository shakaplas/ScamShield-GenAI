"""Live call scam detection.

While you talk to a caller, this listens to the call, transcribes it with Whisper,
and every time the caller finishes a sentence it asks the fine-tuned ScamShield model
whether the conversation so far is a scam. When it is, the page turns red, a desktop
notification pops up with a sound, and it shows what you can safely say.

Audio sources (all via PipeWire/PulseAudio, so each one is a separate recording):
  * Speakerphone: put the phone on speaker next to the PC microphone. Both voices go
    into one stream, so the model hears you and the caller together.
  * Call on this PC (LINE / WhatsApp desktop, Skype...): the caller = the "Monitor of"
    your speakers/headset, you = your microphone. Only the caller's words are judged.
  * Test with a recording: plays an audio file in real time as if it were a call.

    python live_call.py                                    # web page on http://127.0.0.1:7862
    python live_call.py --phone                            # open it on your phone: https://<PC-IP>:7862
    python live_call.py --share                            # public https link (any network, e.g. campus Wi-Fi)
    python live_call.py --cli --file call.mp3 --speed 4    # terminal test with a recording

Pipeline: parec/ffmpeg (16 kHz mono) -> energy VAD cuts sentences -> faster-whisper
(large-v3-turbo, GPU) -> OpenCC to Taiwan Traditional -> Qwen2.5-7B + ScamShield adapter
(no RAG: retrieval lowered scam/legit accuracy in our tests) -> alert.
The model was trained on text messages, not call transcripts: treat this as an early
prototype and check its verdicts.
"""
import argparse
import html
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from common import DEMO_ADAPTER, build_messages, generate, hardware_profile, load_quantized_base, load_tokenizer, parse_output

SR = 16000
FRAME = 480                    # 30 ms
MAX_MODEL_CHARS = 1400         # the caller's latest words that the model sees
ALERT_RISK = 70
PREVIEW_DIR = Path("../external_datasets/teleantifraud/preview")
ALARM_SOUND = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"
# Whisper invents these on silence / noise
HALLUCINATION = re.compile(r"字幕|訂閱|點贊|按讚|打賞|謝謝觀看|感謝觀看|thank you for watching|請不吝|明鏡|優優獨播", re.I)


# --------------------------------------------------------------------------
# Audio sources
# --------------------------------------------------------------------------
def list_sources():
    """[(description, pulse_name, is_monitor)] of every PipeWire/PulseAudio input."""
    try:
        out = subprocess.run(["pactl", "list", "sources"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    res, name = [], None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("Name:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("Description:") and name:
            res.append((line.split(":", 1)[1].strip(), name, name.endswith(".monitor")))
            name = None
    return res


def default_device(kind):
    cmd = "get-default-sink" if kind == "sink" else "get-default-source"
    try:
        return subprocess.run(["pactl", cmd], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def source_cmd(kind, target, speed=1.0):
    if kind == "file":
        return ["ffmpeg", "-nostdin", "-loglevel", "error", "-readrate", str(speed), "-i", str(target),
                "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    return ["parec", "-d", target, "--format=float32le", f"--rate={SR}", "--channels=1", "--raw", "--latency-msec=60"]


class Segmenter:
    """Cuts a stream into sentences: speech starts above an adaptive energy threshold,
    ends after `silence_s` of quiet or at `max_s`."""

    def __init__(self, silence_s=0.8, max_s=12.0, min_s=0.5, preroll_s=0.3):
        self.silence_frames = int(silence_s * SR / FRAME)
        self.max_frames = int(max_s * SR / FRAME)
        self.min_frames = int(min_s * SR / FRAME)
        self.preroll = int(preroll_s * SR / FRAME)
        self.noise = 0.003
        self.buf, self.recent, self.quiet, self.voiced = [], [], 0, 0

    def feed(self, frame):
        rms = float(np.sqrt(np.mean(frame ** 2)))
        speech = rms > max(0.008, 3 * self.noise)
        if not self.buf:
            if speech:
                self.buf = self.recent + [frame]
                self.quiet, self.voiced = 0, 1
            else:
                self.noise = 0.95 * self.noise + 0.05 * rms
                self.recent = (self.recent + [frame])[-self.preroll:]
            return None
        self.buf.append(frame)
        self.voiced += speech
        self.quiet = 0 if speech else self.quiet + 1
        if self.quiet >= self.silence_frames or len(self.buf) >= self.max_frames:
            return self.flush()
        return None

    def flush(self):
        buf, voiced = self.buf, self.voiced
        self.buf, self.recent, self.quiet, self.voiced = [], [], 0, 0
        return np.concatenate(buf) if buf and voiced >= self.min_frames else None


# --------------------------------------------------------------------------
# Monitor: audio -> transcript -> verdicts
# --------------------------------------------------------------------------
class CallMonitor:
    def __init__(self, adapter, whisper_size="large-v3-turbo", language=None, notify=True):
        import torch  # load torch first: it brings the cuDNN/cuBLAS libraries ctranslate2 needs
        from faster_whisper import WhisperModel
        from opencc import OpenCC
        from peft import PeftModel

        print("Loading Whisper ...", flush=True)
        self.whisper = WhisperModel(whisper_size, device="cuda", compute_type="int8_float16")
        print("Loading ScamShield model ...", flush=True)
        cfg = hardware_profile()
        self.tok = load_tokenizer()
        self.model = PeftModel.from_pretrained(load_quantized_base(cfg["dtype"]), adapter)
        self.model.eval()
        self.s2t = OpenCC("s2twp")
        self.language = language
        self.notify = notify
        self.torch = torch
        self.lock = threading.Lock()
        self.running = False
        self.procs, self.threads = [], []
        self.reset()

    # ---- state ----
    def reset(self):
        with getattr(self, "lock", threading.Lock()):
            self.turns = []            # {"speaker", "text", "t", "lang"}
            self.assessments = []      # model verdicts, newest last
            self.level = "listening"   # listening | safe | suspicious | scam (sticky: never goes down)
            self.max_risk = 0
            self.analyzed_upto = 0
            self.t0 = time.time()
            self.sources_done = 0
            self.n_sources = 0
            self.status = ""

    def snapshot(self):
        with self.lock:
            return dict(turns=list(self.turns), assessments=list(self.assessments), level=self.level,
                        max_risk=self.max_risk, running=self.running, status=self.status,
                        finished=self.n_sources > 0 and self.sources_done >= self.n_sources)

    # ---- control ----
    def start(self, sources, speed=1.0):
        """sources: list of (speaker, kind, target); speaker in {call, caller, me}; kind in {pulse, file}."""
        self.stop()
        self.reset()
        self.judged = {"caller", "call"}
        self.asr_q = queue.Queue()
        self.new_text = threading.Event()
        self.running = True
        self.n_sources = len(sources)
        for speaker, kind, target in sources:
            if kind == "push":  # audio pushed from a browser / phone microphone
                self.push_q = queue.Queue()
                self.threads.append(threading.Thread(target=self._read_push, args=(speaker,), daemon=True))
                continue
            proc = subprocess.Popen(source_cmd(kind, target, speed), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.procs.append(proc)
            self.threads.append(threading.Thread(target=self._read, args=(proc, speaker), daemon=True))
        self.threads += [threading.Thread(target=self._asr, daemon=True), threading.Thread(target=self._analyze, daemon=True)]
        for t in self.threads:
            t.start()
        self.status = "listening to " + ", ".join(f"{s} ({k})" for s, k, _ in sources)

    def stop(self):
        self.end_push()
        self.running = False
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for t in self.threads:
            t.join(timeout=15)
        self.procs, self.threads = [], []

    def push(self, sr, data):
        """Feed a chunk from the browser microphone: (sample_rate, int16/float array, mono or stereo)."""
        q = getattr(self, "push_q", None)
        if not self.running or q is None or data is None or len(data) == 0:
            return
        a = np.asarray(data)
        a = a.astype(np.float32) / 32768.0 if a.dtype == np.int16 else a.astype(np.float32)
        if a.ndim == 2:
            a = a.mean(axis=1)
        if sr != SR:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(int(sr), SR)
            a = resample_poly(a, SR // g, int(sr) // g).astype(np.float32)
        q.put(a)

    def end_push(self):
        q = getattr(self, "push_q", None)
        if q is not None:
            q.put(None)

    # ---- workers ----
    def _read_push(self, speaker):
        seg, pending = Segmenter(), np.zeros(0, np.float32)
        while self.running:
            try:
                chunk = self.push_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if chunk is None:
                break
            pending = np.concatenate([pending, chunk])
            n = len(pending) // FRAME
            for i in range(n):
                utt = seg.feed(pending[i * FRAME:(i + 1) * FRAME])
                if utt is not None:
                    self.asr_q.put((speaker, utt))
            pending = pending[n * FRAME:]
        utt = seg.flush()
        if utt is not None:
            self.asr_q.put((speaker, utt))
        self.asr_q.put((speaker, None))

    def _read(self, proc, speaker):
        seg = Segmenter()
        nbytes = FRAME * 4
        while self.running:
            data = proc.stdout.read(nbytes)
            if len(data) < nbytes:
                break
            utt = seg.feed(np.frombuffer(data, np.float32))
            if utt is not None:
                self.asr_q.put((speaker, utt))
        utt = seg.flush()
        if utt is not None:
            self.asr_q.put((speaker, utt))
        self.asr_q.put((speaker, None))  # end of this source

    def _asr(self):
        ended = 0
        while self.running or not self.asr_q.empty():
            try:
                speaker, audio = self.asr_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if audio is None:
                ended += 1
                if ended >= self.n_sources:
                    with self.lock:
                        self.sources_done = ended
                    self.new_text.set()
                    return
                continue
            segs, info = self.whisper.transcribe(audio, language=self.language, beam_size=1, vad_filter=False,
                                                 condition_on_previous_text=False, without_timestamps=True)
            parts = [s.text.strip() for s in segs
                     if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0) and not HALLUCINATION.search(s.text)]
            text = " ".join(p for p in parts if p)
            if len(text.replace(" ", "")) < 2:
                continue
            if (info.language or "").startswith("zh"):
                text = self.s2t.convert(text)
            with self.lock:
                self.turns.append({"speaker": speaker, "text": text, "t": time.time() - self.t0, "lang": info.language})
            self.new_text.set()

    def _judged_turns(self):
        return [t for t in self.turns if t["speaker"] in self.judged]

    def _analyze(self):
        while True:
            self.new_text.wait(timeout=0.5)
            self.new_text.clear()
            with self.lock:
                judged = self._judged_turns()
                finished = self.n_sources > 0 and self.sources_done >= self.n_sources
                pending = len(judged) > self.analyzed_upto
                enough = sum(len(t["text"]) for t in judged) >= 15
            if pending and enough:
                self._run_model(judged)
            elif finished or not self.running:
                return

    def _run_model(self, judged):
        # the most recent turns that fit; the model sees them as [1] [2] ... like chat messages
        tail, total = [], 0
        for t in reversed(judged):
            if total + len(t["text"]) > MAX_MODEL_CHARS and tail:
                break
            tail.insert(0, t["text"])
            total += len(t["text"])
        raw, latency = generate(self.model, self.tok, build_messages(tail, None))
        parsed = parse_output(raw)
        with self.lock:
            self.analyzed_upto = len(judged)
            if parsed is None:
                self.status = "model answer was not valid JSON; waiting for more speech"
                return
            risk = parsed.get("risk_score")
            risk = int(risk) if isinstance(risk, (int, float)) and not isinstance(risk, bool) else (90 if parsed["is_scam"] else 10)
            level = "scam" if parsed["is_scam"] and risk >= ALERT_RISK else "suspicious" if parsed["is_scam"] else "safe"
            a = dict(parsed, risk_score=risk, level=level, turns_seen=len(judged), latency=latency,
                     t=time.time() - self.t0)
            self.assessments.append(a)
            self.max_risk = max(self.max_risk, risk)
            order = ["listening", "safe", "suspicious", "scam"]
            raised_to_scam = level == "scam" and self.level != "scam"
            if order.index(level) > order.index(self.level) or self.level == "listening":
                self.level = level
        if raised_to_scam:
            self._alert(a)

    def _alert(self, a):
        if not self.notify:
            return
        tip = (a.get("safe_replies") or [""])[0]
        try:
            subprocess.Popen(["notify-send", "-u", "critical", "-a", "ScamShield",
                              f"⚠️ Possible scam call (risk {a['risk_score']}/100)",
                              f"{a.get('category', '')}\n{tip}"])
            if Path(ALARM_SOUND).exists():
                subprocess.Popen(["paplay", ALARM_SOUND], stderr=subprocess.DEVNULL)
        except OSError:
            pass


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
LEVEL_STYLE = {
    "listening": ("#6b7280", "🎧 Listening…", "No verdict yet: waiting for the caller to say enough."),
    "safe": ("#15803d", "✅ No scam detected so far", "Keep listening: scam calls often start normally."),
    "suspicious": ("#d97706", "⚠️ Suspicious", "Something in this call looks like a scam. Don't share codes, IDs or money."),
    "scam": ("#b91c1c", "🚨 SCAM ALERT", "This call matches a scam. Don't transfer money, share codes or personal data. Hang up and call 165 or the official number."),
}
SPEAKER = {"call": "📞 Call", "caller": "📞 Caller", "me": "🙂 Me"}


def fmt_t(s):
    return f"{int(s) // 60:02d}:{int(s) % 60:02d}"


def render(snap):
    color, title, sub = LEVEL_STYLE[snap["level"]]
    last = snap["assessments"][-1] if snap["assessments"] else None
    risk_line = f"Highest risk so far: <b>{snap['max_risk']}/100</b>" if last else ""
    state = "🔴 live" if snap["running"] and not snap["finished"] else "⏹ stopped"
    banner = (f'<div id="ss-banner" data-level="{snap["level"]}" style="background:{color};color:#fff;border-radius:12px;padding:18px 22px">'
              f'<div style="font-size:30px;font-weight:700">{title}</div>'
              f'<div style="font-size:16px;margin-top:6px">{html.escape(sub)}</div>'
              f'<div style="font-size:14px;margin-top:8px;opacity:.9">{risk_line} · {state} · '
              f'{html.escape(snap["status"])}</div></div>')
    lines = [f"`{fmt_t(t['t'])}` **{SPEAKER.get(t['speaker'], t['speaker'])}:** {t['text']}" for t in snap["turns"][-40:]]
    transcript = "\n\n".join(lines) or "_Nothing heard yet._"
    if last:
        out = [f"**Latest check** at {fmt_t(last['t'])} ({last['turns_seen']} sentences, {last['latency']:.1f}s): "
               f"{'scam' if last['is_scam'] else 'not a scam'}, risk {last['risk_score']}/100, `{last.get('category')}`"]
        if last.get("psychological_tactics"):
            out.append("**Tactics:** " + ", ".join(map(str, last["psychological_tactics"])))
        if last.get("cited_rule"):
            out.append(f"**Rule:** {last['cited_rule']}")
        if last.get("safe_replies"):
            out.append("**What you can say or do:**\n" + "\n".join(f"- {r}" for r in last["safe_replies"]))
        advice = "\n\n".join(out)
    else:
        advice = ""
    return banner, transcript, advice


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------
def run_cli(mon, args):
    if args.file:
        sources = [("call", "file", args.file)]
    else:
        sources = [("caller" if args.me_source else "call", "pulse", args.caller_source or default_device("source"))]
        if args.me_source:
            sources.append(("me", "pulse", args.me_source))
    mon.start(sources, speed=args.speed)
    shown_t, shown_a = 0, 0
    try:
        while True:
            time.sleep(0.3)
            s = mon.snapshot()
            for t in s["turns"][shown_t:]:
                print(f"  {fmt_t(t['t'])} {t['speaker']:6s} {t['text']}", flush=True)
            for a in s["assessments"][shown_a:]:
                print(f"  >>> [{a['level'].upper()}] scam={a['is_scam']} risk={a['risk_score']} {a.get('category')} "
                      f"({a['turns_seen']} sentences, {a['latency']:.1f}s) | {a.get('cited_rule', '')}", flush=True)
            shown_t, shown_a = len(s["turns"]), len(s["assessments"])
            if s["finished"] and not any(t.is_alive() for t in mon.threads):
                break
    except KeyboardInterrupt:
        pass
    mon.stop()
    s = mon.snapshot()
    print(f"\nFINAL: {s['level'].upper()} | highest risk {s['max_risk']} | {len(s['turns'])} sentences, {len(s['assessments'])} checks")


ALERT_JS = """
() => {
  const b = document.getElementById('ss-banner');
  const level = b ? b.dataset.level : '';
  if (level === 'scam' && !window.__ssAlerted) {
    window.__ssAlerted = true;
    if (navigator.vibrate) navigator.vibrate([500, 200, 500, 200, 500]);
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      [0, 0.35, 0.7].forEach(t => {
        const o = ctx.createOscillator(), g = ctx.createGain();
        o.frequency.value = 880; o.connect(g); g.connect(ctx.destination);
        g.gain.setValueAtTime(0.4, ctx.currentTime + t);
        o.start(ctx.currentTime + t); o.stop(ctx.currentTime + t + 0.25);
      });
    } catch (e) {}
  }
  if (level !== 'scam') window.__ssAlerted = false;
}
"""


def make_cert(ip_list):
    """Self-signed HTTPS certificate: phone browsers only allow the microphone on https pages."""
    d = Path("artifacts/certs")
    key, crt = d / "key.pem", d / "cert.pem"
    if not (key.exists() and crt.exists()):
        d.mkdir(parents=True, exist_ok=True)
        san = ",".join(["DNS:localhost"] + [f"IP:{ip}" for ip in ["127.0.0.1"] + ip_list])
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                        "-keyout", str(key), "-out", str(crt), "-subj", "/CN=ScamShield local",
                        "-addext", f"subjectAltName={san}"], check=True, capture_output=True)
    return str(crt), str(key)


def lan_ips():
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=5).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ip for ip in out if ":" not in ip]


def run_ui(mon, args):
    import gradio as gr

    srcs = list_sources()
    sink_monitor = default_device("sink") + ".monitor"
    mic_default = default_device("source")
    monitors = [(d, n) for d, n, m in srcs if m]
    mics = [(d, n) for d, n, m in srcs if not m]
    mic_value = mic_default if any(n == mic_default for _, n in mics) else (mics[0][1] if mics else None)
    files = sorted(str(p) for p in PREVIEW_DIR.glob("*.mp3")) if PREVIEW_DIR.exists() else []
    modes = ["Speakerphone (one microphone)", "Call on this PC (caller and me separate)", "Test with a recording"]

    # ---- phone / browser microphone ----
    def phone_start():
        mon.start([("call", "push", None)])
        return "Listening through this device's microphone."

    def phone_chunk(chunk):
        if chunk is not None:
            sr, data = chunk
            mon.push(sr, data)

    def phone_stop():
        mon.end_push()
        return "Stopped listening. Final check runs on what was heard."

    # ---- PC audio devices ----
    def start(mode, mic, caller, me, path, speed):
        if mode == modes[0]:
            if not mic:
                return "Choose a microphone."
            sources = [("call", "pulse", mic)]
        elif mode == modes[1]:
            if not caller:
                return "Choose the caller audio (Monitor of your speakers/headset)."
            sources = [("caller", "pulse", caller)] + ([("me", "pulse", me)] if me else [])
        else:
            if not path or not Path(path).exists():
                return f"File not found: {path}"
            sources = [("call", "file", path)]
        mon.start(sources, speed=float(speed) if mode == modes[2] else 1.0)
        return "Started."

    def stop():
        mon.stop()
        return "Stopped."

    def reset():
        mon.stop()
        mon.reset()
        return "Cleared."

    with gr.Blocks(title="ScamShield Live Call") as demo:
        gr.Markdown("# 🛡️ ScamShield: live call check\nPut the call on speaker and start listening. "
                    "Each sentence is transcribed and checked on the ScamShield computer.")
        banner = gr.HTML()
        with gr.Tabs():
            with gr.Tab("📱 This phone's mic"):
                gr.Markdown("Tap the microphone to start, and allow microphone access. Keep the call on "
                            "**speaker** near this phone. Tap stop when the call ends.")
                mic_in = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Listen")
                phone_msg = gr.Markdown()
                mic_in.start_recording(phone_start, None, phone_msg)
                mic_in.stream(phone_chunk, mic_in, None, stream_every=0.5, time_limit=3600, concurrency_limit=1)
                mic_in.stop_recording(phone_stop, None, phone_msg)
            with gr.Tab("💻 PC audio"):
                mode = gr.Radio(modes, value=modes[0], label="How is the call reaching the PC?")
                mic = gr.Dropdown(mics, value=mic_value, label="Microphone (speakerphone mode)")
                caller = gr.Dropdown(monitors, value=sink_monitor if any(n == sink_monitor for _, n in monitors) else None,
                                     label="Caller audio = 'Monitor of' the device you hear the call on (PC call mode)")
                me = gr.Dropdown(mics, value=mic_value, label="My microphone (PC call mode, optional)")
                path = gr.Dropdown(files, value=files[0] if files else None, allow_custom_value=True,
                                   label="Recording (test mode)")
                speed = gr.Slider(1, 4, value=1, step=0.5, label="Playback speed (test mode)")
                with gr.Row():
                    b_start = gr.Button("▶ Start", variant="primary")
                    b_stop = gr.Button("⏹ Stop")
                msg = gr.Markdown()
                b_start.click(start, [mode, mic, caller, me, path, speed], msg)
                b_stop.click(stop, None, msg)
        advice = gr.Markdown()
        transcript = gr.Markdown()
        b_reset = gr.Button("Clear transcript", size="sm")
        b_reset.click(reset, None, phone_msg)
        timer = gr.Timer(1.0)
        timer.tick(lambda: render(mon.snapshot()), None, [banner, transcript, advice]).then(None, None, None, js=ALERT_JS)
        demo.load(lambda: render(mon.snapshot()), None, [banner, transcript, advice])

    ssl = {}
    if args.https:
        crt, key = make_cert(lan_ips())
        ssl = dict(ssl_certfile=crt, ssl_keyfile=key, ssl_verify=False)
    scheme = "https" if args.https else "http"
    if args.host == "0.0.0.0":
        print("\nOpen on your phone (same Wi-Fi):")
        for ip in lan_ips():
            print(f"   {scheme}://{ip}:{args.port}")
        if args.https:
            print("The certificate is self-signed: on the warning page tap 'Advanced' -> 'Proceed'.\n")
    if getattr(args, "share", False):
        print("\nPublic link: open the gradio.live address printed below on your phone. Anyone with that link can "
              "use the page while this runs; audio passes through Gradio's servers. Stop with Ctrl+C.\n")
    demo.queue().launch(server_name=args.host, server_port=args.port, share=getattr(args, "share", False), **ssl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(DEMO_ADAPTER))
    ap.add_argument("--whisper", default="large-v3-turbo", help="faster-whisper model size")
    ap.add_argument("--language", default=None, help="force a language (zh, en); default: detect per sentence")
    ap.add_argument("--cli", action="store_true", help="terminal mode instead of the web page")
    ap.add_argument("--file", help="CLI: play this recording as the call")
    ap.add_argument("--speed", type=float, default=1.0, help="CLI/test: playback speed of --file")
    ap.add_argument("--caller-source", help="CLI: PulseAudio source for the caller (default: default source)")
    ap.add_argument("--me-source", help="CLI: PulseAudio source for your microphone (only the caller is judged)")
    ap.add_argument("--no-notify", action="store_true", help="no desktop notification / sound")
    ap.add_argument("--phone", action="store_true", help="serve on your network over https so a phone can open it")
    ap.add_argument("--share", action="store_true",
                    help="public https link via Gradio's servers (works on any network; audio passes through them)")
    ap.add_argument("--https", action="store_true", help="serve over https with a self-signed certificate")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7862)
    args = ap.parse_args()
    if args.share:
        args.host, args.https, args.phone = "127.0.0.1", False, False
    if args.phone:
        args.host, args.https = "0.0.0.0", True

    mon = CallMonitor(args.adapter, args.whisper, args.language, notify=not args.no_notify)
    (run_cli if args.cli else run_ui)(mon, args)


if __name__ == "__main__":
    main()
