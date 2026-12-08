"""Live progress screen for the v3 pipeline.

    python3 progress_v3.py          # refreshes every 15 s, Ctrl+C to quit (the jobs keep running)
"""
import glob
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
LOG = "log_v3.txt"
TESTS = ["test_tw", "team", "calls_zh", "calls_en", "sms_en", "robocall", "accent"]
W = 32
rates = {}  # name -> (time, value, rate)


def lines(pattern):
    n = 0
    for p in glob.glob(pattern):
        with open(p, "rb") as f:
            n += sum(1 for _ in f)
    return n


def running(pat):
    return subprocess.run(["pgrep", "-f", "venv/bin/python.* " + pat], capture_output=True).returncode == 0


def log_text():
    try:
        with open(LOG, encoding="utf-8", errors="replace") as f:
            return f.read().replace("\r", "\n")
    except FileNotFoundError:
        return ""


def eta(name, done, total):
    now = time.time()
    t0, v0, r = rates.get(name, (now, done, None))
    if now - t0 >= 30 and done > v0:
        r = (done - v0) / (now - t0) if r is None else 0.7 * r + 0.3 * (done - v0) / (now - t0)
        rates[name] = (now, done, r)
    elif name not in rates or done < v0:
        rates[name] = (now, done, r)
    if not r or done >= total:
        return ""
    s = (total - done) / r
    return f"~{int(s // 3600)}h{int(s % 3600 // 60):02d}m left"


def bar(label, done, total, state, extra=""):
    total = max(total, 1)
    frac = min(done / total, 1.0)
    fill = int(frac * W)
    icon = {"done": "✅", "run": "⏳", "wait": "⏸ ", "skip": "– "}[state]
    b = "█" * fill + "░" * (W - fill)
    print(f" {icon} {label:<30} [{b}] {frac * 100:5.1f}%  {done}/{total}  {extra}")


def main():
    while True:
        log = log_text()
        os.system("clear")
        print(f" ScamShield v3 pipeline            {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

        # 1 transcription
        n = lines("data/ext/tele_transcripts*.jsonl")
        st = "run" if running("transcribe_calls.py --zip") else ("done" if n >= 13388 else "wait")
        bar("1. Transcribe Chinese calls", n, 13388, st, eta("tr", n, 13388) if st == "run" else "")

        # 2 accent calls (test only, optional)
        n = lines("../external_datasets/accent_calls/manifest.jsonl")
        st = "run" if running("make_accent_calls.py") else ("done" if n else "wait")
        bar("2. Accented English test calls", n, 200, st, eta("acc", n, 200) if st == "run" else "(optional)")

        # 3 labelling
        m = re.findall(r"annotated (\d+)/(\d+)", log)
        if m:
            d, t = map(int, m[-1])
            st = "done" if d >= t else ("run" if running("build_external.py annotate") else "wait")
            bar("3. Qwen labels examples", d, t, st, eta("ann", d, t) if st == "run" else "")
        else:
            bar("3. Qwen labels examples", 0, 1, "wait", "starts after step 1")

        # 4 training
        tr_log = log.split("\ntrain: ", 1)[1] if "\ntrain: " in log else ""
        m = re.findall(r"\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+)", tr_log)
        top = max((int(x[1]) for x in m), default=0)
        m = [x for x in m if int(x[1]) == top and top > 400]  # the training bar: the one with the most steps
        if m:
            d, t, el, left = m[-1]
            d, t = int(d), int(t)
            st = "done" if d >= t else ("run" if running("train_qlora.py") else "wait")
            bar("4. Train v3", d, t, st, f"~{left} left" if st == "run" else "")
            loss = re.findall(r"'loss': '?([\d.]+)", tr_log)
            if loss:
                print(f"{'':37}latest training loss: {float(loss[-1]):.3f}")
        else:
            st = "run" if running("train_qlora.py") else "wait"
            bar("4. Train v3", 0, 1, st, "loading..." if st == "run" else "starts after step 3")

        # 5 evaluation
        done = sum(os.path.exists(f"artifacts/eval_results_{t}_v3.json") for t in TESTS)
        st = "done" if "v3 done" in log else ("run" if running("eval_ablation.py") else "wait")
        bar("5. Test v3 (7 test sets)", done, len(TESTS), st)

        # results so far
        res = []
        for t in TESTS:
            for v in ("v1", "v3"):
                p = f"artifacts/eval_results_{t}_{v}.json"
                if os.path.exists(p):
                    try:
                        r = json.load(open(p))
                        q = r.get("qlora", r)
                        acc = q.get("accuracy")
                        res.append(f"   {t:<10} {v}: accuracy {acc * 100:.1f}%" if acc is not None else f"   {t} {v}: done")
                    except Exception:
                        pass
        if res:
            print("\n Results so far:")
            print("\n".join(res))

        if "Traceback" in log:
            print("\n ⚠️  An error appeared in log_v3.txt. Ask Claude to check it.")
        if "v3 done" in log:
            print("\n 🎉 v3 finished. Ask Claude to compare v1 / v2 / v3.")
            break
        print("\n Refreshes every 15 s. Ctrl+C closes this screen; the jobs keep running.")
        time.sleep(15)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
