"""Split the Hugging Face scam-detector messages (jerrynnms/scam-detector, MIT,
880 Traditional Chinese messages, label 1 = scam) into:

  data/test_tw.jsonl              real-style held-out TEST set (~300)
  data/seeds/scam_detector.jsonl  the rest, used later as seeds for generating training data

Near-duplicate messages (same template with different numbers/URLs/wording tweaks)
are clustered first, and a whole cluster goes to one side only, so the test set
can't be memorized from the seeds. Anything that resembles the current training
data (data/train.jsonl, data/val.jsonl) is forced to the seed side.

    python prepare_scam_detector.py --csv ../external_datasets/hf_scam_detector/NorANDScamInfo_data1.csv
"""
import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from common import DATA_DIR


def norm(text):
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"https?://\S+", "U", t)
    t = re.sub(r"\d[\d,.]*", "0", t)
    return re.sub(r"[\s\W_]+", "", t)


def shingles(text, n=3):
    t = norm(text)
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--test-size", type=int, default=300)
    ap.add_argument("--sim", type=float, default=0.5, help="3-gram Jaccard above which two messages are the same template")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(args.csv, encoding="utf-8-sig") as f:
        raw = [(r["message"].strip(), r["label"].strip()) for r in csv.DictReader(f)]
    raw = [(m, l) for m, l in raw if m and l in ("0", "1")]

    # exact duplicates (after normalization) -> keep first
    seen, msgs = set(), []
    for m, l in raw:
        k = norm(m)
        if k not in seen:
            seen.add(k)
            msgs.append((m, l == "1"))

    # cluster near-duplicates
    sh = [shingles(m) for m, _ in msgs]
    dsu = DSU(len(msgs))
    for i in range(len(msgs)):
        for j in range(i + 1, len(msgs)):
            if jaccard(sh[i], sh[j]) >= args.sim:
                dsu.union(i, j)
    clusters = {}
    for i in range(len(msgs)):
        clusters.setdefault(dsu.find(i), []).append(i)

    # anything resembling current training data must not be in the test set
    train_sh = []
    for split in ("train", "val"):
        p = DATA_DIR / f"{split}.jsonl"
        if p.exists():
            for line in p.open(encoding="utf-8"):
                train_sh.append(shingles(" ".join(json.loads(line)["turns"])))
    def near_train(i):
        return any(jaccard(sh[i], t) >= args.sim for t in train_sh)

    # mixed-label clusters are possible (scam vs. its legit twin); keep them together
    forced_seed = [c for c in clusters.values() if any(near_train(i) for i in c)]
    free = [c for c in clusters.values() if not any(near_train(i) for i in c)]
    rng.shuffle(free)

    # fill the test set aiming at the overall scam ratio
    total_scam = sum(s for _, s in msgs) / len(msgs)
    test, seeds = [], []
    n_scam = 0
    for c in sorted(free, key=len):  # small clusters first = more variety in test
        size = len(c)
        c_scam = sum(msgs[i][1] for i in c)
        if len(test) + size <= args.test_size:
            # keep the ratio close: skip a cluster that would push it far off
            ratio_after = (n_scam + c_scam) / (len(test) + size)
            if len(test) < 30 or abs(ratio_after - total_scam) < 0.08:
                test.extend(c)
                n_scam += c_scam
                continue
        seeds.extend(c)
    for c in forced_seed:
        seeds.extend(c)

    def rec(i, split, k):
        m, s = msgs[i]
        return {"id": f"{split}-{k:04d}", "turns": [m], "is_scam": s, "language": "zh-TW",
                "hard_negative": not s, "source": "hf_scam_detector", "cluster": dsu.find(i)}

    test_rows = [rec(i, "tw", k) for k, i in enumerate(sorted(test))]
    seed_rows = [rec(i, "seed", k) for k, i in enumerate(sorted(seeds))]
    (DATA_DIR / "seeds").mkdir(parents=True, exist_ok=True)
    for path, rows in ((DATA_DIR / "test_tw.jsonl", test_rows), (DATA_DIR / "seeds" / "scam_detector.jsonl", seed_rows)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sizes = Counter(len(c) for c in clusters.values())
    print(f"{len(raw)} rows -> {len(msgs)} after exact-duplicate removal -> {len(clusters)} template clusters "
          f"(largest {max(sizes)}, singletons {sizes[1]})")
    print(f"{sum(len(c) for c in forced_seed)} messages resemble current training data -> seeds only")
    for name, rows in (("test_tw", test_rows), ("seeds", seed_rows)):
        c = Counter(r["is_scam"] for r in rows)
        print(f"  {name:8s} {len(rows):4d} rows | {len({r['cluster'] for r in rows}):3d} clusters | scam {c[True]} / legit {c[False]}")
    leak = {r["cluster"] for r in test_rows} & {r["cluster"] for r in seed_rows}
    print("clusters on both sides:", len(leak))


if __name__ == "__main__":
    main()
