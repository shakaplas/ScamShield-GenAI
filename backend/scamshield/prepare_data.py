"""Turn the team repo's data into data/train.jsonl, data/val.jsonl, data/test.jsonl
and copy the reference documents into data/rag_docs/.

    python prepare_data.py --repo ../repo_ScamShield-GenAI

What it does:
- drops exact duplicate rows;
- keeps at most --max-variants rows per conversation (same turns, different
  risk_score/safe_replies), so a conversation copied 25 times can't dominate;
- splits train/val BY CONVERSATION, so the same conversation never appears in both;
- copies the held-out test set unchanged (and checks it doesn't overlap train);
- never reads data/raw (UK SMS spam: different task, no copilot fields).
"""
import argparse
import json
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from common import DATA_DIR, RAG_DOCS_DIR, validate_record


def conv_key(rec):
    t = unicodedata.normalize("NFKC", " || ".join(rec["turns"])).lower()
    t = re.sub(r"\d[\d,]*", "0", t)
    return re.sub(r"\s+", " ", t).strip()


def read(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                rec = json.loads(line)
                errs = validate_record(rec, i)
                if errs:
                    raise SystemExit(f"{path}:\n  " + "\n  ".join(errs[:10]))
                rows.append(rec)
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to the cloned ScamShield-GenAI repo")
    ap.add_argument("--max-variants", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    repo = Path(args.repo) / "data"
    rng = random.Random(args.seed)
    train_src = read(repo / "synthetic" / "train_dataset.jsonl")
    test_src = read(repo / "test_heldout" / "test_dataset.jsonl")

    # 1) exact duplicates
    seen, uniq = set(), []
    for r in train_src:
        k = json.dumps(r, ensure_ascii=False, sort_keys=True)
        if k not in seen:
            seen.add(k)
            uniq.append(r)

    # 2) group by conversation, cap variants
    groups = defaultdict(list)
    for r in uniq:
        groups[conv_key(r)].append(r)
    for k in groups:
        rng.shuffle(groups[k])
        groups[k] = groups[k][: args.max_variants]

    # 3) conversation-level val split: hold out 1 conversation per
    #    (category, language) when that pair has 3+ distinct conversations
    by_cat = defaultdict(list)
    for k, rows in groups.items():
        by_cat[(rows[0]["category"], rows[0]["language"])].append(k)
    val_keys = set()
    for keys in by_cat.values():
        if len(keys) >= 3:
            val_keys.add(rng.choice(sorted(keys)))

    train, val = [], []
    for k, rows in groups.items():
        (val if k in val_keys else train).extend(rows)
    rng.shuffle(train)

    # 4) test: unchanged, check overlap
    train_keys = {conv_key(r) for r in train + val}
    leaks = [r for r in test_src if conv_key(r) in train_keys]
    if leaks:
        raise SystemExit(f"{len(leaks)} test conversations also appear in training data")

    for split, rows in (("train", train), ("val", val), ("test", test_src)):
        for i, r in enumerate(rows):
            r["id"] = f"{split}-{i:04d}"
            r["hard_negative"] = not r["is_scam"]

    DATA_DIR.mkdir(exist_ok=True)
    write(DATA_DIR / "train.jsonl", train)
    write(DATA_DIR / "val.jsonl", val)
    write(DATA_DIR / "test.jsonl", test_src)

    RAG_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    docs = [p for p in (repo / "rag_docs").glob("*.md")]
    for p in docs:
        shutil.copy2(p, RAG_DOCS_DIR / p.name)

    def summary(name, rows):
        c = Counter(r["is_scam"] for r in rows)
        print(f"  {name:5s} {len(rows):4d} rows | {len({conv_key(r) for r in rows}):3d} conversations "
              f"| scam {c[True]} / legit {c[False]} | categories {len({r['category'] for r in rows})}")

    print(f"source train rows: {len(train_src)} -> {len(uniq)} after removing exact duplicates, "
          f"{len(groups)} distinct conversations")
    summary("train", train)
    summary("val", val)
    summary("test", test_src)
    print(f"copied {len(docs)} reference documents to {RAG_DOCS_DIR}/")


if __name__ == "__main__":
    main()
