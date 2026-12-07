"""Generate copilot training data from seed messages (step 3).

For every seed it asks the LLM for a small set of examples in ONE call:
  - "label":     the seed itself, with all copilot fields filled in
  - "english":   the same scenario as an English message to an international student
  - "multiturn": the same scenario as a 2-4 message conversation
  - "twin":      (scam seeds only) a LEGITIMATE look-alike from the real organization
Every example is grounded with retrieved 165 / rag_docs passages for `cited_rule`.

Then it filters: schema check, label consistency (the seed decides is_scam), risk-score
sanity, near-duplicate removal, and removal of anything resembling ANY test set.
Output (split by seed, so variants of one seed never cross train/val):
  data/gen/train.jsonl, data/gen/val.jsonl, data/gen/rejected.jsonl

    python generate_data.py --limit 5            # quick look at quality first
    python generate_data.py                      # all seeds (hours on one GPU)
    python generate_data.py --resume             # continue after an interruption

Seeds: data/seeds/scam_detector.jsonl (+ data/train.jsonl conversations as style examples).
"""
import argparse
import json
import random
import re
from pathlib import Path

from common import (
    DATA_DIR, Retriever, hardware_profile, load_quantized_base, load_tokenizer,
    query_text, validate_record,
)
from prepare_scam_detector import jaccard, shingles

GEN_DIR = DATA_DIR / "gen"
RAW_PATH = GEN_DIR / "raw.jsonl"   # one line per seed with the raw model output (for --resume)
ANNOT_PATH = GEN_DIR / "raw_annot.jsonl"  # second pass: annotations for bare messages

GEN_SYSTEM = (
    "You create training data for ScamShield, an anti-fraud copilot that protects international "
    "students in Taiwan. You write realistic messages and expert annotations. Output only JSON."
)


def gen_prompt(seed, context, style_example, categories):
    kind = "SCAM" if seed["is_scam"] else "LEGITIMATE (not a scam)"
    tasks = [
        '"label": the seed message itself, unchanged, as turns: [seed]',
        '"english": the same situation rewritten in natural English, as an international student in Taiwan would receive it (SMS, LINE or a phone call transcript)',
        '"multiturn": the same situation as a conversation of 2-4 messages the user receives, in Traditional Chinese (台灣用語), escalating naturally',
    ]
    if seed["is_scam"]:
        tasks.append('"twin": a LEGITIMATE message from the real organization on a similar topic, which looks similar but is safe (no link to unknown sites, no transfer request, points to official channels). is_scam must be false for this one')
    task_list = "\n".join(f"  {i + 1}. {t}" for i, t in enumerate(tasks))
    return f"""Seed message ({kind}):
<<<
{seed["turns"][0]}
>>>

Official reference material (use it for cited_rule; do not invent rule numbers that are not here):
{context}

Produce a JSON object with these keys: {", ".join(t.split(":")[0] for t in tasks)}.
{task_list}

Each value is an object with exactly these keys:
  "language": "zh-TW" or "en"
  "turns": list of message strings the user received
  "is_scam": true or false
  "risk_score": integer 0-100 (scams 70-99, legitimate 1-20)
  "category": Snake_Case name that describes THIS message (e.g. Account_Phishing, Investment_Scam, Romance_Scam, Fake_Shopee_Customer_Service, Legitimate_Bank_Alert); reuse one of these if it truly fits: {", ".join(categories)}. Legitimate ones start with "Legitimate_"
  "psychological_tactics": list of 2-4 short English tactic names (empty list if legitimate)
  "cited_rule": ONE short sentence in your own words (max ~50 Chinese characters or 25 English words), in the same language as the turns, saying which official guidance applies and what it says, e.g. "165 反詐騙：銀行與政府機關不會要求你到 ATM 操作解除分期。" Use the reference material only if a passage really matches this message; otherwise state the general 165 guidance that applies (never transfer money or buy game cards on request, never click unknown links, call 165 or the official number to verify). Never copy sentences from the reference material and never invent rule or article numbers
  "safe_replies": list of exactly 2 short replies or actions for the user, in the same language as the turns

Use Traditional Chinese as written in Taiwan (繁體中文), never Simplified characters, not even one. Vary names, amounts, apps and wording; do not copy the example below.

Example of one finished value (style only):
{json.dumps(style_example, ensure_ascii=False)}"""


def annot_prompt(turns, is_scam, language, context, style_example):
    kind = "a SCAM" if is_scam else "LEGITIMATE (not a scam)"
    return f"""These messages were received by an international student in Taiwan. They are {kind}.
<<<
{chr(10).join(turns)}
>>>

Official reference material (use only if a passage really matches):
{context}

Return ONE JSON object with exactly these keys:
  "is_scam": {str(is_scam).lower()}
  "risk_score": integer ({"70-99" if is_scam else "1-20"})
  "category": Snake_Case name that describes THIS message{"" if is_scam else ', starting with "Legitimate_"'}
  "psychological_tactics": list of 2-4 short English tactic names{"" if is_scam else " (empty list)"}
  "cited_rule": ONE short sentence in your own words ({"English" if language == "en" else "Traditional Chinese as used in Taiwan"}), saying which official guidance applies; never copy the reference text, never invent rule numbers
  "safe_replies": list of exactly 2 short replies or actions for the user ({"English" if language == "en" else "Traditional Chinese"})

Example of the style (different message):
{json.dumps(style_example, ensure_ascii=False)}"""


def bare_turns(ex):
    """The model sometimes returns only the message text for a task; return it as turns, else None."""
    if isinstance(ex, str) and ex.strip():
        return [ex.strip()]
    if isinstance(ex, list) and ex and all(isinstance(t, str) and t.strip() for t in ex):
        return [t.strip() for t in ex]
    if isinstance(ex, dict) and set(ex) <= {"language", "turns"} and isinstance(ex.get("turns"), list):
        return bare_turns(ex["turns"])
    if isinstance(ex, list) and len(ex) >= 2 and all(isinstance(t, dict) and isinstance(t.get("turns"), list) for t in ex):
        # a conversation written as one object per message: merge the messages
        return bare_turns([m for t in ex for m in t["turns"] if isinstance(m, str)])
    return None


def parse_obj(raw):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        obj = json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


# A character counts as Simplified if OpenCC's Simplified->Traditional conversion changes it.
# Whitelist: characters that conversion changes although they are normal in Taiwan text
# (checked against train.jsonl, test_tw.jsonl and the seeds: no other false positives).
_TW_OK = set("台着里干后面发于志制系历丑云划范冲尽并据群吃准栗佣秘")
_S2T = None


def simplified_chars(text):
    global _S2T
    if _S2T is None:
        from opencc import OpenCC  # pip install opencc-python-reimplemented
        _S2T = OpenCC("s2t")
    return [c for c in text if "\u4e00" <= c <= "\u9fff" and c not in _TW_OK and _S2T.convert(c) != c]


RULE_NUMBER = re.compile(r"第\s*\d+\s*條|第[一二三四五六七八九十]+條|Rule\s*\d|§")


def check(ex, task, seed):
    """Return a rejection reason or None."""
    if not isinstance(ex, dict):
        return "not an object"
    ex.setdefault("language", "en" if task == "english" else "zh-TW")
    if isinstance(ex.get("is_scam"), str) and ex["is_scam"].strip().lower() in ("true", "false"):
        ex["is_scam"] = ex["is_scam"].strip().lower() == "true"
    if isinstance(ex.get("risk_score"), str) and ex["risk_score"].strip().isdigit():
        ex["risk_score"] = int(ex["risk_score"].strip())
    errs = validate_record(ex)
    if errs:
        return errs[0]
    want_scam = False if task == "twin" else seed["is_scam"]
    if ex["is_scam"] != want_scam:
        return f"is_scam {ex['is_scam']} but seed/task says {want_scam}"
    if ex["is_scam"] and ex["risk_score"] < 50 or (not ex["is_scam"] and ex["risk_score"] > 40):
        return f"risk_score {ex['risk_score']} inconsistent with is_scam"
    ex["category"] = "_".join(w[:1].upper() + w[1:] for w in re.split(r"[_\s]+", ex["category"].strip()) if w)
    if not ex["is_scam"] and not ex["category"].startswith("Legitimate"):
        return "legitimate example without Legitimate_ category"
    if task == "multiturn" and len(ex["turns"]) < 2:
        return "multiturn with <2 turns"
    if task == "label":
        ex["turns"] = list(seed["turns"])  # keep the real seed text exactly
    text = " ".join(ex["turns"]) + ex["cited_rule"] + " ".join(map(str, ex["safe_replies"]))
    bad = simplified_chars(text)
    if bad:
        return f"Simplified Chinese ({''.join(bad[:5])})"
    if task == "english" and re.search(r"[\u4e00-\u9fff]", ex["cited_rule"] + " ".join(map(str, ex["safe_replies"]))):
        return "English example with Chinese rule/replies"
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese kana"
    if "[.]" in " ".join(ex["turns"]):
        return "defanged scam URL copied from the 165 material"
    if RULE_NUMBER.search(ex["cited_rule"]):
        return "invented rule number in cited_rule"
    if len(ex["cited_rule"]) > 120:
        return "cited_rule too long (copied passage?)"
    return None


class LocalQwen:
    def __init__(self, batch_size):
        import torch
        cfg = hardware_profile()
        self.tok = load_tokenizer()
        self.tok.padding_side = "left"
        self.model = load_quantized_base(cfg["dtype"])
        self.model.eval()
        self.torch = torch
        self.batch_size = batch_size

    def generate(self, prompts, max_new_tokens=1600):
        texts = [self.tok.apply_chat_template(
            [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                      temperature=0.8, top_p=0.95, pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True) for o in out]


def load_lines(path):
    p = Path(path)
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=str(DATA_DIR / "seeds" / "scam_detector.jsonl"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--filter-only", action="store_true", help="skip generation, re-run filtering on raw.jsonl")
    ap.add_argument("--annotate", action="store_true", help="second pass: annotate bare messages found in raw.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    GEN_DIR.mkdir(parents=True, exist_ok=True)

    seeds = load_lines(args.seeds)
    seeds = seeds[: args.limit] if args.limit else seeds
    team = load_lines(DATA_DIR / "train.jsonl")
    categories = sorted({r["category"] for r in team}) or ["Bank_OTP_Isolation", "Legitimate_Bank_Alert"]

    if not args.filter_only:
        done = {r["seed_id"] for r in load_lines(RAW_PATH)} if args.resume else set()
        if not args.resume and RAW_PATH.exists():
            RAW_PATH.unlink()
        todo = [s for s in seeds if s["id"] not in done]
        print(f"{len(seeds)} seeds, {len(todo)} to generate")
        retriever = Retriever()
        llm = LocalQwen(args.batch_size)
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            prompts = []
            for s in batch:
                ctx = "\n---\n".join(retriever.search(query_text(s), 3))[:1500]
                style = {k: v for k, v in rng.choice(team).items()
                         if k in ("language", "turns", "is_scam", "risk_score", "category",
                                  "psychological_tactics", "cited_rule", "safe_replies")}
                prompts.append(gen_prompt(s, ctx, style, categories))
            outs = llm.generate(prompts)
            with RAW_PATH.open("a", encoding="utf-8") as f:
                for s, o in zip(batch, outs):
                    f.write(json.dumps({"seed_id": s["id"], "raw": o}, ensure_ascii=False) + "\n")
            print(f"  generated {min(b + args.batch_size, len(todo))}/{len(todo)}", flush=True)

    def style_row():
        return {k: v for k, v in rng.choice(team).items()
                if k in ("is_scam", "risk_score", "category", "psychological_tactics", "cited_rule", "safe_replies")}

    if args.annotate:
        seed_by_id0 = {s["id"]: s for s in load_lines(args.seeds)}
        todo = []
        for row in load_lines(RAW_PATH):
            seed = seed_by_id0.get(row["seed_id"])
            obj = parse_obj(row["raw"]) if seed else None
            for task in ("label", "english", "multiturn", "twin"):
                turns = bare_turns(obj.get(task)) if obj else None
                if turns:
                    if task == "label":
                        turns = list(seed["turns"])
                    todo.append({"seed_id": row["seed_id"], "task": task, "turns": turns,
                                 "is_scam": False if task == "twin" else seed["is_scam"],
                                 "language": "en" if task == "english" else "zh-TW"})
        print(f"{len(todo)} bare messages to annotate")
        retriever = Retriever()
        llm = LocalQwen(args.batch_size)
        with ANNOT_PATH.open("w", encoding="utf-8") as f:
            for b in range(0, len(todo), args.batch_size):
                batch = todo[b:b + args.batch_size]
                prompts = [annot_prompt(t["turns"], t["is_scam"], t["language"],
                                        "\n---\n".join(retriever.search(" ".join(t["turns"]), 2))[:1000], style_row())
                           for t in batch]
                for t, o in zip(batch, llm.generate(prompts, max_new_tokens=500)):
                    f.write(json.dumps({**t, "raw": o}, ensure_ascii=False) + "\n")
                print(f"  annotated {min(b + args.batch_size, len(todo))}/{len(todo)}", flush=True)

    # ---------------- filtering ----------------
    seed_by_id = {s["id"]: s for s in load_lines(args.seeds)}
    test_sh = [shingles(query_text(r)) for p in ("test.jsonl", "test_tw.jsonl") for r in load_lines(DATA_DIR / p)]
    kept, rejected, kept_sh = [], [], []
    candidates = []  # (seed_id, task, example)
    for row in load_lines(RAW_PATH):
        seed = seed_by_id.get(row["seed_id"])
        obj = parse_obj(row["raw"]) if seed else None
        if obj is None:
            rejected.append({"seed_id": row["seed_id"], "reason": "unparseable output", "raw": row["raw"][:500]})
            continue
        for task in ("label", "english", "multiturn", "twin"):
            if task in obj and not bare_turns(obj[task]):
                candidates.append((row["seed_id"], task, obj[task]))
            elif task in obj and not ANNOT_PATH.exists():
                rejected.append({"seed_id": row["seed_id"], "task": task, "reason": "bare text (run --annotate)", "example": obj[task]})
    for row in load_lines(ANNOT_PATH):
        ex = parse_obj(row["raw"])
        if ex is None:
            rejected.append({"seed_id": row["seed_id"], "task": row["task"], "reason": "unparseable annotation", "raw": row["raw"][:500]})
            continue
        ex["turns"], ex["language"] = row["turns"], row["language"]
        candidates.append((row["seed_id"], row["task"], ex))
    for seed_id, task, ex in candidates:
        row = {"seed_id": seed_id}
        seed = seed_by_id[seed_id]
        if True:
            reason = check(ex, task, seed)
            if reason is None:
                sh = shingles(query_text(ex))
                if any(jaccard(sh, t) >= 0.5 for t in test_sh):
                    reason = "too similar to a test example"
                elif any(jaccard(sh, k) >= 0.7 for k in kept_sh):
                    reason = "near-duplicate of another generated example"
                else:
                    kept_sh.append(sh)
            if reason:
                rejected.append({"seed_id": row["seed_id"], "task": task, "reason": reason, "example": ex})
            else:
                ex.update({"source": f"gen:{task}", "seed_id": row["seed_id"], "hard_negative": not ex["is_scam"]})
                kept.append(ex)

    seed_ids = sorted({e["seed_id"] for e in kept})
    rng.shuffle(seed_ids)
    val_ids = set(seed_ids[: max(1, int(len(seed_ids) * args.val_frac))]) if seed_ids else set()
    splits = {"train": [], "val": []}
    for e in kept:
        splits["val" if e["seed_id"] in val_ids else "train"].append(e)
    for name, rows in splits.items():
        for i, e in enumerate(rows):
            e["id"] = f"gen-{name}-{i:05d}"
        with (GEN_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with (GEN_DIR / "rejected.jsonl").open("w", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"\nkept {len(kept)} | rejected {len(rejected)} -> data/gen/train.jsonl ({len(splits['train'])}), "
          f"val.jsonl ({len(splits['val'])}), rejected.jsonl")
    print("kept by task:", dict(Counter(e["source"] for e in kept)))
    print("scam/legit:", dict(Counter(e["is_scam"] for e in kept)), "| languages:", dict(Counter(e["language"] for e in kept)))
    print("top rejection reasons:", Counter(r["reason"].split(" but")[0][:50] for r in rejected).most_common(6))


if __name__ == "__main__":
    main()
