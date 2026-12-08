"""Turn external call/chat datasets into ScamShield training and test data (v3).

Stages (run in order; each one reads the previous stage's files in data/ext/):
  labels    TeleAntiFraud SFT files -> data/ext/tele_labels.jsonl + tele_audio_list.txt
            (then run transcribe_calls.py on the audio list)
  collect   BothBosu (English call dialogues) + TeleAntiFraud transcripts + robocall transcripts
            -> data/ext/bare.jsonl  (turns + gold label, no copilot fields yet)
  annotate  Qwen writes risk_score / category / tactics / cited_rule / safe_replies
            for every bare example, GIVEN the gold label -> data/ext/annot.jsonl
  filter    schema + category + language checks, test-set overlap, near-duplicates
            -> data/ext/train.jsonl, val.jsonl, test_calls_zh.jsonl, test_calls_en.jsonl,
               test_robocall_en.jsonl, rejected.jsonl

    python build_external.py labels
    python build_external.py collect
    python build_external.py annotate [--limit N] [--batch-size 12]
    python build_external.py filter

Sources (kept outside git, see ../external_datasets/README.md):
  TeleAntiFraud-28k (Apache-2.0, Simplified Chinese call audio; transcripts from Whisper,
    converted to Traditional with OpenCC s2twp), BothBosu scam-dialogue /
    single-agent / multi-agent (Apache-2.0, English), NCSU robocall audio dataset
    (CC BY-ND 4.0: used ONLY as a test set, never trained on or redistributed).
"""
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

from common import CATEGORIES, DATA_DIR, LEGIT_CATEGORIES, SCAM_CATEGORIES, query_text

EXT = DATA_DIR / "ext"
ROOT = Path("..") / "external_datasets"
TELE = ROOT / "teleantifraud"
TELE_FRAUD_TYPES = {"客服诈骗", "银行诈骗", "钓鱼诈骗", "投资诈骗", "彩票诈骗", "绑架诈骗", "身份盗窃"}
TELE_HINT = {  # TeleAntiFraud fraud type -> suggested category (the model may pick a better one)
    "客服诈骗": "Ecommerce_ATM_Setup", "银行诈骗": "Bank_OTP_Isolation", "钓鱼诈骗": "Account_Phishing",
    "投资诈骗": "Investment_Scam", "彩票诈骗": "Prize_Lottery_Scam", "绑架诈骗": "Kidnapping_Ransom_Scam",
    "身份盗窃": "Account_Phishing",
}
BOTH_HINT = {  # BothBosu call type -> suggested category
    True: {"ssn": "Government_Impersonation", "reward": "Prize_Lottery_Scam", "refund": "Account_Phishing",
           "support": "Tech_Support_Scam", "delivery": "Customs_Parcel_Phishing", "appointment": "Other_Scam",
           "insurance": "Other_Scam", "wrong": "Other_Scam", "telemarketing": "Other_Scam"},
    False: {"delivery": "Legitimate_Order_Shipping", "ssn": "Legitimate_Government_Notice"},
}


def stable_frac(key):
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    p = Path(path)
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


# ---------------------------------------------------------------- labels
def stage_labels(args):
    info = collections.defaultdict(lambda: {"is_scam": None, "fraud_type": None, "scene": None, "split": None})
    for split in ("train", "test"):
        for line in (TELE / "sft" / f"{split}.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            a = r["audios"][0]
            d = info[a]
            d["split"] = d["split"] or split
            ans = r["answers"].strip()
            if ans in ("fraud", "normal"):
                d["is_scam"] = ans == "fraud"
            elif ans in TELE_FRAUD_TYPES:
                d["fraud_type"] = ans
            for m in r["messages"]:
                if m["role"] == "assistant" and '"scene"' in m["content"]:
                    sc = re.search(r'"scene":\s*"([^"]+)"', m["content"])
                    rs = re.search(r'"reason":\s*"([^"]+)"', m["content"])
                    if sc:
                        d["scene"] = sc.group(1)
                    if rs and not d.get("scene_reason"):
                        d["scene_reason"] = rs.group(1)
    for a, d in info.items():  # folder name is the ground truth: NEG-* = fraud, POS-* = normal
        folder = a.split("/")[1]
        d["is_scam"] = folder.startswith("NEG") if d["is_scam"] is None else d["is_scam"]
    rows = [{"audio": a, **d} for a, d in sorted(info.items())]
    write_jsonl(EXT / "tele_labels.jsonl", rows)
    (EXT / "tele_audio_list.txt").write_text("\n".join(r["audio"] for r in rows) + "\n", encoding="utf-8")
    c = collections.Counter((r["split"], r["is_scam"]) for r in rows)
    print(f"{len(rows)} TeleAntiFraud calls -> data/ext/tele_labels.jsonl  {dict(c)}")
    print("fraud types:", collections.Counter(r["fraud_type"] for r in rows if r["is_scam"]).most_common())


# ---------------------------------------------------------------- collect
SPEAKER = re.compile(r"\s*\b(caller|receiver|suspect|innocent)\s*:\s*", re.I)


def split_dialogue(text):
    parts = SPEAKER.split(text)
    # parts = [pre, speaker, utterance, speaker, utterance, ...]
    turns = [parts[i + 1].strip() for i in range(1, len(parts) - 1, 2) if parts[i + 1].strip()]
    return turns or [text.strip()]


def merge_short(sents, min_chars):
    """Whisper gives many short sentences; merge them into turns of a readable size."""
    turns, cur = [], ""
    for s in sents:
        cur = f"{cur} {s}".strip() if cur else s
        if len(cur) >= min_chars:
            turns.append(cur)
            cur = ""
    if cur:
        turns.append(cur)
    return turns


def stage_collect(args):
    import pandas as pd
    rows = []

    # BothBosu: English phone-call dialogues (3 sets, all balanced scam / not scam)
    seen = set()
    for fname, label_col in (("scam-dialogue_all.csv", "label"),
                             ("single-agent-scam-dialogue_all.csv", "labels"),
                             ("agent_conversation_all.csv", "labels")):
        df = pd.read_csv(ROOT / "bothbosu" / fname)
        for i, r in df.iterrows():
            text = str(r["dialogue"]).strip()
            key = re.sub(r"\W+", " ", text.lower())[:300]
            if key in seen:
                continue
            seen.add(key)
            is_scam = bool(int(r[label_col]))
            sid = f"bb-{fname.split('_')[0]}-{i}"
            f = stable_frac(sid)
            rows.append({"id": sid, "source": f"bothbosu:{fname.split('_')[0]}", "language": "en",
                         "turns": split_dialogue(text), "is_scam": is_scam,
                         "hint": BOTH_HINT[is_scam].get(r["type"], "Other_Scam" if is_scam else "Legitimate_Service_Call"),
                         "note": f"call type: {r['type']}",
                         "split": "test" if f < 0.1 else "val" if f < 0.17 else "train"})

    # TeleAntiFraud: Whisper transcripts + labels; Simplified -> Traditional (Taiwan phrasing)
    labels = {r["audio"]: r for r in read_jsonl(EXT / "tele_labels.jsonl")}
    tr = list({t["audio"]: t for p in sorted(EXT.glob("tele_transcripts*.jsonl")) for t in read_jsonl(p)}.values())
    if tr:
        from opencc import OpenCC
        s2t = OpenCC("s2twp")
        for t in tr:
            lab = labels.get(t["audio"])
            if not lab or not t["sentences"]:
                continue
            sents = [s2t.convert(s) for s in t["sentences"]]
            text_len = sum(len(s) for s in sents)
            if text_len < 40:
                continue
            note = f"scene: {s2t.convert(lab['scene'] or '')}"
            if lab["is_scam"] and lab.get("fraud_type"):
                note += f"; fraud type: {s2t.convert(lab['fraud_type'])}"
            sid = "tele-" + Path(t["audio"]).stem
            split = "test" if lab["split"] == "test" else ("val" if stable_frac(sid) < 0.07 else "train")
            rows.append({"id": sid, "source": "teleantifraud", "language": "zh-TW",
                         "turns": merge_short(sents, 40), "is_scam": lab["is_scam"],
                         "hint": TELE_HINT.get(lab.get("fraud_type"), "Other_Scam") if lab["is_scam"] else "Legitimate_Service_Call",
                         "note": note, "split": split})
    else:
        print("no data/ext/tele_transcripts.jsonl yet: TeleAntiFraud skipped")

    # SmishTank: real smishing SMS reported by the public (2022-2024, mostly US). Ads excluded.
    st = ROOT / "smishtank" / "smishtank.csv"
    if st.exists():
        df = pd.read_csv(st, encoding="utf-8", encoding_errors="replace")
        st_hint = {"Account Alert": "Account_Phishing", "Delivery": "Customs_Parcel_Phishing",
                   "Wrong Number/Romance Scam": "Romance_Scam", "Finance/Crypto": "Investment_Scam",
                   "Prize/Contest": "Prize_Lottery_Scam", "Job Advertisement": "Job_Scam",
                   "Lawsuits/Settlements": "Other_Scam", "Loans/Credit": "Other_Scam"}
        seen_st = set()
        for i, r in df.iterrows():
            cat = str(r.get("Message Categories"))
            text = str(r.get("MainText") or r.get("Fulltext") or "").replace("\\n", "\n").strip()
            key = re.sub(r"\W+", " ", text.lower())[:200]
            if cat not in st_hint or len(text) < 25 or key in seen_st:
                continue
            seen_st.add(key)
            sid = f"st-{r['messageid']}"
            f = stable_frac(sid)
            rows.append({"id": sid, "source": "smishtank", "language": "en", "turns": [text], "is_scam": True,
                         "hint": st_hint[cat], "note": f"real reported smishing SMS; brand: {r.get('Brand')}",
                         "split": "test" if f < 0.15 else "val" if f < 0.22 else "train"})

    # Mendeley SMS phishing (Mishra & Soni 2022, CC BY 4.0): smishing = scam, ham = normal SMS.
    # "spam" (ads) is skipped: unwanted but not fraud.
    ms = ROOT / "mendeley_sms_phishing_5971" / "Dataset_5971.csv"
    if ms.exists():
        df = pd.read_csv(ms, encoding="utf-8", encoding_errors="replace")
        ham = df[df.LABEL.str.lower() == "ham"].sample(n=900, random_state=0)
        smi = df[df.LABEL.str.lower() == "smishing"]
        for i, r in pd.concat([smi, ham]).iterrows():
            text = str(r.TEXT).strip()
            if len(text) < 20:
                continue
            is_scam = r.LABEL.lower() == "smishing"
            sid = f"ms-{i}"
            f = stable_frac(sid)
            rows.append({"id": sid, "source": "mendeley_sms", "language": "en", "turns": [text], "is_scam": is_scam,
                         "hint": "Prize_Lottery_Scam" if is_scam else "Legitimate_Other",
                         "note": "real SMS (UK/India, 2000s-2010s)" + ("; smishing" if is_scam else "; personal or service SMS"),
                         "split": "test" if f < 0.1 else "val" if f < 0.17 else "train"})

    # Robocalls: real recorded scam calls (English). Test only (license: no derivatives).
    for t in read_jsonl(EXT / "robocall_transcripts.jsonl"):
        if sum(len(s) for s in t["sentences"]) < 40:
            continue
        rows.append({"id": "rc-" + Path(t["audio"]).stem, "source": "robocall", "language": "en",
                     "turns": merge_short(t["sentences"], 80), "is_scam": True, "hint": "Other_Scam",
                     "note": "recorded robocall", "split": "test_only"})

    write_jsonl(EXT / "bare.jsonl", rows)
    c = collections.Counter((r["source"], r["split"], r["is_scam"]) for r in rows)
    print(f"{len(rows)} examples -> data/ext/bare.jsonl")
    for k, v in sorted(c.items()):
        print(f"  {v:6d}  {k}")


# ---------------------------------------------------------------- annotate
ANNOT_SYSTEM = ("You annotate training data for ScamShield, an anti-fraud copilot that protects "
                "international students in Taiwan. Output only JSON.")


def annot_prompt(row, style):
    zh = row["language"] != "en"
    scam = row["is_scam"]
    cats = SCAM_CATEGORIES if scam else LEGIT_CATEGORIES
    text = "\n".join(row["turns"])[:2500]
    return f"""This is a transcript of a phone call (or chat) the user received. It is {"a SCAM" if scam else "LEGITIMATE (not a scam)"}. Dataset note: {row["note"]}.
<<<
{text}
>>>

Return ONE JSON object with exactly these keys:
  "is_scam": {str(scam).lower()}
  "risk_score": integer, {"70-99: higher when money, codes or personal data are already being requested" if scam else "1-20"}
  "category": exactly one of {json.dumps(cats)} (suggested: {row["hint"]}; choose another only if it clearly fits better)
  "psychological_tactics": {"list of 2-4 short English tactic names actually used in this call" if scam else "[] (empty list)"}
  "cited_rule": ONE short sentence in your own words, in {"Traditional Chinese as used in Taiwan" if zh else "English"}, naming the official guidance that applies and what it says. {"Use Taiwan guidance (165 反詐騙專線, the bank, the government agency)" if zh else "The call may come from any country: name only real organizations that appear in or fit the call (e.g. the US Social Security Administration, the company named, the police); otherwise give the general rule (real agencies and companies never ask for payment, gift cards or codes over the phone)"}. Never invent organizations, rule or article numbers
  "safe_replies": list of exactly 2 short things the user can say or do, in {"Traditional Chinese" if zh else "English"}{", e.g. hang up and call the official number" if scam else ""}

Example of the style (different call):
{json.dumps(style, ensure_ascii=False)}"""


def stage_annotate(args):
    from generate_data import LocalQwen
    import generate_data
    generate_data.GEN_SYSTEM = ANNOT_SYSTEM

    rows = [r for r in read_jsonl(EXT / "bare.jsonl") if r["split"] != "test_only" or args.include_test]
    if not args.include_test:
        rows = [r for r in rows if r["split"] != "test"]
    # TeleAntiFraud: only label the balanced slice the mix can use (+15% for filter losses)
    tele = sorted((r for r in rows if r["source"] == "teleantifraud" and r["split"] == "train"),
                  key=lambda r: stable_frac(r["id"]))
    per = int(args.tele_cap * 1.15) // 2
    keep = {r["id"] for r in [t for t in tele if t["is_scam"]][:per] + [t for t in tele if not t["is_scam"]][:per]}
    rows = [r for r in rows if r["source"] != "teleantifraud" or r["split"] != "train" or r["id"] in keep]
    out = EXT / "annot.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in rows if r["id"] not in done][: args.limit]
    rng = random.Random(0)
    team = read_jsonl(DATA_DIR / "train.jsonl")
    print(f"{len(rows)} examples, {len(done)} annotated, {len(todo)} to do", flush=True)
    llm = LocalQwen(args.batch_size)
    # sort by length so batches pad less
    todo.sort(key=lambda r: len(query_text(r)))
    with out.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            prompts = []
            for r in batch:
                pool = [t for t in team if t["is_scam"] == r["is_scam"] and (t["language"] == "en") == (r["language"] == "en")] \
                    or [t for t in team if t["is_scam"] == r["is_scam"]]
                ex = rng.choice(pool)
                style = {k: ex[k] for k in ("is_scam", "risk_score", "category", "psychological_tactics", "cited_rule", "safe_replies")}
                prompts.append(annot_prompt(r, style))
            for r, o in zip(batch, llm.generate(prompts, max_new_tokens=400)):
                f.write(json.dumps({"id": r["id"], "raw": o}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  annotated {min(b + args.batch_size, len(todo))}/{len(todo)}", flush=True)


# ---------------------------------------------------------------- filter
def stage_filter(args):
    from gen_contrastive import to_trad
    from generate_data import parse_obj, simplified_chars
    from prepare_scam_detector import jaccard, shingles

    bare = {r["id"]: r for r in read_jsonl(EXT / "bare.jsonl")}
    ann = {r["id"]: r["raw"] for r in read_jsonl(EXT / "annot.jsonl")}
    test_sh = [shingles(query_text(r)) for p in ("test.jsonl", "test_tw.jsonl") for r in read_jsonl(DATA_DIR / p)]
    out = collections.defaultdict(list)
    rejected = []
    for rid, r in bare.items():
        base = {"language": r["language"], "turns": r["turns"], "is_scam": r["is_scam"],
                "source": r["source"], "id": rid}
        if r["split"] in ("test", "test_only"):  # test rows only need turns + label
            name = ("test_robocall_en" if r["source"] == "robocall" else
                    "test_sms_en" if r["source"] in ("smishtank", "mendeley_sms") else
                    "test_calls_en" if r["language"] == "en" else "test_calls_zh")
            out[name].append({**base, "category": r["hint"]})
            continue
        if rid not in ann:
            continue
        a = parse_obj(ann[rid])
        reason = None
        if a is None:
            reason = "unparseable annotation"
        else:
            try:
                a["risk_score"] = int(a.get("risk_score"))
            except (TypeError, ValueError):
                reason = "bad risk_score"
            if reason is None:
                if a.get("category") not in CATEGORIES:
                    a["category"] = r["hint"]  # fall back to the dataset's own type
                if (a["category"] in SCAM_CATEGORIES) != r["is_scam"]:
                    a["category"] = r["hint"]
                tactics, replies, rule = a.get("psychological_tactics"), a.get("safe_replies"), a.get("cited_rule")
                if not isinstance(tactics, list) or not isinstance(replies, list) or not isinstance(rule, str):
                    reason = "missing fields"
                elif len(replies) < 1 or not all(isinstance(x, str) and x.strip() for x in replies):
                    reason = "bad safe_replies"
                elif r["is_scam"] and not (60 <= a["risk_score"] <= 100):
                    reason = "scam with low risk"
                elif not r["is_scam"] and a["risk_score"] > 30:
                    reason = "legit with high risk"
                elif re.search(r"第\s*\d+\s*條|Rule\s*\d+|§|Article\s*\d+", rule):
                    reason = "invented rule number"
                elif r["language"] == "en" and re.search(r"Taiwan (Social Security|SSA|IRS)", rule):
                    reason = "invented organization"
                elif len(rule) > 160:
                    reason = "cited_rule too long"
                elif r["language"] == "en" and re.search(r"[一-鿿]", rule + " ".join(replies)):
                    reason = "Chinese in English example"
                elif r["language"] != "en" and simplified_chars(to_trad(rule) + "".join(map(to_trad, replies))):
                    reason = "Simplified characters in annotation"
        if reason:
            rejected.append({"id": rid, "reason": reason, "raw": ann[rid][:400]})
            continue
        if r["language"] != "en":
            rule, replies = to_trad(rule), [to_trad(x) for x in replies]
        rec = {**base, "risk_score": a["risk_score"], "category": a["category"],
               "psychological_tactics": [str(t) for t in tactics][:4] if r["is_scam"] else [],
               "cited_rule": rule.strip(), "safe_replies": [x.strip() for x in replies][:2],
               "hard_negative": not r["is_scam"]}
        out[r["split"]].append(rec)

    # remove anything resembling the Taiwan test sets, and near-duplicates inside train
    kept_sh = []
    for split in ("train", "val"):
        keep = []
        for rec in out[split]:
            sh = shingles(query_text(rec))
            if any(jaccard(sh, t) >= 0.5 for t in test_sh):
                rejected.append({"id": rec["id"], "reason": "too similar to a test example"})
            elif any(jaccard(sh, k) >= 0.8 for k in kept_sh[-3000:]):
                rejected.append({"id": rec["id"], "reason": "near-duplicate"})
            else:
                kept_sh.append(sh)
                keep.append(rec)
        out[split] = keep

    for name in [n for n in out if n.startswith("test_") and n != "test_robocall_en"]:
        rows = sorted(out[name], key=lambda r: stable_frac(r["id"]))  # balanced, capped test sets
        per = args.test_cap // 2
        out[name] = [r for r in rows if r["is_scam"]][:per] + [r for r in rows if not r["is_scam"]][:per]
    for name, rows in out.items():
        write_jsonl(EXT / f"{name}.jsonl", rows)
        c = collections.Counter((r["source"].split(":")[0], r["is_scam"]) for r in rows)
        print(f"{name:18s} {len(rows):6d}  {dict(c)}")
    write_jsonl(EXT / "rejected.jsonl", rejected)
    print(f"rejected {len(rejected)}:", collections.Counter(r["reason"] for r in rejected).most_common())
    cats = collections.Counter(r["category"] for r in out["train"])
    print("train categories:", cats.most_common())


# ---------------------------------------------------------------- accent (test set)
def stage_accent(args):
    """Chinese-accented English calls (make_accent_calls.py) + their Whisper transcripts -> test set."""
    man = {r["file"].split("/")[-1]: r for r in read_jsonl(ROOT / "accent_calls" / "manifest.jsonl")}
    rows = []
    for t in read_jsonl(EXT / "accent_transcripts.jsonl"):
        m = man.get(Path(t["audio"]).name)
        if m and t["sentences"]:
            rows.append({"id": "acc-" + m["id"], "source": "accent_tts", "language": "en",
                         "turns": merge_short(t["sentences"], 80), "is_scam": m["is_scam"],
                         "category": BOTH_HINT[m["is_scam"]].get(m["type"], "Other_Scam" if m["is_scam"] else "Legitimate_Service_Call")})
    write_jsonl(EXT / "test_accent_en.jsonl", rows)
    print(f"{len(rows)} accented calls -> data/ext/test_accent_en.jsonl ({sum(r['is_scam'] for r in rows)} scam)")


# ---------------------------------------------------------------- mix (final training files)
def stage_mix(args):
    """Combine everything into data/v3/mix_{train,val}.jsonl with a controlled balance:
    the Taiwan data (team + generated + contrastive) is repeated so the big external
    sets don't drown it, and TeleAntiFraud is capped (balanced scam/normal)."""
    rng = random.Random(0)
    V3 = DATA_DIR / "v3"
    ext_train = read_jsonl(EXT / "train.jsonl")
    tele = [r for r in ext_train if r["source"] == "teleantifraud"]
    rest = [r for r in ext_train if r["source"] != "teleantifraud"]
    rng.shuffle(tele)
    half = args.tele_cap // 2
    tele = [r for r in tele if r["is_scam"]][:half] + [r for r in tele if not r["is_scam"]][:half]
    parts = {
        "team": (read_jsonl(DATA_DIR / "train.jsonl"), 3),
        "gen_v3": (read_jsonl(V3 / "gen_train.jsonl"), 1),
        "contrastive": (read_jsonl(V3 / "contrastive_train.jsonl"), 2),
        "teleantifraud": (tele, 1),
        "english_calls_sms": (rest, 1),
    }
    train = []
    for name, (rows, rep) in parts.items():
        print(f"  {name:18s} {len(rows):6d} x{rep}")
        train += rows * rep
    rng.shuffle(train)
    val = read_jsonl(DATA_DIR / "val.jsonl") + read_jsonl(V3 / "gen_val.jsonl") + \
        read_jsonl(V3 / "contrastive_val.jsonl")
    ev = read_jsonl(EXT / "val.jsonl")
    rng.shuffle(ev)
    val += ev[:300]
    keys = ("id", "language", "turns", "is_scam", "risk_score", "category", "psychological_tactics",
            "cited_rule", "safe_replies", "hard_negative", "source")
    write_jsonl(V3 / "mix_train.jsonl", [{k: r[k] for k in keys if k in r} for r in train])
    write_jsonl(V3 / "mix_val.jsonl", [{k: r[k] for k in keys if k in r} for r in val])
    n_scam = sum(r["is_scam"] for r in train)
    print(f"mix_train {len(train)} ({n_scam} scam / {len(train) - n_scam} legit), mix_val {len(val)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["labels", "collect", "annotate", "filter", "accent", "mix"])
    ap.add_argument("--tele-cap", type=int, default=5000, help="annotate/mix: max TeleAntiFraud training calls")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--test-cap", type=int, default=400, help="filter: max rows per test set (balanced)")
    ap.add_argument("--include-test", action="store_true", help="also annotate test rows (not needed)")
    args = ap.parse_args()
    EXT.mkdir(parents=True, exist_ok=True)
    {"labels": stage_labels, "collect": stage_collect, "annotate": stage_annotate, "filter": stage_filter,
     "accent": stage_accent, "mix": stage_mix}[args.stage](args)


if __name__ == "__main__":
    main()
