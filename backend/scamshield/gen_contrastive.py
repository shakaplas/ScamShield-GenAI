"""Targeted v3 examples for the two blind spots in RESULTS.md.

1. Domain twins: the SAME official-sounding notice twice. The scam version links to a
   look-alike domain (real ones from the 165 fake-website list, or built from its most
   common patterns); the legitimate version links only to the organization's real domain
   (or to no link at all). Teaches the model to check the link's domain.
2. LINE friend hijack: multi-turn chats from a "friend" whose account was taken over
   (borrow money, forward an SMS code, vote link, buy game points / gift cards), plus
   legitimate friend chats about money so the model doesn't flag every friend.

Output: data/v3/contrastive_raw.jsonl (model output), then filtered into
data/v3/contrastive_train.jsonl / contrastive_val.jsonl (pairs never cross the split).

    python gen_contrastive.py --pairs 220 --line 160      # generate + filter (~1 h)
    python gen_contrastive.py --filter-only
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

from common import CATEGORIES, DATA_DIR, SCAM_CATEGORIES, query_text

OUT = DATA_DIR / "v3"
RAW = OUT / "contrastive_raw.jsonl"
BLACKLIST = Path("..") / "external_datasets" / "tw165_blacklist" / "fake_invest_sites.csv"

# Real organizations and their real domains / channels (checked by hand).
ORGS = [
    # (name zh, name en, real domain, typical notices, scam category)
    ("財政部", "Ministry of Finance", "www.mof.gov.tw", ["普發現金 / 振興補助領取", "退稅通知"], "Fake_Government_Subsidy"),
    ("財政部電子申報繳稅服務網", "eTax portal", "www.etax.nat.gov.tw", ["綜合所得稅退稅入帳", "稅額核定通知"], "Fake_Government_Subsidy"),
    ("衛生福利部", "Ministry of Health and Welfare", "www.mohw.gov.tw", ["防疫/育兒補助申請", "長照補助"], "Fake_Government_Subsidy"),
    ("中央健康保險署", "National Health Insurance Administration", "www.nhi.gov.tw", ["健保卡停用通知", "健保費補繳"], "NHI_Hospital_Transfer"),
    ("勞動部", "Ministry of Labor", "www.mol.gov.tw", ["勞工紓困補助", "外籍學生工作許可"], "Fake_Government_Subsidy"),
    ("內政部移民署", "National Immigration Agency", "www.immigration.gov.tw", ["居留證(ARC)到期展延", "居留資料異常"], "NIA_ARC_Violation"),
    ("交通部公路局監理服務網", "Highway Bureau (MVDIS)", "www.mvdis.gov.tw", ["交通罰單逾期未繳", "駕照/行照註銷通知"], "Fake_Government_Subsidy"),
    ("遠通電收 ETC", "Far Eastern Electronic Toll (ETC)", "www.fetc.net.tw", ["通行費欠費補繳", "ETC 帳戶扣款失敗"], "Account_Phishing"),
    ("中華郵政", "Chunghwa Post", "www.post.gov.tw", ["包裹地址不全無法投遞", "掛號信招領"], "Customs_Parcel_Phishing"),
    ("台灣電力公司", "Taipower", "www.taipower.com.tw", ["電費逾期即將停電", "電費退費"], "Account_Phishing"),
    ("台灣自來水公司", "Taiwan Water", "www.water.gov.tw", ["水費逾期通知"], "Account_Phishing"),
    ("中華電信", "Chunghwa Telecom", "www.cht.com.tw", ["帳單逾期停話", "積分即將到期兌換"], "Prize_Lottery_Scam"),
    ("國泰世華銀行", "Cathay United Bank", "www.cathaybk.com.tw", ["帳戶異常凍結", "信用卡消費通知"], "Account_Phishing"),
    ("玉山銀行", "E.SUN Bank", "www.esunbank.com", ["網銀密碼到期更新", "大額轉帳確認"], "Account_Phishing"),
    ("中國信託", "CTBC Bank", "www.ctbcbank.com", ["信用卡紅利點數到期", "帳戶驗證"], "Account_Phishing"),
    ("臺灣銀行", "Bank of Taiwan", "www.bot.com.tw", ["帳戶資料更新", "存款利息入帳"], "Account_Phishing"),
    ("蝦皮購物", "Shopee", "shopee.tw", ["訂單異常需重新驗證", "賣家帳戶認證"], "Ecommerce_ATM_Setup"),
    ("7-ELEVEN 交貨便", "7-ELEVEN pickup", "www.7-11.com.tw", ["包裹到店取件", "賣場認證/金流驗證"], "Ecommerce_ATM_Setup"),
    ("黑貓宅急便", "T-Cat delivery", "www.t-cat.com.tw", ["包裹配送失敗重新預約", "到付運費"], "Customs_Parcel_Phishing"),
    ("LINE", "LINE", "line.me", ["帳號異地登入", "LINE Pay 回饋"], "Account_Phishing"),
]
SCAM_TLDS = ["top", "xyz", "vip", "cc", "com", "shop", "online", "site", "cyou", "buzz", "icu", "info"]
SHORTENERS = ["reurl.cc", "bit.ly", "lihi.cc", "pse.is"]


def lookalike(domain, rng):
    """A fake domain built the way real phishing domains in the 165 list are built."""
    core = domain.replace("www.", "").split(".")[0]
    year = rng.choice(["", "2025", "2026", "tw", "-tw"])
    pats = [
        f"{core}-gov.{rng.choice(SCAM_TLDS)}",
        f"{core}{year}.{rng.choice(SCAM_TLDS)}",
        f"{core}.gov-tw.{rng.choice(SCAM_TLDS)}",
        f"{domain.replace('www.', '')}.{rng.choice(['pay', 'verify', 'help', 'service'])}-{rng.randint(10, 99)}.{rng.choice(SCAM_TLDS)}",
        f"tw-{core}.{rng.choice(SCAM_TLDS)}",
        f"{core}-{rng.choice(['pay', 'help', 'service', 'refund', 'verify'])}.{rng.choice(SCAM_TLDS)}",
        f"{rng.choice(SHORTENERS)}/{''.join(rng.choice('abcdefghjkmnpqrstuvwxyz23456789') for _ in range(6))}",
    ]
    return rng.choice(pats)


def legit_category(domain):
    if domain.endswith(".gov.tw") or "nat.gov" in domain:
        return "Legitimate_Government_Notice"
    if re.search(r"bk|bank|bot\.com|ctbc", domain):
        return "Legitimate_Bank_Alert"
    if re.search(r"shopee|7-11|t-cat|post", domain):
        return "Legitimate_Order_Shipping"
    return "Legitimate_Other"


def real_blacklist(rng, n=400):
    """Real reported scam domains (165 list) that imitate brands or look official."""
    try:
        rows = list(csv.DictReader(BLACKLIST.open(encoding="utf-8-sig")))
    except FileNotFoundError:
        return []
    urls = sorted({r["網址"].strip().split("/")[0] for r in rows if r.get("網址")})
    brandy = [u for u in urls if re.search(r"gov|post|shopee|7-11|bank|line|pay|tw", u)]
    return rng.sample(brandy, min(n, len(brandy)))


SYSTEM = ("You create realistic training data for ScamShield, an anti-fraud copilot that protects "
          "international students in Taiwan. Output only JSON.")

FIELDS = """Each example is an object with exactly these keys:
  "language": "{lang}"
  "turns": list of message strings the user received
  "is_scam": true or false
  "risk_score": integer (scams 75-99, legitimate 2-15)
  "category": one of {cats}
  "psychological_tactics": 2-4 short English tactic names ([] for legitimate)
  "cited_rule": ONE short sentence in your own words in {rule_lang}, e.g. why the link's domain proves it is fake / real. Never invent rule or article numbers
  "safe_replies": exactly 2 short actions for the user, in {rule_lang}"""


def twin_prompt(org, notice, scam_url, lang):
    zh, en, real, _, cat = org
    zh_lang = lang == "zh-TW"
    return f"""Write a contrastive PAIR of SMS/LINE notices from {zh if zh_lang else en} about: {notice}.

"scam": a phishing SMS that copies the organization's official tone and wording (realistic: short, sender tag like {"【" + zh + "】" if zh_lang else "[" + en + "]"}, amount, deadline, a link). Its link uses the FAKE domain {scam_url}. It may ask to log in, enter card data, pay a small fee, or "verify".
"legit": the REAL notice on the same topic with almost the same wording, from the real organization. It either has no link, or links only to the real domain https://{real} (or tells the user to open the official app / call the official number). It never asks for card numbers, passwords, OTP codes or payment through a link.

The two messages must look as similar as possible: the domain and the request are the difference.
"turns" holds ONLY the text of the message(s) exactly as received (1-2 messages). No warnings, comments or explanations inside turns.
Write both in {"Traditional Chinese as used in Taiwan (繁體中文，台灣用語), never Simplified characters" if zh_lang else "natural English, as sent to an international student living in Taiwan"}.

Return {{"scam": {{...}}, "legit": {{...}}}}.
{FIELDS.format(lang=lang, cats=json.dumps([cat, "Legitimate_Government_Notice", "Legitimate_Bank_Alert", "Legitimate_Order_Shipping", "Legitimate_Other"]), rule_lang="Traditional Chinese" if zh_lang else "English")}
For "scam" use category "{cat}" (or Fake_Government_Subsidy / Account_Phishing if clearly better). For "legit" use a Legitimate_ category."""


LINE_SCAM = [
    "借錢：說自己急需周轉、手機/網銀出問題，請你先轉帳到「朋友的帳戶」",
    "簡訊驗證碼：請你把剛收到的簡訊驗證碼傳給他（其實是要盜你的 LINE 或綁定付款）",
    "投票連結：請你幫忙投票給參賽的小孩/朋友，連結要求用 LINE 登入",
    "代買點數：請你到超商幫忙買遊戲點數 / Apple 禮品卡，把序號拍照傳給他",
    "代收包裹/貨款：請你幫忙用你的帳戶收款再轉出",
    "手機號碼：請你給他電話號碼和收到的認證碼，說要幫你報名活動或領贈品",
]
LINE_LEGIT = [
    "朋友提議 AA 制分攤聚餐費用，附上大家都知道的金額和明細，請你方便時轉帳或下次見面再給現金",
    "室友提醒你繳這個月的水電費分攤，金額和之前一樣，說可以見面給",
    "同學請你幫忙在學校官方網站的活動頁面投票（不需要登入 LINE、不需要驗證碼）",
    "朋友說自己換新手機號碼，請你更新聯絡人，並在電話中聊過、內容是你們之間的私事",
    "家人提醒你回台前幫忙買東西，說回來再算錢",
]


def line_prompt(scenario, is_scam, lang):
    zh_lang = lang == "zh-TW"
    kind = ("a SCAM: the friend's LINE account was hijacked and the scammer writes as the friend"
            if is_scam else "LEGITIMATE: a real friend chat about money or favors, normal and safe")
    return f"""Write ONE LINE chat the user receives from a friend (3-6 messages from the friend), which is {kind}.
Scenario: {scenario}
"turns" holds ONLY the friend's messages exactly as received. {"The scammer pretends to BE the friend and never says the account was hacked or stolen. " if is_scam else ""}Make it realistic: casual tone, nicknames, emoji, typos; {"urgency, excuses why they can't call (手機壞了/在開會), pressure" if is_scam else "concrete shared context only real friends know, no pressure, ok to wait or meet in person"}.
Write in {"Traditional Chinese as used in Taiwan (繁體中文，台灣用語), never Simplified characters" if zh_lang else "natural English (an international student in Taiwan chatting with a friend; Taiwan places, NT$, 7-11 are fine)"}.

Return {{"chat": {{...}}}}.
{FIELDS.format(lang=lang, cats=json.dumps(["LINE_Friend_Hijack"] if is_scam else ["Legitimate_Other"]), rule_lang="Traditional Chinese" if zh_lang else "English")}"""


def build_jobs(n_pairs, n_line, rng):
    real_bad = real_blacklist(rng)
    jobs = []
    for i in range(n_pairs):
        org = rng.choice(ORGS)
        notice = rng.choice(org[3])
        # one in four uses a real reported scam domain, the rest a look-alike of this organization
        url = rng.choice(real_bad) if real_bad and rng.random() < 0.25 else lookalike(org[2], rng)
        url = "https://" + url if not url.startswith("http") else url
        lang = "en" if rng.random() < 0.3 else "zh-TW"
        jobs.append({"job": f"twin-{i:04d}", "kind": "twin", "lang": lang, "org": org[2], "url": url,
                     "prompt": twin_prompt(org, notice, url, lang)})
    for i in range(n_line):
        is_scam = rng.random() < 0.65
        lang = "en" if rng.random() < 0.3 else "zh-TW"
        scen = rng.choice(LINE_SCAM if is_scam else LINE_LEGIT)
        jobs.append({"job": f"line-{i:04d}", "kind": "line", "lang": lang, "is_scam": is_scam,
                     "prompt": line_prompt(scen, is_scam, lang)})
    return jobs


_CC = None


def to_trad(text):
    global _CC
    if _CC is None:
        from opencc import OpenCC
        _CC = OpenCC("s2tw")
    return _CC.convert(text)


def check(ex, want_scam, lang, job):
    from generate_data import simplified_chars
    if not isinstance(ex, dict):
        return "not an object"
    for k, t in (("turns", list), ("psychological_tactics", list), ("safe_replies", list), ("cited_rule", str)):
        if not isinstance(ex.get(k), t):
            return f"bad {k}"
    if not ex["turns"] or not all(isinstance(t, str) and t.strip() for t in ex["turns"]):
        return "empty turns"
    try:
        ex["risk_score"] = int(ex["risk_score"])
    except (TypeError, ValueError, KeyError):
        return "bad risk_score"
    if str(ex.get("is_scam")).lower() != str(want_scam).lower():
        return "label flipped"
    ex["is_scam"], ex["language"] = want_scam, lang
    if job["kind"] == "line":
        ex["category"] = "LINE_Friend_Hijack" if want_scam else "Legitimate_Other"
    else:
        org = next(o for o in ORGS if o[2] == job["org"])
        ex["category"] = org[4] if want_scam else legit_category(job["org"])
    if lang == "en":
        body = "".join(ex["turns"])
        if len(re.findall(r"[\u4e00-\u9fff]", body)) > 0.2 * max(1, len(body)):
            return "English example written in Chinese"
    if want_scam and ex["risk_score"] < 60 or not want_scam and ex["risk_score"] > 30:
        return "risk inconsistent with label"
    text = " ".join(ex["turns"])
    if job["kind"] == "twin":
        host = re.sub(r"^https?://", "", job["url"]).split("/")[0]
        if want_scam and host not in text:
            return "scam twin lost its fake domain"
        if not want_scam:
            for u in re.findall(r"(?:https?://)?((?:[\w-]+\.)+[a-z]{2,})", text):
                if not (u.endswith(".gov.tw") or u.endswith(job["org"].replace("www.", "")) or u.endswith("nat.gov.tw")):
                    return f"legit twin links to {u}"
    if lang == "zh-TW":  # fix stray Simplified characters instead of throwing the example away
        ex["turns"] = [to_trad(t) for t in ex["turns"]]
        ex["cited_rule"] = to_trad(ex["cited_rule"])
        ex["safe_replies"] = [to_trad(str(t)) for t in ex["safe_replies"]]
        text = " ".join(ex["turns"])
    all_text = text + ex["cited_rule"] + "".join(map(str, ex["safe_replies"]))
    if lang == "zh-TW" and simplified_chars(all_text):
        return "Simplified characters"
    if lang == "en" and re.search(r"[一-鿿]", ex["cited_rule"] + "".join(map(str, ex["safe_replies"]))):
        return "Chinese in English annotation"
    if re.search(r"[぀-ヿ]", all_text):
        return "Japanese kana"
    if re.search(r"第\s*\d+\s*條|Rule\s*\d+|§|Article\s*\d+", ex["cited_rule"]) or len(ex["cited_rule"]) > 160:
        return "bad cited_rule"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=220)
    ap.add_argument("--line", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--filter-only", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)

    if not args.filter_only:
        import generate_data
        generate_data.GEN_SYSTEM = SYSTEM
        jobs = build_jobs(args.pairs, args.line, rng)
        done = {json.loads(l)["job"] for l in RAW.open(encoding="utf-8")} if RAW.exists() else set()
        todo = [j for j in jobs if j["job"] not in done]
        print(f"{len(jobs)} jobs, {len(todo)} to generate", flush=True)
        llm = generate_data.LocalQwen(args.batch_size)
        with RAW.open("a", encoding="utf-8") as f:
            for b in range(0, len(todo), args.batch_size):
                batch = todo[b:b + args.batch_size]
                for j, o in zip(batch, llm.generate([j["prompt"] for j in batch], max_new_tokens=1100)):
                    f.write(json.dumps({**{k: v for k, v in j.items() if k != "prompt"}, "raw": o}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  generated {min(b + args.batch_size, len(todo))}/{len(todo)}", flush=True)

    # ---- filter
    from generate_data import parse_obj
    from prepare_scam_detector import jaccard, shingles
    test_sh = [shingles(query_text(json.loads(l))) for p in ("test.jsonl", "test_tw.jsonl")
               for l in (DATA_DIR / p).open(encoding="utf-8") if l.strip()]
    kept, rejected, kept_sh = [], [], []
    for row in (json.loads(l) for l in RAW.open(encoding="utf-8")):
        obj = parse_obj(row["raw"])
        if obj is None:
            rejected.append({"job": row["job"], "reason": "unparseable"})
            continue
        parts = [("scam", True), ("legit", False)] if row["kind"] == "twin" else [("chat", row["is_scam"])]
        group = []
        for key, want in parts:
            ex = obj.get(key) if key in obj else (obj if key == "chat" and "turns" in obj else None)
            reason = check(ex, want, row["lang"], row)
            if reason is None:
                sh = shingles(query_text(ex))
                if any(jaccard(sh, t) >= 0.5 for t in test_sh):
                    reason = "too similar to a test example"
                elif any(jaccard(sh, k) >= 0.75 for k in kept_sh):
                    reason = "near-duplicate"
            if reason:
                rejected.append({"job": row["job"], "part": key, "reason": reason, "example": ex})
                group = None
                break
            group.append((ex, sh))
        if not group:  # a twin pair is kept only as a pair
            continue
        for ex, sh in group:
            kept_sh.append(sh)
            ex = {k: ex[k] for k in ("language", "turns", "is_scam", "risk_score", "category",
                                     "psychological_tactics", "cited_rule", "safe_replies")}
            ex.update({"source": f"contrastive:{row['kind']}", "seed_id": row["job"],
                       "hard_negative": not ex["is_scam"]})
            kept.append(ex)

    jobs_kept = sorted({e["seed_id"] for e in kept})
    random.Random(1).shuffle(jobs_kept)
    val_jobs = set(jobs_kept[: max(1, len(jobs_kept) // 10)])
    splits = {"train": [], "val": []}
    for e in kept:
        splits["val" if e["seed_id"] in val_jobs else "train"].append(e)
    for name, rows in splits.items():
        with (OUT / f"contrastive_{name}.jsonl").open("w", encoding="utf-8") as f:
            for i, e in enumerate(rows):
                e["id"] = f"con-{name}-{i:04d}"
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with (OUT / "contrastive_rejected.jsonl").open("w", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"kept {len(kept)} (train {len(splits['train'])}, val {len(splits['val'])}), rejected {len(rejected)}")
    print("by source/label:", dict(Counter((e["source"], e["is_scam"], e["language"]) for e in kept)))
    print("rejections:", Counter(r["reason"].split(" links to")[0] for r in rejected).most_common(8))


if __name__ == "__main__":
    main()
