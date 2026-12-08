"""Collapse the noisy generated category names into a fixed set (v3 data clean-up).

Reads data/gen/{train,val}.jsonl and writes data/v3/gen_{train,val}.jsonl.
The original files are not changed. Prints how each old name was mapped.

    python normalize_categories.py            # write files + mapping report
    python normalize_categories.py --dry-run  # report only
"""
import argparse, collections, json, os, re

from common import LEGIT_CATEGORIES as LEGIT, SCAM_CATEGORIES as SCAM

# First matching rule wins. Patterns are matched against the lower-cased old name.
SCAM_RULES = [
    (r"otp|isolation", "Bank_OTP_Isolation"),
    (r"atm|ecommerce|shopee|customer_service|installment", "Ecommerce_ATM_Setup"),
    (r"customs|parcel|shipping|delivery|package|logistic", "Customs_Parcel_Phishing"),
    (r"nhi|hospital|health_insurance", "NHI_Hospital_Transfer"),
    (r"nia|arc|immigration|visa|resident", "NIA_ARC_Violation"),
    (r"(^|_)line(_|$)|friend|hijack", "LINE_Friend_Hijack"),
    (r"judicial|police|prosecut|court|law_agency|investigation|ssn|social_security|irs",
     "Government_Impersonation"),
    (r"kidnap|ransom|abduct", "Kidnapping_Ransom_Scam"),
    (r"prize|lottery|sweepstake|reward|winning|redeem|gift", "Prize_Lottery_Scam"),
    (r"antivirus|malware|tech|virus|computer|support", "Tech_Support_Scam"),
    (r"subsid|covid|epidemic|government|gov_|benefit|tax|refund|welfare|stimulus|voucher",
     "Fake_Government_Subsidy"),
    (r"invest|stock|crypto|fish|fund|trading|financ", "Investment_Scam"),
    (r"job|work|part_time|employ|recruit|salary", "Job_Scam"),
    (r"romance|love|dating|relationship", "Romance_Scam"),
    (r"phish|account|password|login|bank|verif|suspen|authenticat", "Account_Phishing"),
]
LEGIT_RULES = [
    (r"bank|card|payment|transaction|account|security|fraud_alert|otp", "Legitimate_Bank_Alert"),
    (r"universit|school|arc|student|campus|course", "Legitimate_University_ARC"),
    (r"convenience|pickup|7-?11|familymart", "Legitimate_Convenience_Pickup"),
    (r"govern|nhi|police|tax|public|official|warning|advisory|165", "Legitimate_Government_Notice"),
    (r"order|purchase|shipping|delivery|package|merchant|shopee|receipt", "Legitimate_Order_Shipping"),
    (r"appointment|call|reservation|booking|taxi|restaurant|telecom|support|service", "Legitimate_Service_Call"),
]


def map_category(old, is_scam):
    if old in (SCAM if is_scam else LEGIT):
        return old
    key = old.lower()
    for pat, new in (SCAM_RULES if is_scam else LEGIT_RULES):
        if re.search(pat, key):
            return new
    return "Other_Scam" if is_scam else "Legitimate_Other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gen")
    ap.add_argument("--out", default="data/v3")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mapping = collections.defaultdict(collections.Counter)
    new_counts = collections.Counter()
    if not args.dry_run:
        os.makedirs(args.out, exist_ok=True)
    for split in ("train", "val"):
        rows = [json.loads(l) for l in open(f"{args.src}/{split}.jsonl", encoding="utf-8")]
        for r in rows:
            old = r["category"]
            r["category"] = map_category(old, r["is_scam"])
            if old != r["category"]:
                r["category_orig"] = old
            mapping[r["category"]][old] += 1
            new_counts[r["category"]] += 1
        if not args.dry_run:
            with open(f"{args.out}/gen_{split}.jsonl", "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{sum(len(v) for v in mapping.values())} old names -> {len(new_counts)} categories\n")
    for new, n in new_counts.most_common():
        olds = ", ".join(f"{o}({c})" for o, c in mapping[new].most_common() if o != new)
        print(f"{n:4d} {new}" + (f"\n       <- {olds}" if olds else ""))


if __name__ == "__main__":
    main()
