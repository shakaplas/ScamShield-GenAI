"""Download the 165 "Fraud Rumor Refutation Zone" dataset (data.gov.tw #38262) and
turn all its entries into one Markdown retrieval document. Every entry is kept:
the "this rumor is false" entries also help the model tell real notices from fakes,
and retrieval only returns the closest matches anyway.

    python fetch_165.py --out data/rag_docs/05_165_fraud_refutation_zone.md

Source: National Police Agency, Ministry of the Interior, via data.gov.tw (dataset 38262),
Open Government Data License, version 1.0 (attribution required; kept in the file header).
"""
import argparse
import csv
import io
import re
import urllib.request

DATASET_PAGE = "https://data.gov.tw/dataset/38262"
CSV_URL = ("https://opdadm.moi.gov.tw/api/v1/no-auth/resource/api/dataset/"
           "4F4DF9A5-DF4C-4EE8-A50D-869347D38D9E/resource/B40E130E-BC1C-4AA8-BF55-4DC9B0C5A083/download")

URL_RE = re.compile(r"https?://[^\s\"'<>）)」』]+", re.I)


def defang(url):
    """Keep official .gov.tw links; make every other link non-clickable."""
    host = re.sub(r"^https?://", "", url, flags=re.I).split("/")[0].lower()
    if host.endswith(".gov.tw"):
        return url
    return re.sub(r"^http", "hxxp", url, flags=re.I).replace(".", "[.]")


def clean(text):
    text = text.replace("\r", "")
    text = re.sub(r"[ \t　]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return URL_RE.sub(lambda m: defang(m.group(0)), text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/rag_docs/05_165_fraud_refutation_zone.md")
    ap.add_argument("--csv", help="use a local copy of the CSV instead of downloading")
    args = ap.parse_args()

    if args.csv:
        raw = open(args.csv, encoding="utf-8-sig").read()
    else:
        req = urllib.request.Request(CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=120).read().decode("utf-8-sig")

    rows = list(csv.DictReader(io.StringIO(raw)))
    kept = sorted(((r["發佈時間"].strip(), r["標題"].strip(), clean(r["發佈內容"])) for r in rows),
                  reverse=True)

    lines = [
        "# 165 反詐騙諮詢專線－詐騙闢謠專區 (165 Fraud Rumor Refutation Zone)",
        "",
        f"Source: National Police Agency (內政部警政署), data.gov.tw dataset 38262 ({DATASET_PAGE}). "
        "Open Government Data License v1.0. Non-government links are defanged (hxxp, [.]).",
        "",
    ]
    for date, title, body in kept:
        lines += [f"## {title}", "", f"發佈時間 / Published: {date}", "", body, ""]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"{len(rows)} entries ({kept[-1][0][:10]} to {kept[0][0][:10]}) -> {args.out}")


if __name__ == "__main__":
    main()
