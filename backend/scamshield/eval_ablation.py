"""Ablation on the held-out test set: base vs. QLoRA, each with and without RAG.

- The model is loaded once; the adapter is loaded once and switched off with
  `disable_adapter()` for the base-model runs.
- All setups use the same prompt builder as training and the demo.
- An answer that isn't valid JSON counts as WRONG (no keyword guessing); the
  JSON-validity and full-schema rates are reported separately.
- Per-example outputs go to artifacts/eval_predictions.jsonl so you can read them.

    python eval_ablation.py                       # all 4 setups
    python eval_ablation.py --setups base_rag     # baseline only (no adapter needed)
    python eval_ablation.py --test data/test_tw.jsonl --tag tw_v1   # 300 real-style Taiwan messages
"""
import argparse
import contextlib
import json
import statistics

from common import (
    ADAPTER_DIR, ARTIFACTS, Retriever, build_messages, generate, hardware_profile,
    load_jsonl, load_quantized_base, load_tokenizer, parse_output, query_text, schema_complete,
)


def metrics(rows):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    y_true = [r["label"] for r in rows]
    y_pred = [r["pred"] if r["valid"] else (not r["label"]) for r in rows]  # invalid -> wrong
    p, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=True, zero_division=0)
    legit = [r for r in rows if not r["label"]]
    risk_err = [abs(r["pred_risk"] - r["risk_score"]) for r in rows
                if r["valid"] and r["risk_score"] is not None
                and isinstance(r["pred_risk"], (int, float)) and not isinstance(r["pred_risk"], bool)]
    lat = sorted(r["latency"] for r in rows)
    return {
        "n": len(rows),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "scam_precision": round(p, 4),
        "scam_recall": round(rc, 4),
        "scam_f1": round(f1, 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "false_alarm_rate_legit": round(sum(not (r["valid"] and not r["pred"]) for r in legit) / len(legit), 4) if legit else None,
        "risk_score_mae": round(statistics.mean(risk_err), 1) if risk_err else None,
        "json_valid_pct": round(100 * sum(r["valid"] for r in rows) / len(rows), 1),
        "full_schema_pct": round(100 * sum(r["complete"] for r in rows) / len(rows), 1),
        "latency_mean_s": round(statistics.mean(lat), 2),
        "latency_max_s": round(lat[-1], 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/test.jsonl")
    ap.add_argument("--adapter", default=str(ADAPTER_DIR))
    ap.add_argument("--rag-k", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N examples")
    ap.add_argument("--setups", default="base,base_rag,qlora,qlora_rag")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    args = ap.parse_args()

    test, _ = load_jsonl(args.test, require_copilot=False)
    test = test[: args.limit] if args.limit else test
    setups = args.setups.split(",")
    needs_adapter = any(s.startswith("qlora") for s in setups)
    print(f"test examples: {len(test)} | setups: {setups}")

    cfg = hardware_profile()
    tokenizer = load_tokenizer()
    model = load_quantized_base(cfg["dtype"])
    if needs_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    retriever = Retriever() if any(s.endswith("_rag") for s in setups) else None
    contexts = {r["id"]: retriever.search(query_text(r), args.rag_k) for r in test} if retriever else {}

    results, all_preds = {}, []
    for setup in setups:
        use_adapter = setup.startswith("qlora")
        use_rag = setup.endswith("_rag")
        ctx_mgr = model.disable_adapter() if (needs_adapter and not use_adapter) else contextlib.nullcontext()
        rows = []
        with ctx_mgr:
            for i, rec in enumerate(test, 1):
                msgs = build_messages(rec["turns"], contexts.get(rec["id"]) if use_rag else None)
                raw, latency = generate(model, tokenizer, msgs)
                parsed = parse_output(raw)
                rows.append({
                    "setup": setup, "id": rec["id"], "label": rec["is_scam"],
                    "category": rec.get("category", "?"), "risk_score": rec.get("risk_score"),
                    "valid": parsed is not None, "complete": schema_complete(parsed),
                    "pred": parsed["is_scam"] if parsed else None,
                    "pred_category": parsed.get("category") if parsed else None,
                    "pred_risk": parsed.get("risk_score") if parsed else None,
                    "latency": latency, "raw": raw,
                })
                mark = "ok " if rows[-1]["valid"] and rows[-1]["pred"] == rec["is_scam"] else "XX "
                print(f"  {setup} {i}/{len(test)} {mark}{rec.get('category', 'scam' if rec['is_scam'] else 'legit')}")
        results[setup] = metrics(rows)
        all_preds.extend(rows)

    ARTIFACTS.mkdir(exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    (ARTIFACTS / f"eval_results{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(ARTIFACTS / f"eval_predictions{tag}.jsonl", "w", encoding="utf-8") as f:
        for r in all_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    keys = ["accuracy", "scam_f1", "false_alarm_rate_legit", "risk_score_mae", "json_valid_pct", "full_schema_pct", "latency_mean_s"]
    print("\n" + "setup".ljust(11) + "".join(k.rjust(24) for k in keys))
    for s, m in results.items():
        print(s.ljust(11) + "".join(str(m[k]).rjust(24) for k in keys))
    print(f"\nSaved artifacts/eval_results{tag}.json and artifacts/eval_predictions{tag}.jsonl")
    if len(test) < 100:
        print(f"Note: only {len(test)} test examples; one mistake moves accuracy by {100/len(test):.0f} points.")


if __name__ == "__main__":
    main()
