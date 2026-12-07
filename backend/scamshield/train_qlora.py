"""QLoRA fine-tuning of Qwen2.5-7B-Instruct for scam classification.

Reads data/train.jsonl and data/val.jsonl (made by prepare_data.py),
builds prompts with the SAME builder the eval and demo use, and trains with loss on
the answer only (prompt-completion format).

Retrieved context is added to a fraction of the training examples (--rag-prob) so the
adapter works both with and without RAG; that keeps the eval ablation fair.

Quick pipeline check (a few steps only):
    python train_qlora.py --max-steps 5 --output artifacts/smoke_adapter
"""
import argparse
import json
import math
import random

from common import (
    ADAPTER_DIR, BASE_MODEL_ID, PROMPT_VERSION,
    build_messages, hardware_profile, load_jsonl, load_quantized_base,
    load_tokenizer, query_text, target_json,
)


def to_rows(records, retriever, rag_prob, k, rng):
    rows = []
    for rec in records:
        ctx = retriever.search(query_text(rec), k) if retriever and rng.random() < rag_prob else []
        rows.append({
            "prompt": build_messages(rec["turns"], ctx),
            "completion": [{"role": "assistant", "content": target_json(rec)}],
        })
    return rows


def drop_too_long(rows, tokenizer, max_len, name):
    """Remove rows whose prompt+answer exceed max_len instead of letting the
    trainer cut off the answer (which would train on a label-less example)."""
    kept = []
    for r in rows:
        text = tokenizer.apply_chat_template(r["prompt"] + r["completion"], tokenize=False)
        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n <= max_len:
            kept.append(r)
    if len(kept) < len(rows):
        print(f"  {name}: dropped {len(rows) - len(kept)}/{len(rows)} examples longer than {max_len} tokens")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl",
                    help="comma-separated, e.g. data/train.jsonl,data/gen/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--output", default=str(ADAPTER_DIR))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rag-prob", type=float, default=0.5,
                    help="fraction of training examples that get retrieved context (0 disables RAG)")
    ap.add_argument("--rag-k", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (for a quick test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    rng = random.Random(args.seed)
    def load_many(paths):  # comma-separated list of files
        return [r for p in paths.split(",") if p for r in load_jsonl(p)[0]]

    train_recs = load_many(args.train)
    val_recs = load_many(args.val) if args.val else []
    n_scam = sum(r["is_scam"] for r in train_recs)
    print(f"train: {len(train_recs)} ({n_scam} scam / {len(train_recs) - n_scam} legit) | val: {len(val_recs)}")

    retriever = None
    if args.rag_prob > 0:
        from common import Retriever
        retriever = Retriever()

    cfg = hardware_profile()
    tokenizer = load_tokenizer()

    train_rows = drop_too_long(to_rows(train_recs, retriever, args.rag_prob, args.rag_k, rng),
                               tokenizer, cfg["max_seq_len"], "train")
    val_rows = drop_too_long(to_rows(val_recs, retriever, args.rag_prob, args.rag_k, rng),
                             tokenizer, cfg["max_seq_len"], "val") if val_recs else []
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows) if val_rows else None

    model = load_quantized_base(cfg["dtype"])

    # LoRA is applied ONCE, by SFTTrainer via peft_config (it also prepares the
    # 4-bit model for k-bit training). Do not call get_peft_model yourself.
    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    use_bf16 = str(cfg["dtype"]) == "torch.bfloat16"
    # warmup as a step count: transformers 5 removed warmup_ratio
    steps_per_epoch = math.ceil(len(train_ds) / (cfg["batch_size"] * cfg["grad_accum"]))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(args.epochs * steps_per_epoch)
    warmup_steps = max(1, round(0.05 * total_steps))
    print(f"optimizer steps: {total_steps} ({steps_per_epoch}/epoch), warmup {warmup_steps}")
    sft_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        gradient_checkpointing=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        max_length=cfg["max_seq_len"],
        completion_only_loss=True,        # loss on the JSON answer only
        logging_steps=2,
        eval_strategy="epoch" if val_ds is not None else "no",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=val_ds is not None,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    print("Training ...")
    trainer.train()

    trainer.save_model(args.output)          # saves the LoRA adapter only
    tokenizer.save_pretrained(args.output)
    meta = {
        "base_model": BASE_MODEL_ID,
        "prompt_version": PROMPT_VERSION,
        "categories": sorted({r["category"] for r in train_recs}),
        "rag_prob": args.rag_prob,
        "rag_k": args.rag_k,
        "train_file": args.train,
        "n_train": len(train_rows),
        "lora_r": cfg["lora_r"],
        "max_seq_len": cfg["max_seq_len"],
    }
    with open(f"{args.output}/scamshield_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Adapter saved to {args.output}")


if __name__ == "__main__":
    main()
