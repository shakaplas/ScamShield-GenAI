"""Local Gradio demo: fine-tuned Qwen2.5-7B (4-bit QLoRA) + bge-m3 retrieval.

Open http://localhost:7860 after it starts. It listens on 127.0.0.1 only;
pass --host 0.0.0.0 to expose it on your network.
"""
import argparse
import json

from common import (
    DEMO_ADAPTER, Retriever, build_messages, generate, hardware_profile,
    load_quantized_base, load_tokenizer, parse_output,
)


def to_turns(text):
    """One message per non-empty line."""
    return [line.strip() for line in text.splitlines() if line.strip()]

EXAMPLES = [
    ["Dear resident, your Alien Resident Certificate (ARC) has expired.\n"
     "Transfer a NT$9,000 penalty to the clearance account within 2 hours to avoid deportation."],
    ["您好，這裡是誠品網路書店。因系統後台設定錯誤，導致您的訂單誤設為分期扣款。請配合至最近的ATM依指示操作以取消自動扣款。"],
    ["玉山商業銀行提醒：您的信用卡於 14:22 完成跨國交易新台幣 2,800 元。若非您本人交易，請立即致電信用卡背面電話核對。"],
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(DEMO_ADAPTER))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--rag-k", type=int, default=0, help="passages to retrieve; 0 = none (better scam/legit accuracy in our tests)")
    args = ap.parse_args()

    import gradio as gr
    from peft import PeftModel

    print("Loading model, adapter and retrieval index ...")
    cfg = hardware_profile()
    tokenizer = load_tokenizer()
    model = PeftModel.from_pretrained(load_quantized_base(cfg["dtype"]), args.adapter)
    model.eval()
    retriever = Retriever() if args.rag_k > 0 else None

    def analyze(text):
        if not text or not text.strip():
            return "", "", ""
        turns = to_turns(text)
        ctx = retriever.search(" ".join(turns), args.rag_k) if retriever else []
        raw, latency = generate(model, tokenizer, build_messages(turns, ctx))
        parsed = parse_output(raw)
        if parsed is None:
            return "⚠️ The model did not return valid JSON. Raw output is shown.", raw, "\n\n---\n\n".join(ctx)
        label = "🚨 **SCAM**" if parsed["is_scam"] else "✅ **Looks legitimate**"
        lines = [f"{label} · risk {parsed.get('risk_score')}/100 · `{parsed.get('category')}` · {latency:.1f}s"]
        if parsed.get("psychological_tactics"):
            lines.append("**Tactics:** " + ", ".join(map(str, parsed["psychological_tactics"])))
        if parsed.get("cited_rule"):
            lines.append(f"**Rule:** {parsed['cited_rule']}")
        if parsed.get("safe_replies"):
            lines.append("**What you can say or do:**\n" + "\n".join(f"- {r}" for r in parsed["safe_replies"]))
        return "\n\n".join(lines), json.dumps(parsed, ensure_ascii=False, indent=2), "\n\n---\n\n".join(ctx)

    with gr.Blocks(title="ScamShield-GenAI") as demo:
        gr.Markdown("# 🛡️ ScamShield-GenAI\nLocal scam detection: Qwen2.5-7B (4-bit QLoRA) + BAAI/bge-m3 retrieval.")
        with gr.Row():
            with gr.Column():
                inp = gr.Textbox(lines=6, label="Message", placeholder="Paste an SMS, chat or call transcript. One message per line.")
                btn = gr.Button("Analyze", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                out_json = gr.Code(label="Model output", language="json")
                out_ctx = gr.Textbox(lines=6, label="Retrieved reference material")
        gr.Examples(examples=EXAMPLES, inputs=[inp])
        btn.click(analyze, inputs=[inp], outputs=[verdict, out_json, out_ctx])
        inp.submit(analyze, inputs=[inp], outputs=[verdict, out_json, out_ctx])

    demo.launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
