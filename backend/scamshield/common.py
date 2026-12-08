"""Shared pieces used by every ScamShield script.

Keeping the prompt, the record schema and the output parser in ONE place is what
guarantees that training, evaluation and the demo all see exactly the same format.

Record format = the team repo's format (shakaplas/ScamShield-GenAI, data/*.jsonl):
  language, category, is_scam, turns[list of str], risk_score (0-100),
  psychological_tactics[list], cited_rule (str), safe_replies[list]
prepare_data.py adds: id, hard_negative.

Heavy libraries (torch, transformers, faiss, ...) are imported lazily inside the
functions that need them, so prepare/validate scripts run without a GPU stack.
"""
import json
import re
from pathlib import Path

# --------------------------------------------------------------------------
# Paths and model ids
# --------------------------------------------------------------------------
BASE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
EMBED_MODEL_ID = "BAAI/bge-m3"

DATA_DIR = Path("data")
RAG_DOCS_DIR = DATA_DIR / "rag_docs"
ARTIFACTS = Path("artifacts")
ADAPTER_DIR = ARTIFACTS / "qwen25_7b_scamshield_qlora"
DEMO_ADAPTER = ARTIFACTS / "qwen25_7b_scamshield_qlora_v3"  # used by app_demo.py and live_call.py (see RESULTS.md)
RAG_INDEX_PATH = ARTIFACTS / "rag_index" / "taiwan_165.faiss"
RAG_CHUNKS_PATH = ARTIFACTS / "rag_index" / "chunks.json"

PROMPT_VERSION = "v3-copilot"

# Keep prompts bounded so the answer is never truncated away during training.
MAX_MESSAGE_CHARS = 1500
MAX_CONTEXT_CHARS = 1000

# Fixed category set (v3). The team's 8 come first. Tell the data teammate before changing it.
SCAM_CATEGORIES = [
    "Bank_OTP_Isolation", "Customs_Parcel_Phishing", "Ecommerce_ATM_Setup",
    "NHI_Hospital_Transfer", "NIA_ARC_Violation",
    "Account_Phishing", "Fake_Government_Subsidy", "Government_Impersonation",
    "Investment_Scam", "Job_Scam", "LINE_Friend_Hijack", "Romance_Scam",
    "Prize_Lottery_Scam", "Tech_Support_Scam", "Kidnapping_Ransom_Scam", "Other_Scam",
]
LEGIT_CATEGORIES = [
    "Legitimate_Bank_Alert", "Legitimate_University_ARC", "Legitimate_Convenience_Pickup",
    "Legitimate_Government_Notice", "Legitimate_Order_Shipping", "Legitimate_Service_Call",
    "Legitimate_Other",
]
CATEGORIES = SCAM_CATEGORIES + LEGIT_CATEGORIES

OUTPUT_KEYS = ["is_scam", "risk_score", "category", "psychological_tactics", "cited_rule", "safe_replies"]

SYSTEM_PROMPT = (
    "You are ScamShield, an anti-fraud copilot that protects international students in Taiwan. "
    "Read the conversation and decide whether it is a scam. "
    "Answer with ONE JSON object and nothing else, with exactly these keys in this order:\n"
    '  "is_scam": true or false\n'
    '  "risk_score": integer 0-100 (scams are high, legitimate messages are low)\n'
    '  "category": short Snake_Case name of the scam type, or Legitimate_<Type> if it is not a scam\n'
    '  "psychological_tactics": list of manipulation tactics used (empty list if none)\n'
    '  "cited_rule": the official 165 / bank / government rule that applies, in one sentence\n'
    '  "safe_replies": list of 2 short, safe things the user can reply or do\n'
    "Write cited_rule and safe_replies in the same language as the conversation. "
    "Real bank, university, delivery and booking notices are legitimate even when they mention money."
)


def format_conversation(turns):
    if isinstance(turns, str):
        turns = [turns]
    text = "\n".join(f"[{i}] {t.strip()}" for i, t in enumerate(turns, 1) if t and t.strip())
    return text[:MAX_MESSAGE_CHARS]


def build_messages(turns, context_chunks=None):
    """Chat messages for one example. Used by training, eval AND the demo.
    `turns` is a list of messages (or a single string from the demo)."""
    context = "\n---\n".join(c.strip() for c in (context_chunks or []) if c.strip())
    context = context[:MAX_CONTEXT_CHARS] if context else "(none)"
    user = (
        "Reference material from the anti-fraud knowledge base:\n"
        f"{context}\n\n"
        "Conversation to analyze (messages the user received):\n<<<\n"
        f"{format_conversation(turns)}\n>>>"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def target_json(rec: dict) -> str:
    """The exact answer the model is trained to produce for a record."""
    return json.dumps({k: rec[k] for k in OUTPUT_KEYS}, ensure_ascii=False)


def query_text(rec_or_turns):
    turns = rec_or_turns["turns"] if isinstance(rec_or_turns, dict) else rec_or_turns
    return " ".join(turns) if isinstance(turns, list) else str(turns)


_JSON_OBJ = re.compile(r"\{.*\}", re.S)


def parse_output(raw: str):
    """Return the parsed dict if the model produced a usable answer, else None.

    No keyword guessing: an invalid answer is reported as invalid, so it can't
    silently inflate scam recall.
    """
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    for candidate in [raw] + _JSON_OBJ.findall(raw):
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("is_scam"), bool):
            return data
    return None


def schema_complete(d) -> bool:
    return (
        isinstance(d, dict)
        and all(k in d for k in OUTPUT_KEYS)
        and isinstance(d["risk_score"], (int, float))
        and isinstance(d["psychological_tactics"], list)
        and isinstance(d["safe_replies"], list) and len(d["safe_replies"]) > 0
        and isinstance(d["cited_rule"], str)
    )


# --------------------------------------------------------------------------
# Data loading / validation
# --------------------------------------------------------------------------
def validate_record(rec, line_no=None, require_copilot=True):
    """require_copilot=False: test rows that only carry turns + is_scam (e.g. data/test_tw.jsonl)."""
    where = f"line {line_no}: " if line_no is not None else ""
    if not isinstance(rec, dict):
        return [f"{where}not a JSON object"]
    errors = []
    turns = rec.get("turns")
    if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
        errors.append(f"{where}'turns' must be a non-empty list of strings")
    if not isinstance(rec.get("is_scam"), bool):
        errors.append(f"{where}'is_scam' must be true/false (JSON boolean)")
    if not require_copilot:
        return errors
    if not isinstance(rec.get("category"), str) or not rec.get("category"):
        errors.append(f"{where}'category' must be a non-empty string")
    rs = rec.get("risk_score")
    if not isinstance(rs, (int, float)) or isinstance(rs, bool) or not 0 <= rs <= 100:
        errors.append(f"{where}'risk_score' must be a number 0-100")
    if not isinstance(rec.get("psychological_tactics"), list):
        errors.append(f"{where}'psychological_tactics' must be a list")
    if not isinstance(rec.get("cited_rule"), str):
        errors.append(f"{where}'cited_rule' must be a string")
    sr = rec.get("safe_replies")
    if not isinstance(sr, list) or not sr:
        errors.append(f"{where}'safe_replies' must be a non-empty list")
    return errors


def load_jsonl(path, strict=True, require_copilot=True):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run prepare_data.py first.")
    records, errors = [], []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"line {i}: invalid JSON ({e})")
                continue
            errs = validate_record(rec, i, require_copilot)
            errors.extend(errs)
            if not errs:
                rec.setdefault("id", f"{path.stem}-{i}")
                rec.setdefault("hard_negative", not rec["is_scam"])
                records.append(rec)
    if errors and strict:
        shown = "\n  ".join(errors[:20])
        more = f"\n  ... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"{path}: {len(errors)} invalid rows\n  {shown}{more}")
    return records, errors


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
class Retriever:
    def __init__(self, index_path=RAG_INDEX_PATH, chunks_path=RAG_CHUNKS_PATH, device="cpu"):
        import faiss
        from sentence_transformers import SentenceTransformer

        if not Path(index_path).exists():
            raise FileNotFoundError(f"{index_path} missing: run build_rag.py first")
        self.index = faiss.read_index(str(index_path))
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.embedder = SentenceTransformer(EMBED_MODEL_ID, device=device)

    def search(self, query: str, k: int = 2):
        emb = self.embedder.encode([query[:MAX_MESSAGE_CHARS]], normalize_embeddings=True)
        _, ids = self.index.search(emb, k)
        return [self.chunks[i]["text"] for i in ids[0] if 0 <= i < len(self.chunks)]


# --------------------------------------------------------------------------
# Model loading / generation
# --------------------------------------------------------------------------
def hardware_profile():
    import os
    # reduces fragmentation OOMs on small cards; must be set before CUDA starts
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No NVIDIA GPU detected. A CUDA device is required.")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1024**3
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    print(f"GPU: {props.name} | VRAM: {vram_gb:.1f} GB | compute dtype: {dtype}")
    if vram_gb < 11.5:  # 8 GB class cards
        prof = dict(lora_r=8, lora_alpha=16, batch_size=1, grad_accum=16, max_seq_len=768)
    else:  # 12 GB+ (e.g. RTX 4080 SUPER 16 GB)
        prof = dict(lora_r=16, lora_alpha=32, batch_size=2, grad_accum=8, max_seq_len=1280)
    prof["dtype"] = dtype
    return prof


def load_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_quantized_base(dtype):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    # Put the whole 4-bit model on GPU 0. device_map="auto" + max_memory lets
    # accelerate push layers to the CPU on 8 GB cards, and bitsandbytes 4-bit
    # layers can't run on the CPU -> crash ("Some modules are dispatched on the
    # CPU or the disk..."). A 7B model in 4-bit needs ~5.5 GB, so it fits on 8 GB.
    return AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb,
        device_map={"": 0},
        dtype=dtype,
    )


def generate(model, tokenizer, messages, max_new_tokens=400):
    """Greedy generation with the chat template. Returns (text, seconds)."""
    import time
    import torch

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch.cuda.synchronize()
    latency = time.perf_counter() - t0
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip(), latency
