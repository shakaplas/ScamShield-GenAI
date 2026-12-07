"""Build the FAISS retrieval index from data/rag_docs/**/*.md (and .txt).

Chunking is character-based and paragraph-aware, so it works for Chinese text
(which has no spaces; the old whitespace-word chunker put whole paragraphs in
one "word").
"""
import argparse
import json
from pathlib import Path

from common import EMBED_MODEL_ID, RAG_CHUNKS_PATH, RAG_DOCS_DIR, RAG_INDEX_PATH


def chunk_text(text, max_chars=500, overlap=100):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        # split very long paragraphs into windows
        pieces = [p[i:i + max_chars] for i in range(0, len(p), max_chars - overlap)] if len(p) > max_chars else [p]
        for piece in pieces:
            if cur and len(cur) + len(piece) + 2 > max_chars:
                chunks.append(cur)
                cur = cur[-overlap:] + "\n\n" + piece if overlap else piece
            else:
                cur = f"{cur}\n\n{piece}" if cur else piece
    if cur:
        chunks.append(cur)
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(RAG_DOCS_DIR))
    ap.add_argument("--chunk-chars", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=100)
    args = ap.parse_args()

    import faiss
    from sentence_transformers import SentenceTransformer

    docs_dir = Path(args.docs)
    paths = sorted(p for ext in ("*.md", "*.txt") for p in docs_dir.rglob(ext)
                   if not p.name.lower().startswith("readme"))
    if not paths:
        raise SystemExit(
            f"No .md/.txt files under {docs_dir}/. Put the anti-fraud reference documents "
            "there (165 scam patterns, regulations, advisories) before building the index."
        )

    chunks = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for j, c in enumerate(chunk_text(text, args.chunk_chars, args.overlap)):
            chunks.append({"source": str(path.relative_to(docs_dir)), "chunk": j, "text": c})
    print(f"[1/3] {len(paths)} documents -> {len(chunks)} chunks")

    print(f"[2/3] Embedding with {EMBED_MODEL_ID} on CPU ...")
    model = SentenceTransformer(EMBED_MODEL_ID, device="cpu")
    emb = model.encode([c["text"] for c in chunks], batch_size=16,
                       show_progress_bar=True, normalize_embeddings=True)

    print("[3/3] Writing index")
    index = faiss.IndexFlatIP(emb.shape[1])  # cosine similarity (vectors are normalized)
    index.add(emb)
    RAG_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(RAG_INDEX_PATH))
    RAG_CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Done: {RAG_INDEX_PATH}, {RAG_CHUNKS_PATH}")


if __name__ == "__main__":
    main()
