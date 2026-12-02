import os
import json
import glob
import torch
import faiss
import bm25s
import Stemmer
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "NeuML/pubmedbert-base-embeddings"
CHUNKS_DIR = "data/chunks"
FAISS_INDEX_PATH = "data/statpearls.faiss"
CHECKPOINT_NPY = os.path.expanduser("~/tmp_embeddings.npy")
BM25_DIR = "data/bm25_index"


def load_all_chunks(chunks_dir: str = CHUNKS_DIR) -> list[dict]:
    records = []
    for file_path in sorted(glob.glob(f"{chunks_dir}/*.jsonl")):
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    return records


def build_bm25_index(records: list[dict]):
    if os.path.exists(BM25_DIR):
        print(f"[BM25] Index already exists at {BM25_DIR}. Skipping...")
        return

    print(f"[BM25] Building sparse index for all {len(records)} chunks...")
    corpus_texts = [f"{r['title']}\n{r['content']}" for r in records]
    stemmer = Stemmer.Stemmer("english")
    corpus_tokens = bm25s.tokenize(corpus_texts, stopwords="en", stemmer=stemmer)

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    os.makedirs(BM25_DIR, exist_ok=True)
    retriever.save(BM25_DIR)
    print(f"[BM25] Saved successfully to {BM25_DIR}")


def build_faiss_index(records: list[dict]):
    if os.path.exists(FAISS_INDEX_PATH):
        print(f"[FAISS] Index already exists at {FAISS_INDEX_PATH}. Skipping...")
        return

    total = len(records)
    dim = 768  # أبعاد PubMedBERT
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    encode_batch = 64  # مثالي لكارت 4GB VRAM لمنع VRAM Spilling

    # تجهيز مصفوفة على قرص لينكس السريع لحفظ التقدم أولاً بأول
    if os.path.exists(CHECKPOINT_NPY):
        embeddings_mmap = np.load(CHECKPOINT_NPY, mmap_mode="r+")
        # معرفة آخر صف غير صفري تم حسابه
        non_zero_rows = np.where(np.any(embeddings_mmap != 0, axis=1))[0]
        start_idx = int(non_zero_rows[-1] + 1) if len(non_zero_rows) > 0 else 0
    else:
        embeddings_mmap = np.memmap(
            CHECKPOINT_NPY, dtype="float32", mode="w+", shape=(total, dim)
        )
        start_idx = 0

    print(f"[FAISS] Loading {EMBED_MODEL_NAME} on {device.upper()} (batch={encode_batch})...")
    model = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    if use_cuda:
        model.half()

    print(f"[FAISS] Encoding from {start_idx} to {total} chunks...")
    for i in tqdm(range(start_idx, total, encode_batch)):
        batch = records[i : i + encode_batch]
        texts = [f"Topic: {r['title']}\n{r['content']}" for r in batch]

        vecs = model.encode(
            texts,
            batch_size=encode_batch,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings_mmap[i : i + len(batch)] = vecs

        if i % (encode_batch * 200) == 0:
            embeddings_mmap.flush()

    embeddings_mmap.flush()

    print("[FAISS] Building IndexFlatIP and saving to disk...")
    # بما إن المتجهات Normalized، فالـ Inner Product (IP) هو نفسه Cosine Similarity بالظبط
    index = faiss.IndexFlatIP(dim)
    index.add(np.array(embeddings_mmap, dtype="float32"))

    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)

    # مسح الملف المؤقت من لينكس
    del embeddings_mmap
    if os.path.exists(CHECKPOINT_NPY):
        os.remove(CHECKPOINT_NPY)

    print(f"[FAISS] Done! Indexed {index.ntotal} vectors at {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    all_records = load_all_chunks()
    print(f"Loaded {len(all_records)} total chunks from {CHUNKS_DIR}")

    build_bm25_index(all_records)
    build_faiss_index(all_records)