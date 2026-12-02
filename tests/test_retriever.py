import random
import time
import bm25s
import numpy as np
from src.retriever import MedicalHybridRetriever


def run_all_tests():
    ret = MedicalHybridRetriever(rerank_threshold=None)
    total_docs = len(ret.records)
    assert ret.faiss_index.ntotal == total_docs, "FAISS count mismatch!"
    valid_ids = {r["id"] for r in ret.records}

    # 1. اختبار إحصائي لـ 50 عينة عشوائية موزعة على كامل الـ 391,801 سجل (FAISS + BM25)
    rng = random.Random(42)
    sample_indices = sorted(rng.sample(range(total_docs), 50))
    texts_to_check = [
        f"Topic: {ret.records[i]['title']}\n{ret.records[i]['content']}"
        for i in sample_indices
    ]
    calc_vecs = ret.embed_model.encode(texts_to_check, normalize_embeddings=True, show_progress_bar=False)

    bm25_hits = 0
    for idx, v_calc in zip(sample_indices, calc_vecs):
        v_faiss = ret.faiss_index.reconstruct(idx)
        sim = float(np.dot(v_calc, v_faiss))
        assert sim > 0.9999, f"FAISS vector misalignment at index {idx}: sim={sim}"

        # التحقق من BM25 باستخدام مقتطف نصي من السجل
        snippet = ret.records[idx]["content"][:180]
        q_tok = bm25s.tokenize([snippet], stopwords="en", stemmer=ret.stemmer)
        top_ids, _ = ret.bm25.retrieve(q_tok, k=5)
        if idx in set(int(i) for i in top_ids[0]):
            bm25_hits += 1

    assert bm25_hits >= 48, f"BM25 alignment too low: {bm25_hits}/50"
    print(f"[PASS] Test 1: 50-sample distributed alignment verified (FAISS=50/50, BM25={bm25_hits}/50).")

    # 2. اختبار الالتزام الصارم بميزانية التوكنز (Strict Token Budget)
    token_limit = 750
    res_budget = ret.retrieve(
        "What is the pathophysiology and management of septic shock?",
        max_context_tokens=token_limit,
    )
    assert res_budget["context_tokens"] <= token_limit, (
        f"Token budget exceeded: {res_budget['context_tokens']} > {token_limit}"
    )

    # اختبار سقف ضيق جداً (10 tokens) للتأكد من عدم تجاوز الميزانية حتى للنتيجة الأولى
    res_tiny = ret.retrieve("What causes hypertension?", max_context_tokens=10)
    assert res_tiny["context_tokens"] <= 10 and len(res_tiny["results"]) == 0
    print(f"[PASS] Test 2: Strict Token Budget verified ({res_budget['context_tokens']} <= {token_limit}, tiny=0).")

    # 3. تقرير معايرة درجات الـ Reranker على 6 فئات من الأسئلة
    calibration_queries = [
        ("Direct Medical", "What are the symptoms and diagnostic criteria of diabetes mellitus?"),
        ("Drug Mechanism", "What is the mechanism of action and side effects of metformin?"),
        ("Medical Acronym", "What is the emergency management of STEMI and DKA?"),
        ("Multi-paragraph", "Compare the etiology, presentation, and treatment of Crohn disease versus ulcerative colitis."),
        ("Out-of-Domain", "How do you configure OSPF routing and VLAN trunking on a Cisco switch?"),
        ("Unanswerable/Novel", "What were the Phase 3 clinical trial results of drug XYZ-9981 published in 2026?"),
    ]

    print("\n--- Reranker Score Calibration Report ---")
    for category, q in calibration_queries:
        t0 = time.time()
        out = ret.retrieve(q)
        dt = (time.time() - t0) * 1000
        for item in out["results"]:
            assert item["id"] in valid_ids
        top_title = out["results"][0]["title"] if out["results"] else "NONE"
        print(
            f"[{category:18s}] max_score={out['max_score']:8.4f} | "
            f"chunks={len(out['results'])} | tokens={out['context_tokens']:4d} | "
            f"time={dt:6.1f}ms | top='{top_title}'"
        )


if __name__ == "__main__":
    run_all_tests() 