import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from src.retriever import HybridMedicalRetriever
from src.selection import apply_entity_penalty, apply_section_penalty, entity_keywords


def _is_relevant_chunk(chunk: dict[str, Any], expected_topics: list[str]) -> bool:
    title = (chunk.get("title") or "").lower()
    return any(topic.lower() in title for topic in expected_topics)


def compute_retrieval_metrics(
    ranked_chunks: list[dict[str, Any]],
    expected_topics: list[str],
) -> dict[str, float]:
    """Computes Recall@5, Recall@10, MRR, and NDCG@5 based on expected topic matches."""
    if not expected_topics:
        return {"recall_5": 1.0, "recall_10": 1.0, "mrr": 1.0, "ndcg_5": 1.0}

    # Topic Recall@5 & Recall@10 (fraction of expected_topics found in top-K titles)
    top5_titles = " | ".join((c.get("title") or "").lower() for c in ranked_chunks[:5])
    top10_titles = " | ".join((c.get("title") or "").lower() for c in ranked_chunks[:10])

    recall_5 = sum(1 for t in expected_topics if t.lower() in top5_titles) / len(expected_topics)
    recall_10 = sum(1 for t in expected_topics if t.lower() in top10_titles) / len(expected_topics)

    # Reciprocal Rank (first relevant chunk position in top 10)
    rr = 0.0
    for rank, ch in enumerate(ranked_chunks[:10], start=1):
        if _is_relevant_chunk(ch, expected_topics):
            rr = 1.0 / rank
            break

    # NDCG@5 (binary relevance per rank)
    rels = [1.0 if _is_relevant_chunk(ch, expected_topics) else 0.0 for ch in ranked_chunks[:5]]
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(rels))
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(ideal_rels))
    ndcg_5 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall_5": recall_5,
        "recall_10": recall_10,
        "mrr": rr,
        "ndcg_5": ndcg_5,
    }


def run_ablation(dataset_path: Path, output_dir: Path) -> None:
    with dataset_path.open("r", encoding="utf-8") as f:
        all_questions: list[dict[str, Any]] = json.load(f)

    # Filter English answerable queries with explicit expected_topics (Q01-Q25, Q31-Q35)
    eval_queries = [
        q
        for q in all_questions
        if q.get("expected") == "answer"
        and q.get("expected_topics")
        and q.get("category") not in ("arabic_clinical", "typo_robustness")
    ]

    print(f"Initializing HybridMedicalRetriever for Ablation Study ({len(eval_queries)} queries)...")
    retriever = HybridMedicalRetriever()

    configs = [
        "1. Sparse Only (BM25)",
        "2. Dense Only (PubMedBERT)",
        "3. Hybrid RRF (70/30)",
        "4. Full Stack (Hybrid + Title Boost + BGE-Reranker)",
    ]

    agg: dict[str, dict[str, list[float]]] = {
        cfg: {"recall_5": [], "recall_10": [], "mrr": [], "ndcg_5": [], "latency_ms": []}
        for cfg in configs
    }

    for idx, item in enumerate(eval_queries, start=1):
        query = item["question"]
        topics = item["expected_topics"]

        # --- 1. Sparse Only (BM25) ---
        t0 = time.perf_counter()
        sparse_raw = retriever._search_sparse(query, k=10)
        sparse_sorted = sorted(sparse_raw.items(), key=lambda x: x[1], reverse=True)
        sparse_chunks = [retriever.chunks[i] for i, _ in sparse_sorted]
        lat_sparse = (time.perf_counter() - t0) * 1000.0
        m1 = compute_retrieval_metrics(sparse_chunks, topics)
        for k_m, v in m1.items():
            agg["1. Sparse Only (BM25)"][k_m].append(v)
        agg["1. Sparse Only (BM25)"]["latency_ms"].append(lat_sparse)

        # --- 2. Dense Only (PubMedBERT) ---
        t0 = time.perf_counter()
        dense_raw = retriever._search_dense(query, k=10)
        dense_sorted = sorted(dense_raw.items(), key=lambda x: x[1], reverse=True)
        dense_chunks = [retriever.chunks[i] for i, _ in dense_sorted]
        lat_dense = (time.perf_counter() - t0) * 1000.0
        m2 = compute_retrieval_metrics(dense_chunks, topics)
        for k_m, v in m2.items():
            agg["2. Dense Only (PubMedBERT)"][k_m].append(v)
        agg["2. Dense Only (PubMedBERT)"]["latency_ms"].append(lat_dense)

        # --- 3. Hybrid RRF (70/30) ---
        t0 = time.perf_counter()
        hybrid_chunks = retriever._hybrid_search_single(query, k=10)
        lat_hybrid = (time.perf_counter() - t0) * 1000.0
        m3 = compute_retrieval_metrics(hybrid_chunks, topics)
        for k_m, v in m3.items():
            agg["3. Hybrid RRF (70/30)"][k_m].append(v)
        agg["3. Hybrid RRF (70/30)"]["latency_ms"].append(lat_hybrid)

        # --- 4. Full Stack (Hybrid + Title Boost + BGE-Reranker) ---
        t0 = time.perf_counter()
        candidates = retriever._hybrid_search_single(query, k=30)
        kws = entity_keywords(query, retriever.entity_index)
        for ch in candidates:
            t_low = ch.get("title", "").lower()
            boost = min(0.2, sum(1 for kw in kws if kw in t_low) * 0.08)
            ch["_boosted_score"] = ch.get("hybrid_score", 0.0) + boost
        candidates.sort(key=lambda x: x["_boosted_score"], reverse=True)
        pool = candidates[:25]
        retriever._rerank(pool, [query], bucket_queries=[query])
        apply_entity_penalty(pool, entity_index=retriever.entity_index)
        apply_section_penalty(pool)
        reranked_chunks = sorted(pool, key=lambda x: x["rerank_score"], reverse=True)[:10]
        lat_full = (time.perf_counter() - t0) * 1000.0
        m4 = compute_retrieval_metrics(reranked_chunks, topics)
        for k_m, v in m4.items():
            agg["4. Full Stack (Hybrid + Title Boost + BGE-Reranker)"][k_m].append(v)
        agg["4. Full Stack (Hybrid + Title Boost + BGE-Reranker)"]["latency_ms"].append(lat_full)

        if idx % 5 == 0 or idx == len(eval_queries):
            print(f"[{idx}/{len(eval_queries)}] Processed {item['id']}...")

    output_dir.mkdir(parents=True, exist_ok=True)
    ablation_json_path = output_dir / "ablation_results.json"
    ablation_md_path = output_dir / "ablation_report.md"

    summary_rows = []
    md_lines = [
        "# Retrieval Architecture Ablation Study (StatPearls 391K Chunks)",
        "",
        f"**Evaluated Queries:** {len(eval_queries)} English Clinical Queries | **Hardware:** `{retriever.device.upper()}`",
        "",
        "| Retrieval Configuration | Topic Recall@5 | Topic Recall@10 | MRR@10 | NDCG@5 | Avg Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cfg in configs:
        r5 = statistics.mean(agg[cfg]["recall_5"]) * 100
        r10 = statistics.mean(agg[cfg]["recall_10"]) * 100
        mrr = statistics.mean(agg[cfg]["mrr"])
        ndcg = statistics.mean(agg[cfg]["ndcg_5"])
        lat = statistics.mean(agg[cfg]["latency_ms"])

        summary_rows.append(
            {
                "configuration": cfg,
                "recall_at_5_pct": round(r5, 2),
                "recall_at_10_pct": round(r10, 2),
                "mrr_at_10": round(mrr, 4),
                "ndcg_at_5": round(ndcg, 4),
                "avg_latency_ms": round(lat, 1),
            }
        )
        md_lines.append(
            f"| **{cfg}** | {r5:.1f}% | {r10:.1f}% | {mrr:.4f} | {ndcg:.4f} | {lat:.1f} ms |"
        )

    with ablation_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    with ablation_md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 72)
    print("\n".join(md_lines[4:]))
    print("=" * 72)
    print(f"Saved JSON:   {ablation_json_path}")
    print(f"Saved Report: {ablation_md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Retrieval Ablation Study (Sparse vs Dense vs Hybrid vs Reranker)")
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/questions_50.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args()

    run_ablation(dataset_path=args.dataset, output_dir=args.output_dir)