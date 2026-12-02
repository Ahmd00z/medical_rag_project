import json
import math
import os
import pickle
import re
from typing import Optional

import faiss
import numpy as np
import Stemmer
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import Settings, get_settings
from src.entity_gate import should_refuse
from src.selection import (
    apply_entity_penalty,
    apply_section_penalty,
    assign_best_scores,
    build_entity_index,
    entity_keywords,
    neighbor_candidates,
    select_diverse,
)


class HybridMedicalRetriever:
    RRF_K = 60

    def __init__(
        self,
        data_dir: Optional[str] = None,
        embed_model_name: Optional[str] = None,
        rerank_model_name: Optional[str] = None,
        dense_weight: Optional[float] = None,
        sparse_weight: Optional[float] = None,
        threshold: Optional[float] = None,
        min_chunk_score: Optional[float] = None,
        neighbor_min_score: Optional[float] = None,
        dense_k: Optional[int] = None,
        sparse_k: Optional[int] = None,
        entity_gate: Optional[bool] = None,
        entity_gate_strict: Optional[bool] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        s = settings or get_settings()

        self.data_dir = data_dir if data_dir is not None else s.data_dir
        embed_model = embed_model_name if embed_model_name is not None else s.embed_model_name
        rerank_model = rerank_model_name if rerank_model_name is not None else s.rerank_model_name

        self.dense_weight = dense_weight if dense_weight is not None else s.dense_weight
        self.sparse_weight = sparse_weight if sparse_weight is not None else s.sparse_weight
        self.threshold = threshold if threshold is not None else s.rerank_threshold
        self.min_chunk_score = min_chunk_score if min_chunk_score is not None else s.min_chunk_score
        self.neighbor_min_score = neighbor_min_score if neighbor_min_score is not None else s.neighbor_min_score
        self.dense_k = dense_k if dense_k is not None else s.dense_k
        self.sparse_k = sparse_k if sparse_k is not None else s.sparse_k
        self.entity_gate = entity_gate if entity_gate is not None else s.entity_gate
        # strict: ارفض لأي معرّف مجهول حتى لو في السؤال كيان معروف (مثلاً "XYZ-9981 for hypertension")
        self.entity_gate_strict = entity_gate_strict if entity_gate_strict is not None else s.entity_gate_strict

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # لازم نفس الـ stemmer اللي اتبنى بيه فهرس BM25 في index.py
        self.stemmer = Stemmer.Stemmer("english")

        # 1. تحميل البيانات الوصفية (metadata.jsonl)
        meta_path = os.path.join(self.data_dir, "metadata.jsonl")
        print("[Retriever] Loading metadata.jsonl...")
        self.chunks: list[dict] = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        self.id_map: dict[str, dict] = {c["id"]: c for c in self.chunks}
        # فهرس كلمات أسماء المقالات (بيحدد إيه كلمة بتسمّي كيان طبي من الداتا نفسها)
        self.entity_index = build_entity_index(self.chunks)

        # 2. تحميل فهرس FAISS
        faiss_path = os.path.join(self.data_dir, "statpearls.faiss")
        print(f"[Retriever] Loading FAISS index from {faiss_path}...")
        self.faiss_index = faiss.read_index(faiss_path)

        # 3. تحميل فهرس BM25
        bm25_dir = os.path.join(self.data_dir, "bm25_index")
        print(f"[Retriever] Loading BM25 index from {bm25_dir}...")
        self.bm25 = self._load_bm25(bm25_dir)

        # 4. تحميل موديل التضمين (PubMedBERT)
        print(f"[Retriever] Loading Embedder ({embed_model}) on {self.device.upper()}...")
        self.embedder = SentenceTransformer(embed_model, device=self.device)

        # 5. تحميل موديل إعادة الترتيب (BGE-Reranker)
        print(f"[Retriever] Loading Reranker ({rerank_model}) on {self.device.upper()}...")
        self.reranker = CrossEncoder(rerank_model, device=self.device)

        print(
            f"[Retriever] Ready! ({len(self.chunks):,} chunks | "
            f"Weighted RRF {int(self.dense_weight*100)}/{int(self.sparse_weight*100)} | "
            f"dense_k={self.dense_k}, sparse_k={self.sparse_k})"
        )

    @staticmethod
    def _load_bm25(bm25_dir: str):
        """يدعم bm25s أو rank_bm25 pickle حسب طريقة بناء الفهرس عندك"""
        if os.path.isdir(bm25_dir):
            try:
                import bm25s
                return ("bm25s", bm25s.BM25.load(bm25_dir, load_corpus=False))
            except Exception:
                pkl_path = os.path.join(bm25_dir, "bm25.pkl")
                if os.path.exists(pkl_path):
                    with open(pkl_path, "rb") as f:
                        return ("rank_bm25", pickle.load(f))
        elif os.path.exists(bm25_dir):
            with open(bm25_dir, "rb") as f:
                return ("rank_bm25", pickle.load(f))
        raise FileNotFoundError(f"Could not load BM25 index from {bm25_dir}")

    def _search_dense(self, query: str, k: int) -> dict[int, float]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)
        scores, indices = self.faiss_index.search(q_emb, k)
        out = {}
        for idx, sc in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.chunks):
                out[int(idx)] = float(sc)
        return out

    def _search_sparse(self, query: str, k: int) -> dict[int, float]:
        backend, model = self.bm25
        if backend == "bm25s":
            import bm25s
            q_tokens = bm25s.tokenize(
                [query], stopwords="en", stemmer=self.stemmer, show_progress=False
            )
            results, scores = model.retrieve(q_tokens, k=k, show_progress=False)
            out = {}
            for idx, sc in zip(results[0], scores[0]):
                if 0 <= int(idx) < len(self.chunks) and float(sc) > 0:
                    out[int(idx)] = float(sc)
            return out
        else:
            tokens = re.findall(r"\w+", query.lower())
            all_scores = model.get_scores(tokens)
            top_indices = np.argsort(all_scores)[::-1][:k]
            return {int(idx): float(all_scores[idx]) for idx in top_indices if all_scores[idx] > 0}

    def _hybrid_search_single(self, query: str, k: int = 30) -> list[dict]:
        """
        Weighted RRF: أفضل dense_k (30) من FAISS + أفضل sparse_k (20) من BM25، بأوزان 0.7/0.3.
        الدرجة بتتقسم على أقصى قيمة ممكنة عشان تبقى على مقياس 0..1 (والـ title boost يفضل سليم).
        """
        dense_raw = self._search_dense(query, k=self.dense_k)
        sparse_raw = self._search_sparse(query, k=self.sparse_k)

        dense_rank = {
            i: r for r, i in enumerate(sorted(dense_raw, key=dense_raw.get, reverse=True), start=1)
        }
        sparse_rank = {
            i: r for r, i in enumerate(sorted(sparse_raw, key=sparse_raw.get, reverse=True), start=1)
        }

        max_possible = (self.dense_weight + self.sparse_weight) / (self.RRF_K + 1)
        hits = []
        for idx in set(dense_rank) | set(sparse_rank):
            rrf = 0.0
            if idx in dense_rank:
                rrf += self.dense_weight / (self.RRF_K + dense_rank[idx])
            if idx in sparse_rank:
                rrf += self.sparse_weight / (self.RRF_K + sparse_rank[idx])
            ch = dict(self.chunks[idx])
            ch["hybrid_score"] = rrf / max_possible
            hits.append(ch)

        hits.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return hits[:k]

    def _rerank(
        self,
        items: list[dict],
        queries: list[str],
        bucket_queries: Optional[list[str]] = None,
    ) -> None:
        """
        يحسب rerank_score لكل chunk ضد *كل* الاستعلامات وياخد الأعلى.
        و_matched_subquery بتتحدد من bucket_queries (الجوانب) بس، مش من السؤال الكامل.
        """
        if not items:
            return
        pairs = []
        for ch in items:
            doc = f"{ch['title']}: {ch['content']}"
            for q in queries:
                pairs.append([q, doc])
        scores = self.reranker.predict(pairs, show_progress_bar=False)
        assign_best_scores(items, queries, scores, bucket_queries=bucket_queries)

    def search_multi_aspect(
        self,
        sub_queries: list[str],
        top_k: int = 10,
        max_per_article: int = 10,
        candidates_per_query: int = 30,
        anchor_query: Optional[str] = None,
        original_query: Optional[str] = None,
    ) -> dict:
        """
        بحث متعدد الجوانب.

        sub_queries  : الجوانب (mechanism / diagnosis / treatment ...). كل جانب ليه حصة في النتيجة النهائية.
        anchor_query : السؤال الكامل (اختياري). بيتستخدم في جمع المرشحين وفي الـ rerank بس، عشان يلقط
                       الـ chunks اللي بتغطي أكتر من جانب (زي Severity Assessment لـ CURB-65)،
                       لكن مش بياخد حصة خاصة بيه في التنويع.
        original_query: نص سؤال المستخدم الأصلي، بيتفحص بوابة الكيان المجهول (XYZ-9981 مش موجود في النصوص).

        الخطوات: weighted RRF، title boost على كلمات الكيان، إعادة ترتيب، عقوبة للكيان الغلط،
        اختيار بالتناوب بين الجوانب، إضافة الـ chunk التالية لتكملة القوائم، وفي الآخر
        بنقص النتيجة لـ top_k بالظبط مع الحفاظ على التنوع بين الجوانب.
        """
        aspects = [q.strip() for q in sub_queries if q and q.strip()]
        if not aspects:
            return {"status": "refuse", "max_score": 0.0, "results": [], "aspects": []}

        all_queries = list(aspects)
        if anchor_query and anchor_query.strip():
            anchor = anchor_query.strip()
            if anchor.lower() not in {q.lower() for q in aspects}:
                all_queries.insert(0, anchor)

        quota_per_sq = min(candidates_per_query, max(15, math.ceil(45 / len(all_queries))))
        pooled_map: dict[str, dict] = {}

        # 1. جمع المرشحين لكل استعلام (الجوانب + السؤال الكامل)
        for sq in all_queries:
            keywords = entity_keywords(sq, self.entity_index)
            raw_hits = self._hybrid_search_single(sq, k=candidates_per_query)
            scored_hits = []
            for hit in raw_hits:
                title_lower = hit.get("title", "").lower()
                title_hits = sum(1 for kw in keywords if kw in title_lower)
                boost = min(0.2, title_hits * 0.08)
                item = dict(hit)
                item["_boosted_score"] = item.get("hybrid_score", 0.0) + boost
                item["_matched_subquery"] = sq
                scored_hits.append(item)

            scored_hits.sort(key=lambda x: x["_boosted_score"], reverse=True)
            for item in scored_hits[:quota_per_sq]:
                cid = item["id"]
                if cid not in pooled_map or item["_boosted_score"] > pooled_map[cid]["_boosted_score"]:
                    pooled_map[cid] = item

        pool = list(pooled_map.values())
        if not pool:
            return {"status": "refuse", "max_score": 0.0, "results": [], "aspects": aspects}

        # 2. إعادة الترتيب + عقوبة الكيان
        self._rerank(pool, all_queries, bucket_queries=aspects)
        apply_entity_penalty(pool, entity_index=self.entity_index)
        apply_section_penalty(pool)

        reranked = sorted(pool, key=lambda x: x["rerank_score"], reverse=True)
        max_score = reranked[0]["rerank_score"]

        # 3. بوابة الأمان (Refusal Gate)
        # 3a. كيان مجهول: اسم/كود في السؤال مش موجود في أي chunk (الـ score وحده بيعدّي الأسئلة القريبة في الموضوع)
        if self.entity_gate:
            query_text = original_query or anchor_query or " ".join(aspects)
            known = False
            if not self.entity_gate_strict:
                kws = entity_keywords(query_text, self.entity_index)
                titles = [ch.get("title", "").lower() for ch in pool]
                known = any(kw in t for kw in kws for t in titles)
            texts = [ch.get("title", "") + " " + ch.get("content", "") for ch in pool]
            refuse, reason = should_refuse(query_text, texts, has_known_entity=known)
            if refuse:
                return {
                    "status": "refuse",
                    "max_score": max_score,
                    "results": [],
                    "aspects": aspects,
                    "refuse_reason": reason,
                }
        # 3b. أعلى score أقل من الـ threshold
        if max_score < self.threshold:
            return {
                "status": "refuse",
                "max_score": max_score,
                "results": [],
                "aspects": aspects,
                "refuse_reason": "low_score",
            }

        # 4. اختيار بالتناوب بين الجوانب مع حد أقصى لعدد chunks من نفس المقال
        selected = select_diverse(
            reranked,
            sub_queries=aspects,
            top_k=top_k,
            max_per_article=max_per_article,
            min_score=self.min_chunk_score,
        )

        # 5. إضافة الـ chunk التالية (neighbors) بعد إعادة ترتيبها
        neighbors = neighbor_candidates(selected, self.id_map, per_subquery=2)
        self._rerank(neighbors, all_queries, bucket_queries=aspects)
        apply_section_penalty(neighbors)
        good_neighbors = [n for n in neighbors if n["rerank_score"] >= self.neighbor_min_score]

        # 6. النتيجة النهائية: بالظبط top_k من (المختارة + الـ neighbors) بالتناوب بين الجوانب
        combined = sorted(selected + good_neighbors, key=lambda x: x["rerank_score"], reverse=True)
        final = select_diverse(
            combined,
            sub_queries=aspects,
            top_k=top_k,
            max_per_article=max_per_article,
            min_score=self.min_chunk_score,
        )

        return {"status": "pass", "max_score": max_score, "results": final, "aspects": aspects}

    def search(self, query: str, top_k: int = 10) -> dict:
        """واجهة متوافقة مع الاستدعاءات السابقة"""
        return self.search_multi_aspect([query], top_k=top_k)