"""اختبار منطق الكيان وبوابة الكيان المجهول. التشغيل: python -m tests.test_entity
الكوربس هنا نصوص تجريبية كتبتها أنا (مش StatPearls)."""
from tests import stubs
stubs.install()
from src.entity_gate import identifier_tokens, missing_identifiers, should_refuse
from src.retriever import HybridMedicalRetriever
from src.selection import apply_entity_penalty, build_entity_index, entity_keywords

# كوربس صغير: 200 مقال "عام" عشان df يبقى له معنى + مقالات الاختبار
CHUNKS = []
for i in range(200):
    CHUNKS.append({"id": f"article-{i}_0", "title": f"Acute Disease Number{i} -- Treatment", "content": "x"})
CHUNKS += [
    {"id": "article-900_0", "title": "Metoprolol -- Mechanism of Action", "content": "Metoprolol blocks beta-1 receptors."},
    {"id": "article-901_0", "title": "Metoclopramide -- Adverse Effects", "content": "Metoclopramide causes tardive dyskinesia."},
    {"id": "article-902_0", "title": "Clinical Trials -- Introduction", "content": "Phase 3 trials compare treatments in large groups."},
    {"id": "article-903_0", "title": "Major Depressive Disorder -- Evaluation", "content": "Evaluation follows DSM-5 criteria."},
]
INDEX = build_entity_index(CHUNKS)


def test_identifier_tokens():
    assert identifier_tokens("What were the Phase 3 results of drug XYZ-9981 published in 2026?") == ["XYZ-9981"]
    assert identifier_tokens("DSM-5 criteria and CURB-65 and vitamin B12") == ["DSM-5", "CURB-65", "B12"]
    assert identifier_tokens("How is DKA different from HHS?") == ["DKA", "HHS"]
    assert identifier_tokens("DKA", include_acronyms=False) == []
    assert identifier_tokens("treatment of hypertension in 2024") == []
    assert identifier_tokens("WHAT IS THE TREATMENT OF DKA") == []  # سؤال كله كابيتال
    print("OK  المعرّفات: XYZ-9981 / DSM-5 / CURB-65 / B12 / DKA، والسنة والجمل العادية لأ")


def test_gate_decisions():
    texts = ["Clinical Trials Phase 3 trials compare treatments."]
    assert should_refuse("results of XYZ-9981 phase 3", texts)[0]
    assert not should_refuse("results of XYZ-9981 phase 3", texts + ["xyz9981 was studied"])[0]   # مطابقة بدون -
    assert not should_refuse("results of xyz-9981", ["XYZ-9981 trial"])[0]                          # حروف صغيرة
    assert not should_refuse("what is hypertension", texts)[0]
    assert not should_refuse("DSM-5 criteria for depression", texts, has_known_entity=True)[0]
    assert should_refuse("DSM-5 criteria for depression", texts, has_known_entity=False)[0]
    ids, miss = missing_identifiers("DSM-5 and XYZ-1", ["dsm5 text"])
    assert ids == ["DSM-5", "XYZ-1"] and miss == ["XYZ-1"]
    print("OK  قرارات البوابة: رفض للمجهول، وتمرير للموجود (بأي كتابة)، وحماية الكيان المعروف")


def test_entity_keywords_data_driven():
    assert entity_keywords("XYZ-9981 Phase 3 trial results") == set()          # الجذر القديم للمشكلة: مفيش كلمات
    kws = entity_keywords("mechanism of metoprolol in acute disease", INDEX)
    assert "metoprolol" in kws and "acute" not in kws and "disease" not in kws and "mechanism" not in kws, kws
    assert entity_keywords("something about lupus", INDEX) == set()            # كلمة مش اسم مقال: مش كيان
    assert "metoprolol" in entity_keywords("metoprolol", None)                  # fallback من غير فهرس
    print("OK  كلمات الكيان بتتحدد من تكرارها في أسماء المقالات (acute/disease عامة، metoprolol كيان)")


def test_entity_penalty_metoprolol_vs_metoclopramide():
    q = "mechanism of metoprolol"
    pool = [
        {"id": "article-900_0", "title": "Metoprolol -- Mechanism of Action", "content": "Metoprolol blocks beta-1.",
         "rerank_score": 0.9, "_matched_subquery": q},
        {"id": "article-901_0", "title": "Metoclopramide -- Adverse Effects", "content": "causes dyskinesia",
         "rerank_score": 0.9, "_matched_subquery": q},
    ]
    n = apply_entity_penalty(pool, entity_index=INDEX)
    assert n == 1 and pool[0]["rerank_score"] == 0.9 and pool[1]["rerank_score"] == 0.45, pool
    print("OK  عقوبة الكيان الغلط شغالة بالفهرس (من غير أي اسم دواء مكتوب في الكود)")


def make_retriever(pool_hits, **kw):
    r = object.__new__(HybridMedicalRetriever)
    r.threshold, r.min_chunk_score, r.neighbor_min_score = 0.7, 0.6, 0.6
    r.entity_gate, r.entity_gate_strict = True, False
    r.entity_gate_strict = kw.get("strict", False)
    r.entity_index, r.id_map = INDEX, {}
    r._hybrid_search_single = lambda q, k=30: [dict(h, hybrid_score=0.5) for h in pool_hits]
    def fake_rerank(items, queries, bucket_queries=None):
        for it in items:
            it["rerank_score"] = 0.8
            it["_matched_subquery"] = queries[-1]
    r._rerank = fake_rerank
    return r


def test_retriever_refuses_fake_drug_even_with_high_score():
    r = make_retriever([CHUNKS[202]])  # Clinical Trials chunk، score 0.8 فوق الـ threshold
    q = "What were the Phase 3 results of drug XYZ-9981 published in 2026?"
    out = r.search_multi_aspect([q], original_query=q)
    assert out["status"] == "refuse" and out["refuse_reason"] == "unknown_identifier:XYZ-9981", out
    assert out["max_score"] == 0.8
    # نفس الـ pool من غير البوابة بيعدّي (ده كان السلوك القديم)
    r.entity_gate = False
    assert r.search_multi_aspect([q], original_query=q)["status"] == "pass"
    print("OK  XYZ-9981: score 0.8 فوق الـ threshold، والبوابة رفضت. من غيرها كان بيعدّي")


def test_retriever_passes_real_questions():
    r = make_retriever([CHUNKS[200]])
    q = "What is the mechanism of action of metoprolol?"
    assert r.search_multi_aspect([q], original_query=q)["status"] == "pass"
    r = make_retriever([CHUNKS[203]])
    q = "What are the DSM-5 criteria for major depressive disorder?"
    assert r.search_multi_aspect([q], original_query=q)["status"] == "pass"
    print("OK  أسئلة سليمة بتعدّي (واحد فيه DSM-5 موجود في الـ chunk)")


def test_known_entity_with_fake_id_and_strict_mode():
    chunk = CHUNKS[200]  # Metoprolol
    q = "Is XYZ-9981 better than metoprolol?"
    assert make_retriever([chunk]).search_multi_aspect([q], original_query=q)["status"] == "pass"       # الوضع الافتراضي
    out = make_retriever([chunk], strict=True).search_multi_aspect([q], original_query=q)
    assert out["status"] == "refuse"                                                                      # strict
    print("OK  كود وهمي جنب دواء حقيقي: الافتراضي بيعدّي، وstrict=True بيرفض (قرارك)")


def test_low_score_reason():
    r = make_retriever([CHUNKS[200]])
    r._rerank = lambda items, queries, bucket_queries=None: [it.update(rerank_score=0.3, _matched_subquery=queries[-1]) for it in items]
    out = r.search_multi_aspect(["metoprolol"], original_query="metoprolol")
    assert out["status"] == "refuse" and out["refuse_reason"] == "low_score"
    print("OK  رفض الـ threshold العادي ليه سبب low_score")


if __name__ == "__main__":
    test_identifier_tokens()
    test_gate_decisions()
    test_entity_keywords_data_driven()
    test_entity_penalty_metoprolol_vs_metoclopramide()
    test_retriever_refuses_fake_drug_even_with_high_score()
    test_retriever_passes_real_questions()
    test_known_entity_with_fake_id_and_strict_mode()
    test_low_score_reason()
    print("خلصت اختبارات الكيان")
