import math
import re
from collections import defaultdict
from typing import Iterable, Optional


def extract_article_base_id(chunk_id: str) -> str:
    """article-25500_16 -> article-25500 | nurse-article-26821_22 -> nurse-article-26821"""
    return chunk_id.split("_")[0] if "_" in chunk_id else chunk_id


def select_diverse(
    reranked: list[dict],
    sub_queries: list[str],
    top_k: int,
    max_per_article: int,
    min_score: float,
) -> list[dict]:
    """
    اختيار الـ chunks بالتناوب (round-robin) بين الاستعلامات الفرعية (الجوانب)، بحيث كل جانب من السؤال
    (mechanism / contraindications / treatment ...) ياخد نصيبه، مع حد أقصى لعدد chunks من نفس المقال.
    reranked لازم تكون مرتبة تنازلياً بـ rerank_score، وكل عنصر فيه _matched_subquery.
    """
    buckets: dict[str, list[dict]] = {sq: [] for sq in sub_queries}
    for ch in reranked:
        if ch["rerank_score"] < min_score:
            continue
        buckets.setdefault(ch["_matched_subquery"], []).append(ch)

    queues = [q for q in buckets.values() if q]
    pos = [0] * len(queues)
    counts: dict[str, int] = defaultdict(int)
    selected: list[dict] = []

    while len(selected) < top_k:
        progressed = False
        for i, q in enumerate(queues):
            while pos[i] < len(q):
                ch = q[pos[i]]
                pos[i] += 1
                base = extract_article_base_id(ch["id"])
                if counts[base] < max_per_article:
                    counts[base] += 1
                    selected.append(ch)
                    progressed = True
                    break
            if len(selected) >= top_k:
                break
        if not progressed:
            break

    # الأفضل أولاً في الـ prompt
    selected.sort(key=lambda x: x["rerank_score"], reverse=True)
    return selected


# ---------------------------------------------------------------------------
# الكيان الطبي (دواء/مرض) في السؤال. بدل قايمة كلمات مكتوبة بإيدي، بنبني فهرس من أسماء المقالات في
# الداتا نفسها: الكلمة اللي بتظهر في عدد قليل من أسماء المقالات هي كلمة "تحدد موضوع"، والكلمة اللي
# بتظهر في كتير منها (acute, syndrome, disease...) عامة. كده الكود مش مربوط بأسئلة معيّنة وبيشتغل
# على أي كوربس بنفس الشكل.

# كلمات صياغة السؤال نفسها (مش موضوع طبي) ومش هتظهر كأسماء مقالات بشكل مفيد.
QUESTION_WORDS = {
    "what", "when", "where", "which", "with", "from", "between", "does", "have", "that", "this",
    "about", "into", "than", "their", "there", "these", "those", "should", "would", "could",
    "explain", "describe", "difference", "differ", "differs", "overview", "approach", "options",
    "published", "results", "result", "trial", "trials", "phase", "study", "studies", "year",
    "best", "common", "major", "usual", "typical",
}


def normalize_word(w: str) -> str:
    return w.lower().rstrip("s")


def article_name(title: str) -> str:
    """'Warfarin -- Mechanism of Action' -> 'Warfarin' (اسم المقال من غير اسم القسم)"""
    return title.split(" -- ")[0].strip()


def build_entity_index(chunks: Iterable[dict]) -> dict:
    """
    فهرس من الداتا: {"df": {كلمة: عدد المقالات اللي اسمها فيه الكلمة}, "n_articles": العدد الكلي}.
    بيتبني مرة واحدة وقت تشغيل الـ retriever.
    """
    seen: set[str] = set()
    df: dict[str, int] = defaultdict(int)
    for ch in chunks:
        base = extract_article_base_id(ch["id"])
        if base in seen:
            continue
        seen.add(base)
        for w in {normalize_word(x) for x in re.findall(r"[a-zA-Z]{4,}", article_name(ch.get("title", "")))}:
            df[w] += 1
    return {"df": dict(df), "n_articles": max(1, len(seen))}


def entity_keywords(text: str, entity_index: Optional[dict] = None, max_df_ratio: float = 0.01) -> set[str]:
    """
    كلمات السؤال اللي بتسمّي الكيان الطبي.
    - مع entity_index: الكلمة لازم تكون اسم مقال أو جزء من اسمه، ونادرة (df أقل من max_df_ratio من المقالات).
    - من غير entity_index (fallback): أي كلمة من 4 حروف فأكتر مش من كلمات صياغة السؤال.
    """
    words = {normalize_word(w) for w in re.findall(r"[a-zA-Z]{4,}", text)}
    words = {w for w in words if w not in QUESTION_WORDS}
    if entity_index is None:
        return words
    limit = max(1.0, entity_index["n_articles"] * max_df_ratio)
    df = entity_index["df"]
    return {w for w in words if 0 < df.get(w, 0) <= limit}


def apply_entity_penalty(
    pool: list[dict],
    penalty: float = 0.5,
    entity_index: Optional[dict] = None,
    max_df_ratio: float = 0.01,
) -> int:
    """
    لو كلمة كيان من الـ sub-query ظاهرة في عناوين chunks في الـ pool (يعني الكيان موجود فعلاً في الداتا)،
    فأي chunk مفيهاش أي كلمة كيان (لا في العنوان ولا في المحتوى) بيتخفض score بتاعها.
    مثال: السؤال عن metoprolol والـ pool فيه chunk لـ metoclopramide بس ممكن تشبهه في الـ embedding.
    لو الكيان مش ظاهر في أي عنوان مفيش عقوبة. يرجّع عدد الـ chunks اللي اتعاقبت.
    """
    titles = [ch.get("title", "").lower() for ch in pool]
    penalized = 0
    for ch in pool:
        kws = entity_keywords(ch["_matched_subquery"], entity_index, max_df_ratio)
        confirmed = {kw for kw in kws if any(kw in t for t in titles)}
        if not confirmed:
            continue
        haystack = (ch.get("title", "") + " " + ch.get("content", "")).lower()
        if not any(kw in haystack for kw in confirmed):
            ch["raw_rerank_score"] = ch["rerank_score"]
            ch["rerank_score"] = round(ch["rerank_score"] * penalty, 4)
            penalized += 1
    return penalized


def next_chunk_id(chunk_id: str) -> Optional[str]:
    """article-23182_26 -> article-23182_27"""
    base, sep, idx = chunk_id.rpartition("_")
    if not sep or not idx.isdigit():
        return None
    return f"{base}_{int(idx) + 1}"


def neighbor_candidates(
    selected: list[dict], id_map: dict[str, dict], per_subquery: int = 2
) -> list[dict]:
    """
    لأفضل chunks في كل sub-query، نجيب الـ chunk اللي بعدها في نفس المقال (لو موجودة وغير مختارة)،
    لأن القوائم الطويلة (أعراض، أدوية جانبية...) غالباً بتتكمل في اللي بعدها.
    """
    have = {c["id"] for c in selected}
    taken: dict[str, int] = defaultdict(int)
    out = []
    for ch in sorted(selected, key=lambda x: x["rerank_score"], reverse=True):
        sq = ch["_matched_subquery"]
        if taken[sq] >= per_subquery:
            continue
        nid = next_chunk_id(ch["id"])
        if nid and nid in id_map and nid not in have:
            nb = dict(id_map[nid])
            nb["_matched_subquery"] = sq
            nb["_is_neighbor_of"] = ch["id"]
            out.append(nb)
            have.add(nid)
            taken[sq] += 1
    return out


def assign_best_scores(
    items: list[dict],
    queries: list[str],
    flat_scores,
    sigmoid_fallback: bool = True,
    bucket_queries: Optional[Iterable[str]] = None,
) -> None:
    """
    flat_scores مرتبة (item0:q0, item0:q1, ..., item1:q0, ...).

    - rerank_score = أعلى score للـ chunk ضد *أي* استعلام (بما فيهم السؤال الكامل "anchor").
    - _matched_subquery = أنسب *جانب* (من bucket_queries فقط) للـ chunk، وده اللي بيتبني عليه التنويع
      بين الجوانب. لو bucket_queries مش متحددة، كل الاستعلامات بتتحسب.
    كده السؤال الكامل بيساعد في استرجاع وترتيب الـ chunks من غير ما "يبلع" حصة الجوانب الفرعية.
    """
    n = len(queries)
    allowed_set = set(bucket_queries) if bucket_queries is not None else None
    allowed = [j for j, q in enumerate(queries) if allowed_set is None or q in allowed_set]
    if not allowed:
        allowed = list(range(n))

    for i, ch in enumerate(items):
        vals = []
        for j in range(n):
            v = float(flat_scores[i * n + j])
            if sigmoid_fallback and (v < 0.0 or v > 1.0):
                v = 1.0 / (1.0 + math.exp(-v))
            vals.append(v)
        top = max(range(n), key=lambda j: vals[j])
        match = max(allowed, key=lambda j: vals[j])
        ch["rerank_score"] = round(vals[top], 4)
        ch["_matched_subquery"] = queries[match]


# أقسام غير سريرية في StatPearls بتزاحم أقسام العلاج/التقييم في الترتيب
NON_CLINICAL_SECTIONS = (
    "continuing education activity",
    "enhancing healthcare team outcomes",
    "deterrence and patient education",
    "coordination of care",
    "discharge planning",
)


def apply_section_penalty(items: list[dict], penalty: float = 0.85) -> int:
    """
    بيخفض score الـ chunks اللي عنوان قسمها غير سريري (تعليم مستمر، فريق الرعاية، تثقيف المريض...)،
    عشان أقسام Treatment / Evaluation ياخدوا مكانها في الـ top_k. ما بيشيلهاش، بيأخّرها في الترتيب بس.
    """
    n = 0
    for ch in items:
        title = ch.get("title", "").lower()
        if any(sec in title for sec in NON_CLINICAL_SECTIONS):
            ch.setdefault("raw_rerank_score", ch["rerank_score"])
            ch["rerank_score"] = round(ch["rerank_score"] * penalty, 4)
            n += 1
    return n