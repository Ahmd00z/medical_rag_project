import re
import time
from typing import Iterator, Optional

from src.config import Settings, get_settings
from src.generator import MedicalGenerator
from src.prompts import DECOMPOSE_SYSTEM_PROMPT, SPELLCHECK_SYSTEM_PROMPT
from src.retriever import HybridMedicalRetriever
from src.schemas import LatencyMetrics, RAGResponse, StreamEvent
from src.text_utils import ARABIC_RE


# مهم: شلنا "I " و"I'm" و"I am" من الـ regex، لأنها كانت بترفض أي sub-query سليمة بتبدأ بـ "I have ..."
_REFUSAL_LIKE = re.compile(
    r"^(i cannot\b|i can't\b|i can not\b|sorry\b|as an ai\b|unable to\b|cannot\b|please\b|here (is|are)\b)",
    re.IGNORECASE,
)
_LABEL_PREFIX = re.compile(r"^\s*(?:output|user)\s*:\s*", re.IGNORECASE)


def clean_sub_queries(raw_out: str, max_queries: int = 4) -> list[str]:
    """
    ينظّف مخرجات الـ decomposer ويرجّع [] لو المخرجات مش استعلامات بحثية سليمة
    (جملة رفض/شرح، عربي متبقي، جمل طويلة جداً) عشان الـ pipeline يرجع للسؤال الأصلي.
    """
    cleaned: list[str] = []
    for part in raw_out.replace("\n", "|").split("|"):
        sq = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", part).strip().strip('"').strip("'").strip()
        sq = _LABEL_PREFIX.sub("", sq).strip()  # بدل ما نرفض الكل لو فيه "Output:" في الأول
        if not sq:
            continue
        if _REFUSAL_LIKE.match(sq) or len(sq.split()) > 30 or ARABIC_RE.search(sq):
            return []
        if sq.lower() not in {c.lower() for c in cleaned}:
            cleaned.append(sq)
    return cleaned[:max_queries]


def _jaccard(a: str, b: str) -> float:
    wa = set(re.findall(r"\w+", a.lower()))
    wb = set(re.findall(r"\w+", b.lower()))
    return len(wa & wb) / max(1, len(wa | wb))


def split_anchor_and_aspects(
    original: str, queries: list[str], is_arabic: bool, max_aspects: int = 3
) -> tuple[Optional[str], list[str]]:
    """
    بيفصل مخرجات الـ decomposer لـ (anchor = السؤال الكامل بالإنجليزي، aspects = الجوانب).
    - إنجليزي: الـ anchor هو السؤال الأصلي نفسه (مضمون). أي query من الـ decomposer قريبة جداً منه
      (ترجمة/نسخة من السؤال الكامل) بتتشال من الجوانب، والباقي جوانب.
    - عربي: الـ anchor هو أول query لو شكلها ترجمة كاملة (5 كلمات على الأقل وأطول من أي جانب)،
      وإلا بنعتبر كل الـ queries جوانب من غير anchor.
    """
    if not queries:
        return None, [original]

    if is_arabic:
        first_is_full = (
            len(queries) >= 2
            and len(queries[0].split()) >= 5
            and all(len(queries[0].split()) >= len(q.split()) for q in queries[1:])
        )
        if first_is_full:
            anchor, aspects = queries[0], list(queries[1:])
        else:
            anchor, aspects = None, list(queries)
    else:
        anchor = original
        aspects = [q for q in queries if _jaccard(q, original) < 0.75]

    # لو الـ anchor نفسه واحد من الجوانب (أو مفيش جوانب)، منحتاجش anchor
    if anchor and anchor.lower() in {a.lower() for a in aspects}:
        aspects = [a for a in aspects if a.lower() != anchor.lower()]
    if not aspects:
        aspects = [anchor or original]
        anchor = None
    return anchor, aspects[:max_aspects]


class MedicalRAGPipeline:
    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        top_k: Optional[int] = None,
        top_k_max: Optional[int] = None,
        max_per_article: Optional[int] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = HybridMedicalRetriever(settings=self.settings)
        self.generator = MedicalGenerator(
            provider=provider, model_name=model_name, settings=self.settings
        )
        self.top_k = top_k if top_k is not None else self.settings.top_k
        self.top_k_max = top_k_max if top_k_max is not None else self.settings.top_k_max
        self.max_per_article = (
            max_per_article if max_per_article is not None else self.settings.max_per_article
        )
        # نفس السؤال = نفس الـ (anchor, aspects) دايماً أثناء تشغيل البرنامج
        self._sq_cache: dict[str, tuple[Optional[str], list[str]]] = {}
        self._spell_cache: dict[str, Optional[str]] = {}

    def _effective_top_k(self, n_aspects: int) -> int:
        """الأسئلة متعددة الجوانب ياخدوا chunks أكتر (10 لجانب واحد، +2 لكل جانب زيادة، بحد أقصى top_k_max)."""
        return min(self.top_k_max, self.top_k + 2 * max(0, n_aspects - 1))

    @staticmethod
    def _is_complex_or_non_english(query: str) -> bool:
        """تحديد هل السؤال عربي أو مركب ويحتاج تفكيك/ترجمة أم بسيط ومباشر"""
        # 1. وجود حروف عربية أو غير لاتينية
        if ARABIC_RE.search(query):
            return True

        q_lower = query.lower().strip()
        words = q_lower.split()

        # 2. مؤشرات الأسئلة المركبة أو المقارنات
        multi_aspect_patterns = (
            r"\bvs\.?\b",
            r"\bversus\b",
            r"\bdifference between\b",
            r"\bcompare\b",
            r"\breversal\b",
            r"\boverdose\b",
            r"\bcontraindication",
            r"\bside effects\b",
            r"\bcomplications\b",
            r"\bclassification\b",
            r"\bseverity\b",
            r"\bemergency treatment\b",
            r"\bmanagement\b",
            r"\btreatment\b",
            r"\bprotocol\b",
            r"\bdosing\b",
        )
        # لو فيه 'and' أو فاصلة مع وجود أكثر من جانب طبي، أو طول السؤال >= 12 كلمة
        has_conjunction = (" and " in q_lower) or ("," in q_lower)
        aspect_hits = sum(1 for pat in multi_aspect_patterns if re.search(pat, q_lower))

        if has_conjunction and (aspect_hits >= 1 or len(words) >= 6):
            return True
        if aspect_hits >= 2 or len(words) >= 13:
            return True

        return False

    def _prepare_queries(self, query: str) -> tuple[Optional[str], list[str]]:
        """
        بيرجّع (anchor, aspects):
        - anchor : السؤال الكامل بالإنجليزي (أو None لو السؤال بسيط). بيتستخدم لجمع وترتيب الـ chunks بس.
        - aspects: الجوانب (1 إلى 3). كل جانب ليه حصة في الـ chunks النهائية.
        الأسئلة الإنجليزية البسيطة بترجع فوراً بدون LLM. العربي والمركب بيتترجم ويتفكك في استدعاء واحد
        (temperature=0 + cache).
        """
        clean_q = query.strip()
        if not self._is_complex_or_non_english(clean_q):
            return None, [clean_q]

        if clean_q in self._sq_cache:
            anchor, aspects = self._sq_cache[clean_q]
            return anchor, list(aspects)

        try:
            raw_out, _ = self.generator._call_with_fallback(
                user_prompt=f"User: {clean_q}\nOutput:",
                system_prompt=DECOMPOSE_SYSTEM_PROMPT,
                max_output_tokens=300,
                temperature=0.0,
            )
            queries = clean_sub_queries(raw_out)
            if queries:
                anchor, aspects = split_anchor_and_aspects(
                    clean_q, queries, is_arabic=bool(ARABIC_RE.search(clean_q))
                )
                self._sq_cache[clean_q] = (anchor, list(aspects))
                return anchor, list(aspects)
            print(f"[Pipeline] Decomposer output rejected, using original query. Raw: {raw_out!r}")
        except Exception as e:
            print(f"[Pipeline] Query decomposition fallback to original query: {e}")

        return None, [clean_q]

    def _correct_spelling(self, query: str) -> Optional[str]:
        """تصحيح إملائي بالـ LLM. بيرجّع السؤال المصحّح، أو None لو مفيش تغيير أو حصل خطأ."""
        q = query.strip()
        if q in self._spell_cache:
            return self._spell_cache[q]
        fixed: Optional[str] = None
        try:
            raw, _ = self.generator._call_with_fallback(
                user_prompt=f"Question: {q}\nCorrected:",
                system_prompt=SPELLCHECK_SYSTEM_PROMPT,
                max_output_tokens=150,
                temperature=0.0,
            )
            cand = re.sub(
                r"^\s*(?:corrected|question)\s*:\s*", "", raw.strip().strip('"'), flags=re.IGNORECASE
            ).strip()
            if cand and "\n" not in cand and len(cand.split()) <= 40 and cand.lower() != q.lower():
                fixed = cand
        except Exception as e:
            print(f"[Pipeline] Spelling correction skipped: {e}")
        self._spell_cache[q] = fixed
        return fixed

    def _search(self, query: str, anchor: Optional[str], aspects: list[str]) -> dict:
        return self.retriever.search_multi_aspect(
            sub_queries=aspects,
            top_k=self._effective_top_k(len(aspects)),
            max_per_article=self.max_per_article,
            anchor_query=anchor,
            original_query=query,
        )

    def _retrieve(self, query: str) -> tuple[Optional[str], list[str], dict]:
        anchor, aspects = self._prepare_queries(query)
        retrieval_out = self._search(query, anchor, aspects)

        # فرصة تانية واحدة: لو الرفض بسبب low_score على سؤال إنجليزي، جرّب بعد تصحيح الإملاء.
        # (بيشتغل بس عند الرفض، فالأسئلة العادية مبتدفعش أي استدعاء زيادة)
        if retrieval_out.get("refuse_reason") == "low_score" and not ARABIC_RE.search(query):
            fixed = self._correct_spelling(query)
            if fixed:
                anchor, aspects = self._prepare_queries(fixed)
                retrieval_out = self._search(fixed, anchor, aspects)
                retrieval_out["corrected_query"] = fixed
        return anchor, aspects, retrieval_out

    def ask(self, query: str) -> RAGResponse:
        t0 = time.perf_counter()

        anchor, aspects, retrieval_out = self._retrieve(query)
        t_ret = time.perf_counter()

        gen_out = self.generator.generate(query, retrieval_out)
        t_end = time.perf_counter()

        retrieval_ms = round((t_ret - t0) * 1000, 1)
        generation_ms = round((t_end - t_ret) * 1000, 1)

        return RAGResponse(
            **gen_out,
            search_query_used=" | ".join(([anchor] if anchor else []) + aspects),
            anchor_query=anchor,
            sub_queries=aspects,
            refuse_reason=retrieval_out.get("refuse_reason"),
            corrected_query=retrieval_out.get("corrected_query"),
            latency_ms=LatencyMetrics(
                retrieval=retrieval_ms,
                generation=generation_ms,
                total=round(retrieval_ms + generation_ms, 1),
            ),
        )

    def ask_stream(self, query: str) -> Iterator[StreamEvent]:
        t0 = time.perf_counter()

        anchor, aspects, retrieval_out = self._retrieve(query)
        t_ret = time.perf_counter()
        retrieval_ms = round((t_ret - t0) * 1000, 1)

        for event in self.generator.generate_stream(query, retrieval_out):
            if event["type"] == "done":
                t_end = time.perf_counter()
                generation_ms = round((t_end - t_ret) * 1000, 1)
                event["search_query_used"] = " | ".join(([anchor] if anchor else []) + aspects)
                event["anchor_query"] = anchor
                event["sub_queries"] = aspects
                event["refuse_reason"] = retrieval_out.get("refuse_reason")
                event["corrected_query"] = retrieval_out.get("corrected_query")
                event["latency_ms"] = LatencyMetrics(
                    retrieval=retrieval_ms,
                    generation=generation_ms,
                    total=round(retrieval_ms + generation_ms, 1),
                )
            yield StreamEvent(**event)