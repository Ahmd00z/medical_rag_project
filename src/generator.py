import re
from typing import Iterator, Optional

from src.config import Settings, get_settings
from src.llm_client import GeminiLLMClient
from src.prompts import (
    CITATION_RETRY_NOTE,
    CONCISE_RETRY_NOTE,
    INSUFFICIENT_PHRASE,
    MEDICAL_SYSTEM_PROMPT,
    SCRIPT_RETRY_NOTE,
)
from src.text_utils import (
    FOREIGN_SCRIPT_RE,
    is_arabic,
    normalize_text,
    refusal_text,
    safety_note,
)


class MedicalGenerator:
    """
    ينسق الـ Context الطبي، يستدعي GeminiLLMClient، ويتحقق من سلامة الاستشهادات (Citations)
    واللغة وإضافة تنبيهات الأمان الطبية.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = GeminiLLMClient(
            provider=provider,
            model_name=model_name,
            temperature=temperature,
            settings=self.settings,
        )

    @property
    def last_truncated(self) -> bool:
        return self.llm.last_truncated

    def _call_with_fallback(
        self,
        user_prompt: str,
        system_prompt: str = MEDICAL_SYSTEM_PROMPT,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> tuple[str, str]:
        """واجهة متوافقة لاستدعاء LLM مع الـ fallback من داخل pipeline.py."""
        return self.llm.generate_text(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

    # ------------------------------------------------------------------ prompt
    @staticmethod
    def _format_context(chunks: list[dict]) -> str:
        blocks = []
        for idx, ch in enumerate(chunks, start=1):
            blocks.append(
                f"--- Candidate Passage {idx} ---\n"
                f"ID: {ch['id']}\n"
                f"Topic: {ch['title']}\n"
                f"Content: {ch['content']}"
            )
        return "\n\n".join(blocks)

    def _build_user_prompt(
        self, query: str, chunks: list[dict], aspects: Optional[list[str]] = None
    ) -> str:
        formatted_context = self._format_context(chunks)
        lang_instruction = (
            "Respond strictly in clear clinical Arabic (include English medical terms in parentheses where helpful)."
            if is_arabic(query)
            else "Respond in clear clinical English."
        )
        aspects_line = ""
        if aspects and len(aspects) >= 2:
            aspects_line = (
                "- The question has several parts. Make sure each one is addressed whenever the passages "
                "support it: " + "; ".join(aspects) + ".\n"
            )
        return (
            f"### Retrieved StatPearls Passages:\n{formatted_context}\n\n"
            f"### User Question:\n{query}\n\n"
            f"### Instructions:\n"
            f"- {lang_instruction}\n"
            f"{aspects_line}"
            f"- Use only passages whose Topic is actually about the disease/drug asked, and ignore the rest. "
            f"- Answer ONLY the specific aspects asked in the question using passages whose Topic is actually about the disease/drug asked; omit unasked background, pharmacokinetics, or rare special-population details unless asked. If a minor sub-question is missing from the passages, answer what is supported first and briefly note what is missing at the end.\n"
            f"- Do not add any fact that is not in the passages.\n"
            f"- End with `Sources: [1_to_3_ids]` (IDs copied exactly and in full).\n\n"
            f"### Clinical Answer:"
        )

    # --------------------------------------------------------------- citations
    @staticmethod
    def _extract_used_citations(answer_text: str, retrieved_chunks: list[dict]) -> list[dict]:
        """
        يرجّع فقط الـ IDs اللي موجودة فعلاً في الـ chunks المسترجعة (مطابقة كاملة، بما فيها أي prefix
        زي nurse-). لا يوجد fallback وهمي.
        """
        chunk_map = {ch["id"]: ch for ch in retrieved_chunks}

        idx = answer_text.rfind("Sources:")
        search_text = answer_text[idx:] if idx != -1 else answer_text

        found = []
        for cid in chunk_map:
            m = re.search(r"(?<![\w-])" + re.escape(cid) + r"(?![\w])", search_text)
            if m:
                found.append((m.start(), cid))
        found.sort()

        return [
            {
                "id": cid,
                "title": chunk_map[cid]["title"],
                "rerank_score": chunk_map[cid].get("rerank_score"),
                "content": chunk_map[cid].get("content"),
            }
            for _, cid in found[:3]
        ]

    @staticmethod
    def _normalize_sources_line(answer_text: str, citations: list[dict]) -> str:
        """يستبدل سطر Sources في نهاية النص بأول 1–3 معرفات معتمدة فقط ليتطابق النص مع الـ citations."""
        if not citations:
            return answer_text
        clean_line = "Sources: [" + ", ".join(c["id"] for c in citations) + "]"
        idx = answer_text.rfind("Sources:")
        if idx != -1:
            return answer_text[:idx].rstrip() + "\n\n" + clean_line
        return answer_text.rstrip() + "\n\n" + clean_line

    # ---------------------------------------------------------------- generate
    @staticmethod
    def _retrieved_summary(chunks: list[dict]) -> list[dict]:
        return [
            {
                "id": c["id"],
                "title": c["title"],
                "rerank_score": c.get("rerank_score"),
                "content": c.get("content"),
            }
            for c in chunks
        ]

    @staticmethod
    def _refused(max_score: float, query: str = "") -> dict:
        return {
            "status": "refused",
            "answer": refusal_text(query),
            "citations": [],
            "model_used": None,
            "max_rerank_score": max_score,
        }

    def generate(self, query: str, retrieval_output: dict) -> dict:
        max_score = retrieval_output.get("max_score", 0.0)
        if retrieval_output.get("status") == "refuse" or not retrieval_output.get("results"):
            return self._refused(max_score, query)

        chunks = retrieval_output["results"]
        user_prompt = self._build_user_prompt(query, chunks, retrieval_output.get("aspects"))

        answer_text, used_model = self._call_with_fallback(user_prompt)
        answer_text = normalize_text(answer_text)
        truncated = self.last_truncated

        # لو الرد اتقطع: محاولة واحدة بطلب إجابة أقصر
        if truncated:
            retry_text, retry_model = self._call_with_fallback(user_prompt + CONCISE_RETRY_NOTE)
            answer_text, used_model, truncated = normalize_text(retry_text), retry_model, self.last_truncated

        # لو فيه حروف من أبجدية غريبة (عبري/سيريلي...): محاولة واحدة، وبعدها نمسحها
        if FOREIGN_SCRIPT_RE.search(answer_text):
            retry_text, retry_model = self._call_with_fallback(user_prompt + SCRIPT_RETRY_NOTE)
            retry_text = normalize_text(retry_text)
            if not FOREIGN_SCRIPT_RE.search(retry_text):
                answer_text, used_model, truncated = retry_text, retry_model, self.last_truncated
            else:
                answer_text = FOREIGN_SCRIPT_RE.sub("", answer_text)

        citations = self._extract_used_citations(answer_text, chunks)
        insufficient = INSUFFICIENT_PHRASE in answer_text.lower()

        # محاولة واحدة إضافية لو الموديل ما كتبش Sources صالحة
        if not citations and not insufficient:
            retry_text, retry_model = self._call_with_fallback(user_prompt + CITATION_RETRY_NOTE)
            retry_text = normalize_text(retry_text)
            retry_cites = self._extract_used_citations(retry_text, chunks)
            if retry_cites:
                answer_text, used_model, citations = retry_text, retry_model, retry_cites
                truncated = self.last_truncated
                insufficient = INSUFFICIENT_PHRASE in answer_text.lower()

        if insufficient:
            out = self._refused(max_score, query)
            out["model_used"] = used_model
            return out

        answer_text = self._normalize_sources_line(answer_text, citations)
        answer_text = f"{answer_text}\n\n{safety_note(query)}"

        return {
            "status": "answered",
            "answer": answer_text,
            "citations": citations,
            "citation_warning": not citations,
            "truncated": truncated,
            "model_used": used_model,
            "retrieved_count": len(chunks),
            "retrieved": self._retrieved_summary(chunks),
            "max_rerank_score": max_score,
        }

    def generate_stream(self, query: str, retrieval_output: dict) -> Iterator[dict]:
        max_score = retrieval_output.get("max_score", 0.0)
        if retrieval_output.get("status") == "refuse" or not retrieval_output.get("results"):
            yield {"type": "token", "text": refusal_text(query)}
            yield {"type": "done", **self._refused(max_score, query)}
            return

        chunks = retrieval_output["results"]
        user_prompt = self._build_user_prompt(query, chunks, retrieval_output.get("aspects"))

        collected: list[str] = []
        truncated = False
        used_model = ""

        for raw_txt, chunk_trunc, model_id in self.llm.stream_raw(user_prompt, MEDICAL_SYSTEM_PROMPT):
            used_model = model_id
            if chunk_trunc:
                truncated = True
            if raw_txt:
                text = normalize_text(raw_txt)
                collected.append(text)
                yield {"type": "token", "text": text}

        full_answer = "".join(collected).strip()
        if not full_answer:
            raise RuntimeError("Empty stream returned by Gemini.")

        citations = self._extract_used_citations(full_answer, chunks)
        insufficient = INSUFFICIENT_PHRASE in full_answer.lower()

        if insufficient:
            full_answer = refusal_text(query)
            citations = []
        else:
            note = "\n\n" + safety_note(query)
            full_answer = self._normalize_sources_line(full_answer, citations) + note
            yield {"type": "token", "text": note}

        yield {
            "type": "done",
            "status": "refused" if insufficient else "answered",
            "answer": full_answer,
            "citations": citations,
            "citation_warning": (not citations) and (not insufficient),
            "truncated": truncated,
            "model_used": used_model,
            "retrieved_count": len(chunks),
            "retrieved": self._retrieved_summary(chunks),
            "max_rerank_score": max_score,
        }