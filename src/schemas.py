from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class _DictCompatibleModel(BaseModel):
    """يسمح بالوصول للحقول كـ attribute (res.answer) أو كـ dict (res['answer']) للتوافق مع السكريبتات القديمة."""

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User clinical question in English or Arabic.")


class ChunkSummary(_DictCompatibleModel):
    id: str
    title: str
    rerank_score: Optional[float] = None
    content: Optional[str] = None  # مفيد لعرض نص المقطع داخل expander في Streamlit


class LatencyMetrics(_DictCompatibleModel):
    retrieval: float = 0.0
    generation: float = 0.0
    total: float = 0.0


class RAGResponse(_DictCompatibleModel):
    status: Literal["answered", "refused"]
    answer: str
    citations: list[ChunkSummary] = Field(default_factory=list)
    citation_warning: bool = False
    truncated: bool = False
    model_used: Optional[str] = None
    retrieved_count: int = 0
    retrieved: list[ChunkSummary] = Field(default_factory=list)
    max_rerank_score: float = 0.0
    search_query_used: str = ""
    anchor_query: Optional[str] = None
    sub_queries: list[str] = Field(default_factory=list)
    refuse_reason: Optional[str] = None
    corrected_query: Optional[str] = None
    latency_ms: LatencyMetrics = Field(default_factory=LatencyMetrics)


class StreamEvent(_DictCompatibleModel):
    type: Literal["token", "done"]
    text: str = ""
    # الحقول التالية تُملأ فقط عند type == "done" بنفس شكل الـ dict القديم تماماً
    status: Optional[Literal["answered", "refused"]] = None
    answer: Optional[str] = None
    citations: list[ChunkSummary] = Field(default_factory=list)
    citation_warning: bool = False
    truncated: bool = False
    model_used: Optional[str] = None
    retrieved_count: int = 0
    retrieved: list[ChunkSummary] = Field(default_factory=list)
    max_rerank_score: float = 0.0
    search_query_used: str = ""
    anchor_query: Optional[str] = None
    sub_queries: list[str] = Field(default_factory=list)
    refuse_reason: Optional[str] = None
    corrected_query: Optional[str] = None
    latency_ms: Optional[LatencyMetrics] = None