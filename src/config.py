from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _clean_model(name: str) -> str:
    return name.strip().strip('"').strip("'").replace("models/", "", 1)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM Settings ---
    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    gemini_fallbacks: str = Field(default="")
    gemini_max_attempts: int = Field(default=5, ge=1)
    answer_max_tokens: int = Field(default=3000, ge=256)
    llm_temperature: float = Field(default=0.05, ge=0.0, le=2.0)

    # --- Data & Local Models ---
    data_dir: str = Field(default="data/statpearls")
    chunks_dir: str = Field(default="data/chunks")
    embed_model_name: str = Field(default="NeuML/pubmedbert-base-embeddings")
    rerank_model_name: str = Field(default="BAAI/bge-reranker-base")

    # --- Hybrid Retrieval & Safety Thresholds ---
    dense_weight: float = Field(default=0.7)
    sparse_weight: float = Field(default=0.3)
    dense_k: int = Field(default=30, ge=1)
    sparse_k: int = Field(default=20, ge=1)
    top_k: int = Field(default=10, ge=1)
    top_k_max: int = Field(default=14, ge=1)
    max_per_article: int = Field(default=10, ge=1)
    rerank_threshold: float = Field(default=0.7)
    min_chunk_score: float = Field(default=0.6)
    neighbor_min_score: float = Field(default=0.6)
    entity_gate: bool = Field(default=True)
    entity_gate_strict: bool = Field(default=False)

    @property
    def primary_model_clean(self) -> str:
        return _clean_model(self.gemini_model)

    @property
    def gemini_model_chain(self) -> list[str]:
        primary = self.primary_model_clean
        extras = [_clean_model(m) for m in self.gemini_fallbacks.split(",") if _clean_model(m)]
        return [primary] + [m for m in extras if m != primary]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()