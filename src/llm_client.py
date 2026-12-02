import random
import time
from typing import Iterator, Optional

from google import genai
from google.genai import types as gemini_types

from src.config import Settings, get_settings

_TRANSIENT_NAMES = {
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "RemoteProtocolError",
    "ReadError",
    "ServerDisconnectedError",
}


class GeminiLLMClient:
    """
    عميل Gemini موحد مع إعادة محاولة ذكية (Exponential Backoff) عند الضغط المؤقت 429/5xx،
    وانتقال فوري للموديلات البديلة في GEMINI_FALLBACKS عند انتهاء الكوتة اليومية.
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: Optional[float] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        active_provider = (provider or self.settings.llm_provider).strip().lower()
        if active_provider != "gemini":
            raise ValueError("Only provider='gemini' is supported.")

        api_key = self.settings.gemini_api_key.strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing in .env!")

        self.client = genai.Client(api_key=api_key)
        self.temperature = self.settings.llm_temperature if temperature is None else temperature
        self.max_attempts = self.settings.gemini_max_attempts
        self.default_max_tokens = self.settings.answer_max_tokens
        self.last_truncated = False

        if model_name:
            primary = model_name.strip().strip('"').strip("'").replace("models/", "", 1)
            chain = self.settings.gemini_model_chain
            self.models = [primary] + [m for m in chain if m != primary]
        else:
            self.models = self.settings.gemini_model_chain

    @staticmethod
    def is_daily_quota(e: Exception) -> bool:
        """كشف انتهاء الكوتة اليومية (PerDay) للانتقال للموديل البديل فوراً بدون انتظار."""
        msg = str(e)
        return "429" in msg and (
            "PerDay" in msg
            or "GenerateRequestsPerDay" in msg
            or "per day" in msg.lower()
        )

    @classmethod
    def is_transient(cls, e: Exception) -> bool:
        """ضغط/كوتة مؤقتة: 429 (غير اليومي) / 500 / 502 / 503 / 504 أو مشاكل شبكة."""
        if cls.is_daily_quota(e):
            return False
        code = getattr(e, "code", None) or getattr(e, "status_code", None)
        if code in (429, 500, 502, 503, 504):
            return True
        return type(e).__name__ in _TRANSIENT_NAMES or type(e).__name__ == "ServerError"

    @staticmethod
    def finish_is_max_tokens(obj) -> bool:
        try:
            return "MAX_TOKENS" in str(obj.candidates[0].finish_reason)
        except Exception:
            return False

    @staticmethod
    def backoff(attempt: int) -> float:
        """2s, 4s, 8s, 16s ... بحد أقصى 30s + jitter بسيط."""
        return min(30.0, 2.0 * (2 ** (attempt - 1))) + random.random()

    def _call_single(
        self, model: str, user_prompt: str, system_prompt: str, max_tokens: int, temp: float
    ) -> tuple[str, bool]:
        resp = self.client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=gemini_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temp,
                max_output_tokens=max_tokens,
            ),
        )
        return (resp.text or "").strip(), self.finish_is_max_tokens(resp)

    def generate_text(
        self,
        user_prompt: str,
        system_prompt: str,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> tuple[str, str]:
        tokens = max_output_tokens or self.default_max_tokens
        temp = self.temperature if temperature is None else temperature
        last_error: Optional[Exception] = None

        for model in self.models:
            for attempt in range(1, self.max_attempts + 1):
                try:
                    text, truncated = self._call_single(model, user_prompt, system_prompt, tokens, temp)
                    if not text:
                        raise ValueError(f"Empty response from gemini/{model}")
                    self.last_truncated = truncated
                    return text, f"gemini/{model}"
                except Exception as e:
                    last_error = e
                    if self.is_daily_quota(e):
                        print(f"[Generator] gemini/{model} daily quota exceeded; switching to next fallback model...")
                        break
                    retryable = self.is_transient(e) or isinstance(e, ValueError)
                    if retryable and attempt < self.max_attempts:
                        wait = self.backoff(attempt)
                        print(
                            f"[Generator] gemini/{model} attempt {attempt}/{self.max_attempts} failed "
                            f"({type(e).__name__}: {str(e)[:120]}); retrying in {wait:.1f}s..."
                        )
                        time.sleep(wait)
                        continue
                    print(f"[Generator] gemini/{model} failed: {type(e).__name__}: {str(e)[:200]}")
                    break

        raise last_error or RuntimeError("Gemini backend failed.")

    def stream_raw(
        self,
        user_prompt: str,
        system_prompt: str,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[tuple[str, bool, str]]:
        """يبث (text_chunk, is_truncated, model_used) مع دعم الـ retry والـ fallback قبل أول توكن."""
        tokens = max_output_tokens or self.default_max_tokens
        temp = self.temperature if temperature is None else temperature

        for model in self.models:
            for attempt in range(1, self.max_attempts + 1):
                emitted_any = False
                try:
                    stream = self.client.models.generate_content_stream(
                        model=model,
                        contents=user_prompt,
                        config=gemini_types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=temp,
                            max_output_tokens=tokens,
                        ),
                    )
                    for chunk in stream:
                        truncated = self.finish_is_max_tokens(chunk)
                        txt = chunk.text or ""
                        if txt:
                            emitted_any = True
                        if txt or truncated:
                            yield txt, truncated, f"gemini/{model}"
                    return
                except Exception as e:
                    if emitted_any:
                        raise
                    if self.is_daily_quota(e):
                        print(f"[Generator] gemini/{model} stream daily quota exceeded; switching to next fallback model...")
                        break
                    retryable = self.is_transient(e) or isinstance(e, ValueError)
                    if retryable and attempt < self.max_attempts:
                        wait = self.backoff(attempt)
                        print(
                            f"[Generator] gemini/{model} stream attempt {attempt}/{self.max_attempts} "
                            f"failed ({type(e).__name__}); retrying in {wait:.1f}s..."
                        )
                        time.sleep(wait)
                        continue
                    print(f"[Generator] gemini/{model} stream failed: {type(e).__name__}: {str(e)[:200]}")
                    break

        raise RuntimeError("Gemini streaming backend failed.")