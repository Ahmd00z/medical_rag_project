import re

from src.prompts import (
    REFUSAL_MESSAGE,
    REFUSAL_MESSAGE_AR,
    SAFETY_NOTE_AR,
    SAFETY_NOTE_EN,
    SAFETY_NOTE_SHORT_AR,
    SAFETY_NOTE_SHORT_EN,
)

_PERSONAL_RE = re.compile(
    r"\b(i have|i've had|i've been|i am (?:having|suffering|feeling)|i'm (?:having|suffering|feeling)|"
    r"my (?:child|son|daughter|baby|mother|father|wife|husband)|should i take|what (?:pills|medicine|drug)s? should i)\b"
    r"|(أنا عندي|عندي|أعاني|اعاني|ابني|ابنتي|طفلي|أخذ|اخذ|أتناول)",
    re.IGNORECASE,
)

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

# حروف فارسية/أردية بتظهر أحياناً جوه إجابات العربي، بنحوّلها لشكلها العربي
_PERSIAN_FIX = str.maketrans(
    {
        "\u06cc": "\u064a",  # ی -> ي
        "\u06a9": "\u0643",  # ک -> ك
        "\u06c1": "\u0647",  # ہ -> ه
        "\u06be": "\u0647",  # ھ -> ه
        "\u06d5": "\u0647",  # ە -> ه
    }
)

# أي حروف من أبجديات تانية (عبري، سيريلي، تايلاندي، ياباني/صيني، كوري، ديفاناجاري) مش المفروض تظهر
FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0590-\u05FF\u0400-\u04FF\u0E00-\u0E7F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF\u0900-\u097F]"
)

_ANSWER_HEADER_RE = re.compile(r"^\s*#{0,6}\s*Clinical Answer\s*:?\s*\n+", re.IGNORECASE)


def is_arabic(text: str) -> bool:
    return bool(ARABIC_RE.search(text))


def normalize_text(text: str) -> str:
    return _ANSWER_HEADER_RE.sub("", text.translate(_PERSIAN_FIX), count=1)


def refusal_text(query: str) -> str:
    return REFUSAL_MESSAGE_AR if is_arabic(query) else REFUSAL_MESSAGE


def is_personal_query(query: str) -> bool:
    return bool(_PERSONAL_RE.search(query))


def safety_note(query: str) -> str:
    """تنبيه ثابت بيتضاف لكل إجابة طبية (مش للرفض). الأسئلة الشخصية بتاخد النسخة الأطول."""
    ar = is_arabic(query)
    if is_personal_query(query):
        return SAFETY_NOTE_AR if ar else SAFETY_NOTE_EN
    return SAFETY_NOTE_SHORT_AR if ar else SAFETY_NOTE_SHORT_EN