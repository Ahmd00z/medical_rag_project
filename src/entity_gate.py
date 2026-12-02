"""بوابة الكيان المجهول: لو السؤال فيه اسم/كود محدد (XYZ-9981) ومش موجود في أي chunk اترجّعت، نرفض.

الـ reranker بيدي score عالي لأي chunk قريبة في الموضوع (مثلاً "clinical trials")، فالـ threshold لوحده
مبيمسكش سؤال عن دواء مش موجود. البوابة دي بتفحص النص نفسه، من غير LLM.
"""
import re

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*")


def identifier_tokens(query: str, include_acronyms: bool = True) -> list[str]:
    """
    الكلمات اللي شكلها معرّف محدد:
    - حروف + أرقام (XYZ-9981, CURB-65, DSM-5, B12)
    - اختصار كله حروف كبيرة 3 حروف فأكتر (STEMI, DKA) لو include_acronyms
    السنين والأرقام لوحدها بتتجاهل. لو السؤال كله حروف كبيرة، الاختصارات بتتجاهل.
    """
    letters = [c for c in query if c.isalpha()]
    shouty = bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.6
    out = []
    for tok in _TOKEN.findall(query):
        has_letter = any(c.isalpha() for c in tok)
        has_digit = any(c.isdigit() for c in tok)
        if has_letter and has_digit:
            out.append(tok)
        elif include_acronyms and not shouty and tok.isalpha() and tok.isupper() and len(tok) >= 3:
            out.append(tok)
    return out


def _forms(token: str) -> set[str]:
    t = token.lower()
    return {t, re.sub(r"[-/]", "", t)}


def missing_identifiers(query: str, texts: list[str], include_acronyms: bool = True) -> tuple[list[str], list[str]]:
    """يرجّع (كل المعرّفات في السؤال، اللي منهم مش ظاهر في أي نص). المطابقة مش حساسة للحروف ولا للـ - و /."""
    ids = identifier_tokens(query, include_acronyms)
    if not ids:
        return [], []
    haystack = "\n".join(texts).lower()
    squashed = re.sub(r"[-/]", "", haystack)
    missing = [i for i in ids if not any((f in haystack or f in squashed) for f in _forms(i))]
    return ids, missing


def should_refuse(
    query: str,
    texts: list[str],
    has_known_entity: bool = False,
    include_acronyms: bool = True,
) -> tuple[bool, str]:
    """
    نرفض لو كل المعرّفات في السؤال مش موجودة في النصوص، ومفيش كيان معروف (اسم مقال) اتأكد في الـ pool.
    الشرط التاني بيمنع رفض غلط في أسئلة زي "DSM-5 criteria for depression" لو DSM-5 مش في الـ chunks.
    """
    ids, missing = missing_identifiers(query, texts, include_acronyms)
    if ids and len(missing) == len(ids) and not has_known_entity:
        return True, "unknown_identifier:" + ",".join(missing)
    return False, ""
