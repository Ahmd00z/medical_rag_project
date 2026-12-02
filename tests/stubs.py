"""Stubs للمكتبات التقيلة (torch/faiss/...) عشان نختبر منطق الـ retriever من غير موديلات ولا فهرس."""
import sys
import types


def install():
    for name in ["torch", "faiss", "Stemmer", "sentence_transformers", "dotenv", "google", "google.genai"]:
        if name not in sys.modules:
            m = types.ModuleType(name)
            sys.modules[name] = m
    sys.modules["sentence_transformers"].CrossEncoder = object
    sys.modules["sentence_transformers"].SentenceTransformer = object
    sys.modules["dotenv"].load_dotenv = lambda *a, **k: None
    sys.modules["google"].genai = sys.modules["google.genai"]
    sys.modules["google.genai"].types = types.ModuleType("google.genai.types")
    sys.modules["google.genai.types"] = sys.modules["google.genai"].types
    sys.modules["torch"].cuda = types.SimpleNamespace(is_available=lambda: False)
