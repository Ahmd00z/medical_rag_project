import html
import re
from typing import Any

import streamlit as st

from src.config import get_settings
from src.pipeline import MedicalRAGPipeline
from src.text_utils import is_arabic


# ---------------------------------------------------------------------------
# 1. Page configuration + theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="StatPearls Clinical AI Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ملاحظة: الألوان هنا ثابتة (فاتحة) عن قصد. لو المتصفح على الوضع الداكن، ستريمليت كان بيخلي الخط فاتح
# جوه كروت بيضا فالكلام مكانش بيبان. ملف .streamlit/config.toml بيثبّت الثيم الفاتح كمان.
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --navy-900: #0B1F3A;
    --navy-800: #112D52;
    --blue-accent: #1D63B8;
    --teal-accent: #0D9488;
    --bg-canvas: #F4F7FB;
    --card-bg: #FFFFFF;
    --border-subtle: #DCE5F2;
    --text-primary: #0F172A;
    --text-body: #1E293B;
    --text-muted: #475569;
}

html, body, [class*="css"] { font-family: 'Inter', 'Cairo', sans-serif; }

/* ---- Canvas: عمود قراءة مريح بدل الشاشة كلها ---- */
[data-testid="stAppViewContainer"] { background-color: var(--bg-canvas); color: var(--text-primary); }
[data-testid="stMain"] .block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 920px;
    padding: 4.5rem 1rem 7rem 1rem !important;
}
[data-testid="stHeader"] { background: rgba(244, 247, 251, 0.85); backdrop-filter: blur(8px); }
/* خانة السؤال بنفس عرض عمود القراءة */
[data-testid="stChatInput"] { max-width: 888px; margin-left: auto; margin-right: auto; }

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07172E 0%, #0D2546 65%, #112E56 100%);
    border-right: 1px solid #1E3A63;
}
[data-testid="stSidebar"] * { color: #F1F5F9 !important; }
[data-testid="stSidebar"] hr { border-color: rgba(255, 255, 255, 0.14) !important; }
[data-testid="stSidebar"] .stButton > button {
    background-color: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease;
    text-align: left !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #1D63B8 !important;
    border-color: #60A5FA !important;
}
.sidebar-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.7rem;
}
.sidebar-card-label {
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em;
    color: #93C5FD !important; font-weight: 700; margin-bottom: 0.2rem;
}
.sidebar-card-val { font-size: 0.9rem; font-weight: 600; color: #FFFFFF !important; }

/* ---- Hero: مضغوط عشان الإجابة تاخد المساحة ---- */
.hero-banner {
    background: linear-gradient(125deg, #081A33 0%, #0F2E59 55%, #184A8C 100%);
    border-radius: 16px;
    padding: 1.2rem 1.6rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 8px 24px rgba(11, 31, 58, 0.14);
}
.hero-badge {
    display: inline-block;
    background: rgba(13, 148, 136, 0.24);
    border: 1px solid rgba(45, 212, 191, 0.45);
    color: #99F6E4;
    font-size: 0.72rem; font-weight: 600;
    padding: 0.18rem 0.65rem; border-radius: 999px;
    letter-spacing: 0.04em; margin-bottom: 0.45rem;
}
.hero-banner h1.hero-title {
    font-size: 1.45rem !important; line-height: 1.3 !important; font-weight: 700;
    margin: 0 !important; padding: 0 !important; color: #FFFFFF !important; letter-spacing: -0.01em;
}
.hero-subtitle { font-size: 0.9rem; color: #CBD5E1 !important; margin: 0.3rem 0 0 0; line-height: 1.5; }

/* ---- Chat messages ---- */
[data-testid="stChatMessage"] {
    background-color: var(--card-bg);
    color: var(--text-body);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] { color: var(--text-body); }

/* سؤال المستخدم */
.user-q { font-size: 1.08rem; font-weight: 600; color: var(--navy-900); line-height: 1.7; }

/* ---- نص الإجابة: حجم مريح وتباعد واضح ---- */
.answer-wrap { font-size: 1.04rem; color: var(--text-body); }
.rtl-block { direction: rtl; text-align: right; font-family: 'Cairo', 'Inter', sans-serif; line-height: 2.0; }
.ltr-block { direction: ltr; text-align: left; line-height: 1.8; }
.answer-wrap p { margin: 0 0 0.95rem 0; }
.answer-wrap ul, .answer-wrap ol { margin: 0.2rem 0 1rem 0; padding-inline-start: 1.5rem; }
.answer-wrap li { margin-bottom: 0.5rem; padding-inline-start: 0.2rem; }
.answer-wrap li::marker { color: var(--blue-accent); }
.answer-wrap strong { color: var(--navy-900); font-weight: 700; }
.answer-wrap h1, .answer-wrap h2, .answer-wrap h3, .answer-wrap h4 {
    color: var(--navy-900); margin: 1.1rem 0 0.5rem 0; font-size: 1.1rem; font-weight: 700;
}
.answer-wrap > *:last-child { margin-bottom: 0; }

/* ---- Sources chips ---- */
.sources-row {
    display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem;
    margin-top: 1.1rem; padding-top: 0.9rem; border-top: 1px dashed #CBD5E1;
}
.sources-label { font-size: 0.78rem; font-weight: 700; color: var(--text-muted); letter-spacing: 0.04em; text-transform: uppercase; }
.src-chip {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.78rem; background: #EEF3FA; color: #1E3A8A;
    border: 1px solid #C7D7EE; padding: 0.15rem 0.55rem; border-radius: 6px;
}

/* ---- Refusal ---- */
.refusal-box {
    background: #FFF7ED; border: 1px solid #FED7AA; border-left: 4px solid #F97316;
    border-radius: 12px; padding: 1rem 1.2rem; color: #7C2D12; font-size: 1.02rem; line-height: 1.8;
}
.refusal-box .why { margin-top: 0.5rem; font-size: 0.88rem; color: #9A3412; }
.refusal-box code { background: #FFEDD5; color: #9A3412; padding: 0.05rem 0.4rem; border-radius: 5px; }
.rtl-box { direction: rtl; text-align: right; font-family: 'Cairo', 'Inter', sans-serif; }

/* ---- Meta pills ---- */
.meta-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 1rem; }
.pill {
    display: inline-flex; align-items: center; gap: 0.3rem;
    font-size: 0.74rem; font-weight: 600; padding: 0.2rem 0.6rem; border-radius: 999px;
}
.pill-pass { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.pill-refuse { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
.pill-navy { background: #EFF6FF; color: #1E3A8A; border: 1px solid #BFDBFE; }
.pill-slate { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }

/* ---- Disclaimer ---- */
.disclaimer-box {
    background: #F0F6FF; border: 1px solid #BFDBFE; border-left: 4px solid #1D63B8;
    border-radius: 10px; padding: 0.7rem 1rem; font-size: 0.88rem; line-height: 1.7;
    color: #1E3A8A; margin-top: 1rem;
}

/* ---- Evidence expander ---- */
[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid var(--border-subtle); border-radius: 12px; margin-top: 0.8rem; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--navy-900) !important; font-weight: 600; }
[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] [data-testid="stCaptionContainer"] { color: var(--text-body); }
.cite-card {
    background: #F8FAFC; border-left: 4px solid #0B1F3A; border: 1px solid #E2E8F0; border-left-width: 4px;
    border-radius: 10px; padding: 0.85rem 1rem; margin-bottom: 0.7rem; direction: ltr; text-align: left;
}
.cite-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.4rem; gap: 0.6rem; }
.cite-title { font-weight: 700; font-size: 0.9rem; color: #0B1F3A; line-height: 1.4; }
.cite-meta { display: flex; gap: 0.4rem; align-items: center; flex-shrink: 0; }
.cite-id { font-family: monospace; font-size: 0.74rem; background: #E2E8F0; color: #1E293B; padding: 0.12rem 0.45rem; border-radius: 5px; }
.cite-score { font-size: 0.75rem; font-weight: 700; color: #0D9488; }
.cite-snippet { font-size: 0.88rem; color: #334155; line-height: 1.65; margin: 0; }

/* ---- Welcome cards ---- */
.welcome-card {
    background: #FFFFFF; border: 1px solid #DCE5F2; border-radius: 14px;
    padding: 1.1rem 1.25rem; box-shadow: 0 4px 12px rgba(11, 31, 58, 0.04); min-height: 150px;
}
.welcome-card h4 { color: #0B1F3A; margin: 0 0 0.4rem 0; font-size: 0.98rem; }
.welcome-card p { color: #475569; font-size: 0.85rem; margin: 0; line-height: 1.55; }

@media (max-width: 700px) {
    [data-testid="stChatMessage"] { padding: 1rem; }
    .hero-banner h1.hero-title { font-size: 1.2rem !important; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Cached pipeline
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing StatPearls Hybrid Index & Reranker...")
def load_pipeline() -> MedicalRAGPipeline:
    return MedicalRAGPipeline()


# ---------------------------------------------------------------------------
# 3. Rendering helpers
# ---------------------------------------------------------------------------
_NOTE_SPLIT_RE = re.compile(r"\n\n((?:Note|ملاحظة):[^\n]+)$")
_SOURCES_RE = re.compile(r"\n*\s*Sources?:\s*\[([^\]]*)\]\s*$", re.IGNORECASE)


def split_answer(text: str) -> tuple[str, list[str], str]:
    """يفصل الإجابة لـ (النص، قايمة الـ source ids، ملاحظة السلامة)."""
    text = text.strip()
    note = ""
    m = _NOTE_SPLIT_RE.search(text)
    if m:
        note = m.group(1).strip()
        text = text[: m.start()].strip()
    sources: list[str] = []
    m = _SOURCES_RE.search(text)
    if m:
        sources = [s.strip() for s in m.group(1).split(",") if s.strip()]
        text = text[: m.start()].strip()
    return text, sources, note


def _block_class(arabic: bool) -> str:
    return "rtl-block" if arabic else "ltr-block"


def render_refusal(meta: dict[str, Any], text: str, arabic: bool) -> None:
    reason = meta.get("refuse_reason") or ""
    why = ""
    if reason.startswith("unknown_identifier:"):
        ident = html.escape(reason.split(":", 1)[1])
        why = (
            f"السبب: الاسم/الكود <code>{ident}</code> غير موجود في أي مصدر تم استرجاعه."
            if arabic
            else f"Reason: the name/code <code>{ident}</code> does not appear in any retrieved source."
        )
    elif reason == "low_score":
        why = (
            "السبب: لا توجد مصادر ذات صلة كافية بالسؤال."
            if arabic
            else "Reason: no sufficiently relevant sources were found for this question."
        )
    wrap = ' rtl-box' if arabic else ""
    why_html = f'<div class="why">{why}</div>' if why else ""
    st.markdown(
        f'<div class="refusal-box{wrap}">🛡️ {html.escape(text.strip())}{why_html}</div>',
        unsafe_allow_html=True,
    )


def render_answer_body(answer_text: str, arabic: bool, meta: dict[str, Any] | None = None) -> None:
    meta = meta or {}
    body, sources, note = split_answer(answer_text)

    if meta.get("status") == "refused":
        render_refusal(meta, body or answer_text, arabic)
        return

    st.markdown(
        f'<div class="answer-wrap {_block_class(arabic)}">\n\n{body}\n\n</div>',
        unsafe_allow_html=True,
    )

    if sources:
        chips = "".join(f'<span class="src-chip">{html.escape(s)}</span>' for s in sources)
        label = "المصادر" if arabic else "Sources"
        rtl = ' style="direction: rtl;"' if arabic else ""
        st.markdown(
            f'<div class="sources-row"{rtl}><span class="sources-label">{label}</span>{chips}</div>',
            unsafe_allow_html=True,
        )

    if note:
        rtl_style = (
            ' style="direction: rtl; text-align: right; border-left: 1px solid #BFDBFE; border-right: 4px solid #1D63B8;"'
            if arabic
            else ""
        )
        st.markdown(f'<div class="disclaimer-box"{rtl_style}>{html.escape(note)}</div>', unsafe_allow_html=True)


def _latency(meta: dict[str, Any], key: str) -> float:
    lat = meta.get("latency_ms") or {}
    return lat.get(key, 0.0) if isinstance(lat, dict) else getattr(lat, key, 0.0)


def render_metadata_and_sources(meta: dict[str, Any]) -> None:
    status = meta.get("status", "answered")
    score = meta.get("max_rerank_score", 0.0) or 0.0
    model = meta.get("model_used") or "Gate Refusal"
    total_ms, ret_ms, gen_ms = _latency(meta, "total"), _latency(meta, "retrieval"), _latency(meta, "generation")

    status_pill = (
        '<span class="pill pill-pass">● Grounded Answer</span>'
        if status == "answered"
        else '<span class="pill pill-refuse">● Evidence Refusal Gate</span>'
    )
    st.markdown(
        '<div class="meta-row">'
        + status_pill
        + f'<span class="pill pill-navy">Top Rerank: {score:.4f}</span>'
        + f'<span class="pill pill-slate">Model: {html.escape(str(model))}</span>'
        + f'<span class="pill pill-slate" title="Retrieval: {ret_ms}ms | Generation: {gen_ms}ms">⏱ {total_ms / 1000:.2f}s</span>'
        + "</div>",
        unsafe_allow_html=True,
    )

    citations = meta.get("citations") or []
    retrieved = meta.get("retrieved") or []
    sub_queries = meta.get("sub_queries") or []
    corrected = meta.get("corrected_query")

    if citations or retrieved or len(sub_queries) > 1 or corrected:
        label = f"📚 Clinical Evidence & Citations ({len(citations)} cited / {len(retrieved)} retrieved)"
        with st.expander(label, expanded=False):
            if corrected:
                st.info(f"Auto-corrected spelling: **{corrected}**")
            if sub_queries:
                st.caption("**Search Sub-Queries:** " + "  |  ".join(f"`{sq}`" for sq in sub_queries))

            if citations:
                st.markdown("**Cited StatPearls Passages:**")
                for c in citations:
                    cid = html.escape(str(c.get("id", "")))
                    title = html.escape(str(c.get("title", "")))
                    sc = c.get("rerank_score")
                    sc_str = f"Score: {sc:.4f}" if isinstance(sc, (int, float)) else ""
                    content = (c.get("content") or "").strip()
                    snippet = html.escape(content[:600]) + ("..." if len(content) > 600 else "")
                    st.markdown(
                        f"""<div class="cite-card">
<div class="cite-header"><span class="cite-title">{title}</span>
<span class="cite-meta"><span class="cite-score">{sc_str}</span><span class="cite-id">{cid}</span></span></div>
<p class="cite-snippet">{snippet}</p></div>""",
                        unsafe_allow_html=True,
                    )

            if retrieved:
                cited_ids = {c.get("id") for c in citations}
                other_chunks = [r for r in retrieved if r.get("id") not in cited_ids]
                if other_chunks:
                    st.markdown("**Additional Retrieved Context Chunks:**")
                    for r in other_chunks:
                        sc = r.get("rerank_score")
                        sc_txt = f" ({sc:.4f})" if isinstance(sc, (int, float)) else ""
                        st.markdown(f"- `{r.get('id')}` — **{r.get('title')}**{sc_txt}")


def render_user_message(text: str, arabic: bool) -> None:
    cls = "user-q rtl-block" if arabic else "user-q"
    st.markdown(f'<div class="{cls}">{html.escape(text)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 4. Session state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

settings = get_settings()
pipeline = load_pipeline()


# ---------------------------------------------------------------------------
# 5. Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 StatPearls RAG")
    st.caption("Evidence-Grounded Clinical Decision Support")
    st.markdown("---")

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="sidebar-card-label">Active LLM</div>
            <div class="sidebar-card-val">{html.escape(settings.primary_model_clean)}</div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-card-label">Hybrid Retrieval</div>
            <div class="sidebar-card-val">PubMedBERT + BM25 (70/30 RRF)</div>
        </div>
        <div class="sidebar-card">
            <div class="sidebar-card-label">Cross-Encoder & Gate</div>
            <div class="sidebar-card-val">BGE-Reranker (τ = {settings.rerank_threshold})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    use_streaming = st.toggle("⚡ Real-time Streaming", value=True)

    st.markdown("---")
    st.markdown("### 💡 Quick Clinical Prompts")

    sample_questions = [
        "What is the emergency management of hyperkalemia with ECG changes?",
        "What are the CURB-65 criteria and the treatment of community-acquired pneumonia?",
        "ما هي أعراض ومضاعفات فرط بوتاسيوم الدم وكيف يتم علاجه؟",
        "ما هو علاج الربو الحاد عند الأطفال في الطوارئ؟",
        "What were the Phase 3 trial results of the drug XYZ-9981?",
    ]

    for idx, q in enumerate(sample_questions):
        short_label = q if len(q) <= 52 else q[:49] + "..."
        if st.button(short_label, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_prompt = q

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()


# ---------------------------------------------------------------------------
# 6. Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">STRICTLY GROUNDED • STATPEARLS LITERATURE</div>
        <h1 class="hero-title">Clinical Evidence & Medical Literature Assistant</h1>
        <p class="hero-subtitle">Bilingual (English / العربية) answers grounded only in StatPearls, with cited passages.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 7. Empty state
# ---------------------------------------------------------------------------
if not st.session_state.messages and not st.session_state.pending_prompt:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            '<div class="welcome-card"><h4>🔬 Hybrid Retrieval</h4>'
            "<p>PubMedBERT dense search + stemmed BM25, fused with Weighted RRF.</p></div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            '<div class="welcome-card"><h4>🛡️ Refuses When Unsure</h4>'
            "<p>Reranker threshold and unknown-entity gate refuse unsupported or non-medical questions.</p></div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            '<div class="welcome-card"><h4>🌐 English & Arabic</h4>'
            "<p>Ask in either language. Answers cite the exact StatPearls passage IDs.</p></div>",
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 8. Chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    avatar = "🧑‍⚕️" if msg["role"] == "user" else "🩺"
    with st.chat_message(msg["role"], avatar=avatar):
        arabic_msg = is_arabic(msg.get("query") or msg["content"])
        if msg["role"] == "user":
            render_user_message(msg["content"], arabic_msg)
        else:
            render_answer_body(msg["content"], arabic=arabic_msg, meta=msg.get("meta"))
            if msg.get("meta"):
                render_metadata_and_sources(msg["meta"])


# ---------------------------------------------------------------------------
# 9. Handle input
# ---------------------------------------------------------------------------
chat_box_query = st.chat_input("Ask a clinical question in English or Arabic... | اسأل سؤالاً طبياً...")
active_query = st.session_state.pending_prompt or chat_box_query
st.session_state.pending_prompt = None

if active_query and active_query.strip():
    query = active_query.strip()
    arabic_q = is_arabic(query)

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍⚕️"):
        render_user_message(query, arabic_q)

    with st.chat_message("assistant", avatar="🩺"):
        if use_streaming:
            placeholder = st.empty()
            streamed_text = ""
            final_meta: dict[str, Any] = {}

            with st.spinner("Searching StatPearls literature & verifying evidence..."):
                stream_iter = pipeline.ask_stream(query)
                first_event = next(stream_iter, None)

            def process_event(ev: Any) -> None:
                global streamed_text, final_meta
                if ev.type == "token" and ev.text:
                    streamed_text += ev.text
                    cls = _block_class(arabic_q)
                    placeholder.markdown(
                        f'<div class="answer-wrap {cls}">\n\n{streamed_text}▌\n\n</div>',
                        unsafe_allow_html=True,
                    )
                elif ev.type == "done":
                    final_meta = ev.model_dump()
                    if ev.answer:
                        streamed_text = ev.answer

            if first_event is not None:
                process_event(first_event)
            for event in stream_iter:
                process_event(event)

            placeholder.empty()
            render_answer_body(streamed_text, arabic=arabic_q, meta=final_meta)
            render_metadata_and_sources(final_meta)
            st.session_state.messages.append(
                {"role": "assistant", "content": streamed_text, "meta": final_meta, "query": query}
            )
        else:
            with st.spinner("Searching StatPearls literature & synthesizing answer..."):
                response = pipeline.ask(query)
                meta_dict = response.model_dump()

            render_answer_body(response.answer, arabic=arabic_q, meta=meta_dict)
            render_metadata_and_sources(meta_dict)
            st.session_state.messages.append(
                {"role": "assistant", "content": response.answer, "meta": meta_dict, "query": query}
            )
