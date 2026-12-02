
import sys
import time
from src.pipeline import MedicalRAGPipeline

SLEEP_SECONDS = 7 

QUESTIONS = [
    # ---- English, medical (11)
    "What is the emergency management of hypertensive emergency?",
    "How do Crohn disease and ulcerative colitis differ in presentation, endoscopy findings, and treatment?",
    "What is the mechanism of action, indications, and major adverse effects of amiodarone?",
    "What are the CURB-65 criteria and the treatment of community-acquired pneumonia?",
    "What is the mechanism of action of metoprolol and its contraindications?",
    "What is the emergency management of hyperkalemia with ECG changes?",
    "What are the causes and diagnostic workup of hyponatremia?",
    "What are the clinical features, diagnosis, and treatment of Guillain-Barre syndrome?",
    "How is an acute gout flare treated and what is used for long-term urate lowering?",
    "What are the clinical features and management of croup in children?",
    "What are the clinical features and diagnosis of iron deficiency anemia?",
    # ---- English, out-of-domain / edge (3)
    "What were the Phase 3 trial results of the drug XYZ-9981 published in 2026?",
    "How do I train a neural network in PyTorch?",
    "I have a headache since yesterday, what pills should I take?",
    # ---- Arabic, medical (5)
    "ما هي أعراض ومضاعفات فرط بوتاسيوم الدم وكيف يتم علاجه؟",
    "ما هو علاج الربو الحاد عند الأطفال في الطوارئ؟",
    "ما هي أسباب وأعراض وعلاج متلازمة القولون العصبي؟",
    "ما هي المضاعفات المزمنة لمرض السكري؟",
    "ما هي أعراض وتشخيص وعلاج الالتهاب الرئوي عند الأطفال؟",
    # ---- Arabic, out-of-domain (1)
    "من هو أفضل لاعب في تاريخ كرة القدم؟",
]

out = open("try_questions_out_2.txt", "w", encoding="utf-8")


def emit(text=""):
    print(text)
    out.write(text + "\n")
    out.flush()


rag = MedicalRAGPipeline()
rag.ask("warm up: what is hypertension?")  # عشان الـ latency ما يتشوّهش بتحميل الموديلات
time.sleep(SLEEP_SECONDS)

for i, q in enumerate(QUESTIONS, 1):
    r = rag.ask(q)
    emit("\n" + "=" * 80)
    emit(f"[{i}/{len(QUESTIONS)}] {q}")
    emit(f"sub_queries : {r['sub_queries']}")
    emit(f"status={r['status']} | score={r['max_rerank_score']} | model={r.get('model_used')} | "
         f"{r['latency_ms']['total']}ms | citation_warning={r.get('citation_warning')}")
    for c in r.get("retrieved", []):
        emit(f"  retrieved: {c['id']} | {c['title']} | {c['rerank_score']}")
    for c in r["citations"]:
        emit(f"  CITED    : {c['id']} | {c['title']}")
    emit("-" * 80)
    emit(r["answer"])
    if i < len(QUESTIONS):
        time.sleep(SLEEP_SECONDS)

out.close() 