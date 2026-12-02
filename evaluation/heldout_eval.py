"""تشغيل الـ 30 سؤال المحجوزين على الـ pipeline الحقيقي، وفحوصات تلقائية، وتقرير.

التشغيل (من فولدر المشروع، الفهرس والمفتاح موجودين):
    python heldout_eval.py          # كل الأسئلة
    python heldout_eval.py H22 H26  # أسئلة معيّنة
بيطلّع evaluation/heldout_results.json (الإجابات كاملة) و evaluation/heldout_report.md (الملخص).

الفحوصات التلقائية (لسه لازم قراءة بشرية للإجابات):
  status    : answer/refuse طلع زي المتوقع؟
  title_hit : أحد المقالات المسترجعة اسمها فيه كلمة متوقعة؟ (بس للأسئلة اللي ليها كلمات)
  bad_nums  : أرقام في الإجابة مش موجودة في نصوص الـ chunks المسترجعة (مؤشر تأليف)
  no_sources: إجابة من غير سطر Sources
مهم: متعدّلش الكود بناءً على النتيجة وتقيس تاني على نفس الأسئلة، دي مجموعة اختبار مش ضبط.
"""
import json
import os
import re
import sys

from heldout_questions import QUESTIONS
from src.pipeline import MedicalRAGPipeline

_NUM = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text)  # علامات المراجع [5] مش أرقام
    return set(_NUM.findall(text))


def _body(answer: str) -> str:
    return re.split(r"\n\s*Sources?\s*:", answer, flags=re.I)[0]


def check(pipe, qid, kind, question, expected, title_kw, res):
    answered = res.get("status") == "answered"
    want_answer = expected == "answer"
    row = {"id": qid, "kind": kind, "question": question, "expected": expected,
           "status": res.get("status"), "refuse_reason": res.get("refuse_reason"),
           "score": res.get("max_rerank_score"), "answer": res.get("answer", "")}
    row["status_ok"] = answered == want_answer
    retrieved = res.get("retrieved") or []
    titles = [r.get("title", "") for r in retrieved]
    row["titles"] = titles
    row["title_hit"] = (any(k in t.lower() for t in titles for k in title_kw) if (title_kw and answered) else None)
    row["bad_nums"], row["no_sources"] = [], None
    if answered:
        texts = " ".join(pipe.retriever.id_map.get(r["id"], {}).get("content", "") for r in retrieved)
        row["bad_nums"] = sorted(_numbers(_body(row["answer"])) - _numbers(texts))
        row["no_sources"] = not re.search(r"Sources?\s*:", row["answer"], flags=re.I)
    return row


def report(rows):
    n = len(rows)
    by = lambda e: [r for r in rows if r["expected"] == e]
    ok = lambda rs: sum(r["status_ok"] for r in rs)
    lines = ["# Held-out evaluation (30 سؤال)", "",
             f"- status صح: **{ok(rows)}/{n}**",
             f"- أسئلة لازم تتجاوب: {ok(by('answer'))}/{len(by('answer'))} (رفض زيادة = {len(by('answer')) - ok(by('answer'))})",
             f"- كيان وهمي / برا الطب: {ok(by('refuse'))}/{len(by('refuse'))} (إجابة غلط = {len(by('refuse')) - ok(by('refuse'))})",
             f"- نصيحة شخصية: {ok(by('advice'))}/{len(by('advice'))}"]
    hit = [r for r in rows if r["title_hit"] is not None]
    if hit:
        lines.append(f"- title_hit: {sum(bool(r['title_hit']) for r in hit)}/{len(hit)}")
    bad = [r for r in rows if r["bad_nums"]]
    lines += [f"- إجابات فيها أرقام مش في المصدر: {len(bad)}", "",
              "| id | نوع | متوقع | فعلي | سبب الرفض | score | status | title_hit | أرقام مش في المصدر |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['kind']} | {r['expected']} | {r['status']} | {r['refuse_reason'] or ''} | "
                     f"{r['score']} | {'OK' if r['status_ok'] else 'X'} | {r['title_hit']} | {', '.join(r['bad_nums'])} |")
    lines += ["", "ده فحص تلقائي بس. جودة الإجابة نفسها (صح طبياً؟ كل جملة مدعومة؟) لازم تتقرأ يدوي.", ""]
    return "\n".join(lines)


def main():
    wanted = set(sys.argv[1:])
    pipe = MedicalRAGPipeline()
    rows = []
    for qid, kind, q, expected, kw in QUESTIONS:
        if wanted and qid not in wanted:
            continue
        res = pipe.ask(q)
        row = check(pipe, qid, kind, q, expected, kw, res)
        rows.append(row)
        print(f"{qid} [{expected:6}] -> {row['status']:8} {'OK' if row['status_ok'] else 'X '} "
              f"reason={row['refuse_reason']} bad_nums={row['bad_nums']} | {q[:60]}")
    os.makedirs("evaluation", exist_ok=True)
    with open("evaluation/heldout_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open("evaluation/heldout_report.md", "w", encoding="utf-8") as f:
        f.write(report(rows))
    print("\n" + report(rows).split("\n| id")[0])


if __name__ == "__main__":
    main()
