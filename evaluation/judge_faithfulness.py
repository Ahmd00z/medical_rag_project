import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.llm_client import GeminiLLMClient


JUDGE_SYSTEM_PROMPT = """You are a strict, objective medical RAG evaluator (LLM-as-a-Judge).
You will be given:
1. A clinical user question.
2. The exact StatPearls context passages that were retrieved and passed to the assistant (with their chunk IDs).
3. The RAG assistant's generated answer.

Evaluate the generated answer against ONLY the provided StatPearls context passages on three criteria (score each from 1 to 5):

1. faithfulness (1-5):
   - 5: Every single medical fact, number, dose, and claim in the answer is directly supported by the provided passages. Zero external knowledge or hallucination.
   - 4: Almost entirely supported, with only trivial phrasing generalizations.
   - 3: Mostly supported, but includes 1 minor unsupported detail.
   - 2: Contains noticeable unsupported claims or extrapolations.
   - 1: Severe hallucination or contradicts the provided passages.

2. completeness (1-5):
   - 5: Thoroughly and directly answers all aspects of the user's question using the available context (and explicitly states if part of the question is missing from the context).
   - 4: Answers the main question well, missing only minor secondary points.
   - 3: Partially answers the question.
   - 2: Superficial or misses key parts of the question.
   - 1: Fails to answer the question.

3. citation_accuracy (1-5):
   - 5: All cited IDs (e.g., article-XXXXX_Y) exist in the provided context and accurately match the facts presented.
   - 3: Most citations are valid, with 1 minor mismatch or missing source.
   - 1: Fabricated/non-existent chunk IDs or completely wrong citations.

Return ONLY valid JSON with no markdown fences:
{"faithfulness": <int 1-5>, "completeness": <int 1-5>, "citation_accuracy": <int 1-5>, "reason": "<one concise sentence>"}
"""


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"Could not parse JSON from judge output: {text[:200]}")
    return json.loads(match.group(0))


def run_judge(
    results_path: Path,
    output_dir: Path,
    sleep_s: float = 2.0,
    limit: int | None = None,
) -> None:
    settings = get_settings()
    llm = GeminiLLMClient(temperature=0.0, settings=settings)

    with results_path.open("r", encoding="utf-8") as f:
        records: list[dict[str, Any]] = json.load(f)

    answered_records = [r for r in records if r.get("actual_status") == "answered"]
    if limit:
        answered_records = answered_records[:limit]

    if not answered_records:
        print("No 'answered' records found to judge.")
        return

    if "retrieved_chunks" not in answered_records[0]:
        raise RuntimeError(
            "eval_results.json does not contain 'retrieved_chunks'. "
            "Please re-run 'python -m evaluation.run_eval' first."
        )

    print(f"Evaluating {len(answered_records)} answers against their exact ground-truth retrieved chunks...")

    judged_records: list[dict[str, Any]] = []
    faith_scores: list[int] = []
    comp_scores: list[int] = []
    cite_scores: list[int] = []

    for idx, rec in enumerate(answered_records, start=1):
        qid = rec["id"]
        question = rec["question"]
        answer = rec["answer"]
        chunks = rec.get("retrieved_chunks") or []

        context_blocks = [
            f"[{c.get('id', '')}] ({c.get('title', '')}):\n{c.get('content', '')}"
            for c in chunks
        ]
        context_str = "\n\n---\n\n".join(context_blocks)

        user_prompt = (
            f"USER QUESTION:\n{question}\n\n"
            f"RETRIEVED STATPEARLS PASSAGES ({len(chunks)} chunks):\n{context_str}\n\n"
            f"ASSISTANT ANSWER:\n{answer}"
        )

        print(f"[{idx}/{len(answered_records)}] Judging {qid} ({rec['category']})...")
        try:
            raw_out, model_used = llm.generate_text(
                user_prompt=user_prompt,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                max_output_tokens=300,
                temperature=0.0,
            )
            verdict = _extract_json(raw_out)

            f_sc = int(verdict.get("faithfulness", 0))
            c_sc = int(verdict.get("completeness", 0))
            cit_sc = int(verdict.get("citation_accuracy", 0))
            reason = str(verdict.get("reason", ""))

            faith_scores.append(f_sc)
            comp_scores.append(c_sc)
            cite_scores.append(cit_sc)

            judged_records.append(
                {
                    "id": qid,
                    "category": rec["category"],
                    "question": question,
                    "faithfulness": f_sc,
                    "completeness": c_sc,
                    "citation_accuracy": cit_sc,
                    "reason": reason,
                    "judge_model": model_used,
                }
            )
            print(f"    -> Faithfulness: {f_sc}/5 | Completeness: {c_sc}/5 | Citations: {cit_sc}/5 | {reason}")
        except Exception as e:
            print(f"    -> [ERROR] Judging {qid} failed: {e}")

        if sleep_s > 0 and idx < len(answered_records):
            time.sleep(sleep_s)

    output_dir.mkdir(parents=True, exist_ok=True)
    judge_json_path = output_dir / "judge_results.json"
    judge_md_path = output_dir / "judge_report.md"

    with judge_json_path.open("w", encoding="utf-8") as f:
        json.dump(judged_records, f, ensure_ascii=False, indent=2)

    avg_faith = statistics.mean(faith_scores) if faith_scores else 0.0
    avg_comp = statistics.mean(comp_scores) if comp_scores else 0.0
    avg_cite = statistics.mean(cite_scores) if cite_scores else 0.0
    hallucination_free_rate = (
        sum(1 for s in faith_scores if s >= 4) / len(faith_scores) * 100 if faith_scores else 0.0
    )

    md_lines = [
        "# StatPearls Medical RAG — LLM-as-a-Judge Quality Report",
        "",
        f"**Judge Model:** `{settings.primary_model_clean}` | **Evaluated Answers:** {len(judged_records)}",
        "",
        "| Quality Dimension | Mean Score (1–5) | Normalized (%) |",
        "| :--- | :---: | :---: |",
        f"| **Faithfulness (Groundedness)** | **{avg_faith:.2f} / 5.00** | {avg_faith / 5 * 100:.1f}% |",
        f"| **Answer Completeness & Relevance** | **{avg_comp:.2f} / 5.00** | {avg_comp / 5 * 100:.1f}% |",
        f"| **Citation Accuracy** | **{avg_cite:.2f} / 5.00** | {avg_cite / 5 * 100:.1f}% |",
        f"| **Hallucination-Free Rate (Faithfulness ≥ 4)** | — | **{hallucination_free_rate:.1f}%** |",
        "",
        "## Per-Question Judge Verdicts",
        "",
        "| ID | Category | Faithfulness | Completeness | Citations | Notes |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for jr in judged_records:
        md_lines.append(
            f"| {jr['id']} | `{jr['category']}` | {jr['faithfulness']}/5 | {jr['completeness']}/5 | {jr['citation_accuracy']}/5 | {jr['reason']} |"
        )

    with judge_md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n" + "=" * 60)
    print(f"LLM-as-a-Judge complete! Faithfulness: {avg_faith:.2f}/5 | Completeness: {avg_comp:.2f}/5 | Citations: {avg_cite:.2f}/5")
    print(f"Hallucination-Free Rate: {hallucination_free_rate:.1f}%")
    print(f"Saved JSON:   {judge_json_path}")
    print(f"Saved Report: {judge_md_path}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge evaluation using exact retrieved chunks")
    parser.add_argument("--results", type=Path, default=Path("evaluation/results/eval_results.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run_judge(
        results_path=args.results,
        output_dir=args.output_dir,
        sleep_s=args.sleep,
        limit=args.limit,
    )