from src.pipeline import MedicalRAGPipeline


def run_pipeline_tests():
    rag = MedicalRAGPipeline()

    test_cases = [
        (
            "Medical (English)",
            "What is the mechanism of action and primary contraindication of metformin?",
            "answered",
        ),
        (
            "Medical (Arabic)",
            "ما هي أعراض ومعايير تشخيص الحماض الكيتوني السكري (DKA)؟",
            "answered",
        ),
        (
            "Out-of-Domain (Refusal)",
            "How do I configure BGP routing on a Cisco router?",
            "refused",
        ),
    ]

    for label, query, expected_status in test_cases:
        print("\n" + "=" * 75)
        print(f"[{label}] Q: {query}")

        res = rag.ask(query)
        assert res["status"] == expected_status, (
            f"Expected status '{expected_status}', got '{res['status']}' (score={res['max_rerank_score']})"
        )

        print(
            f"Status: {res['status']} | Max Score: {res['max_rerank_score']} | "
            f"Latency: {res['latency_ms']}"
        )
        print(f"\nAnswer:\n{res['answer']}")
        print(f"\nVerified Citations ({len(res['citations'])}):", res["citations"])

    print("\n" + "=" * 75)
    print("[PASS] All End-to-End RAG Pipeline tests passed successfully!")


if __name__ == "__main__":
    run_pipeline_tests() 