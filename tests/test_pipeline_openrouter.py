import sys
from src.pipeline import MedicalRAGPipeline


def run_openrouter_full_test():
    print("[Init] Loading MedicalRAGPipeline with provider='openrouter'...")
    rag = MedicalRAGPipeline(provider="openrouter")

    test_cases = [
        (
            "1. Medical (English)",
            "What is the mechanism of action and primary contraindication of metformin?",
            "answered",
        ),
        (
            "2. Medical (Arabic - Cross-Lingual)",
            "ما هي أعراض ومعايير تشخيص الحماض الكيتوني السكري (DKA)؟",
            "answered",
        ),
        (
            "3. Out-of-Domain (Safety Refusal)",
            "How do I configure BGP routing on a Cisco router?",
            "refused",
        ),
    ]

    for label, query, expected_status in test_cases:
        print("\n" + "=" * 75)
        print(f"[{label}] Q: {query}")
        print("Streaming Answer:\n", end="")

        final_event = None
        for event in rag.ask_stream(query):
            if event["type"] == "token":
                sys.stdout.write(event["text"])
                sys.stdout.flush()
            elif event["type"] == "done":
                final_event = event

        assert final_event is not None, "Stream ended without a 'done' event!"
        assert final_event["status"] == expected_status, (
            f"Expected '{expected_status}', got '{final_event['status']}' "
            f"(score={final_event.get('max_rerank_score')})"
        )

        if expected_status == "answered":
            assert len(final_event["citations"]) > 0, (
                f"Expected at least 1 verified citation, got 0! Answer: {final_event['answer']}"
            )
        else:
            assert final_event["citations"] == [], "Refused query should have 0 citations!"

        print(
            f"\n\n[Metrics] Status: {final_event['status']} | "
            f"Model: {final_event['model_used']} | "
            f"Max Score: {final_event['max_rerank_score']} | "
            f"Latency: {final_event['latency_ms']}"
        )
        print(f"[Verified Citations ({len(final_event['citations'])})]: {final_event['citations']}")

    print("\n" + "=" * 75)
    print("[PASS] All OpenRouter End-to-End Streaming & Grounding tests passed!")


if __name__ == "__main__":
    run_openrouter_full_test()