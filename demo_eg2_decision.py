import time
from pathlib import Path
from mediapipe.tasks.python import BaseOptions, decision

MODEL_PATH = Path(__file__).parent / "models" / "embeddinggemma-2-text-270m.litertlm"


def ms(seconds: float) -> str:
    return f"{seconds * 1000:.1f} ms"


def main() -> None:
    print(f"Loading model: {MODEL_PATH}")
    t0 = time.perf_counter()
    options = decision.DecisionMakerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    )
    dm = decision.DecisionMaker.create_from_options(options)
    print(f"Model loaded in {ms(time.perf_counter() - t0)}\n")

    with dm:
        # 1. Zero-shot BooleanQuestion
        print("=== 1. BooleanQuestion (zero-shot) ===")
        refund_q = decision.BooleanQuestion(
            condition="The customer is requesting a refund or money back.",
            normalize_prior=True,
        )
        t0 = time.perf_counter()
        dm.prewarm_boolean(refund_q)
        print(f"  prewarm_boolean: {ms(time.perf_counter() - t0)}")

        bool_samples = [
            "My charger arrived dead—please refund my order.",
            "Love this laptop, no refund needed at all!",
            "How do I enable dark mode in ChromeOS?",
        ]
        for text in bool_samples:
            t0 = time.perf_counter()
            res = dm.evaluate_boolean(text, refund_q)
            dt = ms(time.perf_counter() - t0)
            print(
                f"  [{dt:>8}] value={str(res.value):<5} "
                f"p_true={res.probability_true:.3f} conf={res.confidence:.3f} | {text}"
            )

        # 2. Zero-shot ChoiceQuestion
        print("\n=== 2. ChoiceQuestion (zero-shot routing) ===")
        route_q = decision.ChoiceQuestion(
            criteria={
                "billing": "Payments, invoices, charges, subscriptions, or refunds",
                "technical": "Software bugs, crashes, errors, login or connectivity issues",
                "shipping": "Package delivery, tracking numbers, lost or damaged parcels",
                "general": "General product questions, feedback, or feature inquiries",
            },
            normalize_prior=True,
        )
        t0 = time.perf_counter()
        dm.prewarm_choice(route_q)
        print(f"  prewarm_choice: {ms(time.perf_counter() - t0)}")

        route_samples = [
            "I was charged twice on my credit card this month.",
            "The app crashes immediately whenever I open settings.",
            "Tracking says delivered, but nothing is at my door.",
            "Does the Chromebook Plus model support Linux apps?",
        ]
        for text in route_samples:
            t0 = time.perf_counter()
            res = dm.evaluate_choice(text, route_q)
            dt = ms(time.perf_counter() - t0)
            probs = ", ".join(f"{k}:{v:.2f}" for k, v in res.probabilities.items())
            print(f"  [{dt:>8}] -> {res.selected_key:<9} ({probs}) | {text}")

        # 3. Rubric ScoreQuestion
        print("\n=== 3. ScoreQuestion (rubric scoring) ===")
        urgency_q = decision.ScoreQuestion(
            rubric=[
                "Low urgency: casual feedback or non-blocking question",
                "Medium urgency: minor annoyance with an easy workaround",
                "High urgency: broken core workflow affecting daily work",
                "Critical urgency: complete outage, data loss, or security breach",
            ]
        )
        score_samples = [
            "Would be nice to have a darker theme someday.",
            "Production database credentials were leaked in public logs!",
            "Wi-Fi drops every few hours, rebooting fixes it.",
        ]
        for text in score_samples:
            t0 = time.perf_counter()
            res = dm.evaluate_score(text, urgency_q)
            dt = ms(time.perf_counter() - t0)
            probs = [round(p, 2) for p in res.probabilities]
            print(
                f"  [{dt:>8}] score={res.expected_score:.2f}/3 "
                f"probs={probs} | {text}"
            )

        # 4. Multi-question schema in one pass
        print("\n=== 4. evaluate_schema (3 questions in 1 input pass) ===")
        schema = {
            "wants_refund": refund_q,
            "team": route_q,
            "urgency": urgency_q,
        }
        t0 = time.perf_counter()
        dm.prewarm_schema(schema)
        print(f"  prewarm_schema: {ms(time.perf_counter() - t0)}")

        sample = "My package arrived smashed and my card was billed twice—need a refund ASAP."
        t0 = time.perf_counter()
        schema_res = dm.evaluate_schema(sample, schema)
        dt = ms(time.perf_counter() - t0)
        print(f"  [{dt}] input: {sample}")
        print(f"    schema_res: {schema_res}")

        # 5. Few-shot fitted head (EmbeddingGemma specialty)
        print("\n=== 5. Few-shot ChoiceQuestion + export_fitted_head ===")
        fewshot_q = decision.ChoiceQuestion(
            examples={
                "on_device": [
                    "Run inference offline without sending audio to servers",
                    "Quantize the 270M encoder to INT4 for NPU execution",
                    "Keep latency under 30ms locally on Chromebook CPU",
                ],
                "cloud": [
                    "Batch process 10 million PDFs overnight on Vertex AI",
                    "Call the 1M-context frontier model over REST API",
                    "Scale multi-node TPU serving behind a load balancer",
                ],
            }
        )
        t0 = time.perf_counter()
        head_bytes = dm.export_fitted_head(fewshot_q)
        print(
            f"  fit + export_fitted_head: {ms(time.perf_counter() - t0)} "
            f"({len(head_bytes)} bytes)"
        )
        loaded_q = decision.ChoiceQuestion(fitted_head=head_bytes)
        for text in [
            "How fast can we run Gemma locally on a Pixel NPU?",
            "What is the per-million-token pricing on Vertex AI?",
        ]:
            t0 = time.perf_counter()
            res = dm.evaluate_choice(text, loaded_q)
            dt = ms(time.perf_counter() - t0)
            probs = ", ".join(f"{k}:{v:.2f}" for k, v in res.probabilities.items())
            print(f"  [{dt:>8}] -> {res.selected_key:<9} ({probs}) | {text}")


if __name__ == "__main__":
    main()
