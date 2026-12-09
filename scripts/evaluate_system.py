"""End-to-end model & RAG evaluation script generating real, reproducible benchmark metrics."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.chatbot import CustomerSupportChatbot
from src.config import get_settings
from src.database import DatabaseManager
from src.intent_classifier import IntentClassifier
from src.rag_pipeline import RAGPipeline

RAG_BENCHMARK_CASES = [
    {
        "query": "What is your return policy?",
        "expected_intent": "refund_request",
        "expected_source": "return_and_refund_policy.txt",
        "expect_grounded": True,
    },
    {
        "query": "How can I track my order?",
        "expected_intent": "order_tracking",
        "expected_source": "company_overview_and_faq.txt",
        "expect_grounded": True,
    },
    {
        "query": "What payment methods are supported?",
        "expected_intent": "payment_issues",
        "expected_source": "payment_and_billing_policy.txt",
        "expect_grounded": True,
    },
    {
        "query": "How can I cancel my order?",
        "expected_intent": "cancellation",
        "expected_source": "company_overview_and_faq.txt",
        "expect_grounded": True,
    },
    {
        "query": "How can I contact customer support?",
        "expected_intent": "general_questions",
        "expected_source": "company_overview_and_faq.txt",
        "expect_grounded": True,
    },
    {
        "query": "How long does delivery take?",
        "expected_intent": "delivery_issues",
        "expected_source": "shipping_and_delivery_guide.txt",
        "expect_grounded": True,
    },
    {
        "query": "Is the SmartFit Watch waterproof?",
        "expected_intent": "product_information",
        "expected_source": "product_catalog_and_warranty.txt",
        "expect_grounded": True,
    },
    {
        "query": "How long does a credit card refund take?",
        "expected_intent": "refund_request",
        "expected_source": "return_and_refund_policy.txt",
        "expect_grounded": True,
    },
    {
        "query": "Do you accept Klarna or PayPal?",
        "expected_intent": "payment_issues",
        "expected_source": "payment_and_billing_policy.txt",
        "expect_grounded": True,
    },
    {
        "query": "What is the weight capacity of the ErgoChair Pro?",
        "expected_intent": "product_information",
        "expected_source": "product_catalog_and_warranty.txt",
        "expect_grounded": True,
    },
    # Out-of-scope / unanswerable queries to verify no hallucination
    {
        "query": "What is the weather forecast in Tokyo tomorrow?",
        "expected_intent": None,
        "expected_source": None,
        "expect_grounded": False,
    },
    {
        "query": "Who won the 1998 World Cup final?",
        "expected_intent": None,
        "expected_source": None,
        "expect_grounded": False,
    },
]


def save_confusion_matrix_plot(report: dict, out_path: Path) -> None:
    best_name = report["best_model"]
    cm = np.array(report["models"][best_name]["confusion_matrix"])
    labels = report["class_labels"]

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=f"Intent Classification Confusion Matrix ({best_name})",
        ylabel="True Intent",
        xlabel="Predicted Intent",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation() -> dict:
    settings = get_settings()
    classifier = IntentClassifier()
    intent_report = classifier.train_and_evaluate()
    save_confusion_matrix_plot(intent_report, settings.intent_model_dir / "confusion_matrix.png")

    rag = RAGPipeline()
    rag.rebuild_index()

    with tempfile.TemporaryDirectory() as tmpdir:
        eval_db = DatabaseManager(database_url=f"sqlite:///{Path(tmpdir) / 'eval.db'}")
        try:
            bot = CustomerSupportChatbot(db_manager=eval_db, intent_classifier=classifier, rag_pipeline=rag)

            latencies = []
            retrieval_hits = 0
            in_domain_total = 0
            grounding_correct = 0
            intent_hits = 0
            case_results = []

            for idx, case in enumerate(RAG_BENCHMARK_CASES):
                t0 = time.perf_counter()
                res = bot.handle_message(session_token="eval-runner", user_message=case["query"])
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies.append(latency_ms)

                retrieved_sources = [s["source"] for s in res["sources"]]
                hit = False
                if case["expect_grounded"]:
                    in_domain_total += 1
                    hit = case["expected_source"] in retrieved_sources
                    if hit:
                        retrieval_hits += 1
                    if res["intent"] == case["expected_intent"]:
                        intent_hits += 1

                is_grounding_ok = res["grounded"] == case["expect_grounded"]
                if is_grounding_ok:
                    grounding_correct += 1

                case_results.append(
                    {
                        "query": case["query"],
                        "predicted_intent": res["intent"],
                        "intent_confidence": res["intent_confidence"],
                        "grounded": res["grounded"],
                        "expect_grounded": case["expect_grounded"],
                        "retrieval_hit": hit if case["expect_grounded"] else None,
                        "top_source": retrieved_sources[0] if retrieved_sources else None,
                        "latency_ms": latency_ms,
                    }
                )
        finally:
            eval_db.close()

    rag_report = {
        "embedding_backend": rag.embedding_backend,
        "indexed_chunks": len(rag.chunks),
        "total_benchmark_queries": len(RAG_BENCHMARK_CASES),
        "in_domain_queries": in_domain_total,
        "retrieval_hit_at_4": round(retrieval_hits / max(1, in_domain_total), 4),
        "benchmark_intent_accuracy": round(intent_hits / max(1, in_domain_total), 4),
        "grounding_and_refusal_accuracy": round(
            grounding_correct / len(RAG_BENCHMARK_CASES), 4
        ),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "cases": case_results,
    }

    out_file = settings.intent_model_dir / "rag_evaluation_report.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(rag_report, f, indent=2)

    return {"intent": intent_report, "rag": rag_report}


if __name__ == "__main__":
    results = run_evaluation()
    print("=== Intent Model Evaluation ===")
    print(f"Best model: {results['intent']['best_model']}")
    for m, vals in results["intent"]["models"].items():
        print(
            f"  {m}: Acc={vals['test_accuracy']}, Prec={vals['test_precision_macro']}, "
            f"Rec={vals['test_recall_macro']}, F1={vals['test_f1_macro']}"
        )
    print("\n=== RAG & End-to-End Benchmark ===")
    r = results["rag"]
    print(
        f"Backend={r['embedding_backend']}, Chunks={r['indexed_chunks']}, "
        f"Retrieval Hit@4={r['retrieval_hit_at_4']}, "
        f"Grounding/Refusal Acc={r['grounding_and_refusal_accuracy']}, "
        f"Mean Latency={r['mean_latency_ms']} ms"
    )
