import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.search import DocumentRetriever
from app.generation.answer_generator import AnswerGenerator
from app.evaluation.faithfulness_evaluator import FaithfulnessEvaluator
from app.core.config import settings


def main():
    question = "What was Apple's total revenue in fiscal year 2025?"

    print("Initializing components...")

    retriever = DocumentRetriever()
    generator = AnswerGenerator(retriever=retriever)
    evaluator = FaithfulnessEvaluator()

    print("\nRetrieving passages...")

    passages = retriever.retrieve(
        query=question,
        limit=5,
        document_id=settings.apple_document_id,
    )

    if not passages:
        raise RuntimeError("No passages retrieved.")

    print("Retrieved pages:", [
        passage["page_number"] for passage in passages
    ])

    print("\nGenerating answer...")

    answer_result = generator.answer(
        question=question,
        limit=5,
        document_id=settings.apple_document_id,
        passages=passages,
    )

    generated_answer = answer_result["answer"]

    print("\nGenerated answer:")
    print(generated_answer)

    print("\nEvaluating faithfulness...")

    start_time = time.time()

    report = evaluator.evaluate(
        question=question,
        generated_answer=generated_answer,
        passages=passages,
    )

    elapsed = time.time() - start_time

    print("\n===================================")
    print("FAITHFULNESS TEST RESULT")
    print("===================================")

    print("Status:", report["status"])
    print("Total claims:", report["total_claims"])
    print("Supported:", report["supported_claims"])
    print("Unsupported:", report["unsupported_claims"])
    print(
        "Insufficient evidence:",
        report["insufficient_evidence_claims"],
    )
    print("Faithfulness score:", report["faithfulness_score"])
    print("Evaluation time:", round(elapsed, 2), "seconds")

    print("\nClaims:")
    for claim in report["claims"]:
        print("\nClaim:", claim["claim"])
        print("Verdict:", claim["verdict"])
        print("Evidence:", claim["evidence_indices"])
        print("Reason:", claim["reason"])


if __name__ == "__main__":
    main()
