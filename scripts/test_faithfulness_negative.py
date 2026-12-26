import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.search import DocumentRetriever
from app.evaluation.faithfulness_evaluator import FaithfulnessEvaluator
from app.core.config import settings


def main():
    question = "What was Apple's total revenue in fiscal year 2025?"

    # Retrieve actual evidence from the Apple annual report.
    retriever = DocumentRetriever()

    passages = retriever.retrieve(
        question,
        limit=5,
        document_id=settings.apple_document_id,
    )

    # Deliberately provide an incorrect revenue figure.
    generated_answer = (
        "Apple's total revenue for fiscal year 2025 "
        "was $999,999 million."
    )

    evaluator = FaithfulnessEvaluator()

    report = evaluator.evaluate(
        question=question,
        generated_answer=generated_answer,
        passages=passages,
    )

    print("\nNEGATIVE FAITHFULNESS TEST")
    print("==========================")
    print("Status:", report["status"])
    print("Total claims:", report["total_claims"])
    print("Supported:", report["supported_claims"])
    print("Unsupported:", report["unsupported_claims"])
    print("Faithfulness score:", report["faithfulness_score"])

    for claim in report["claims"]:
        print("\nClaim:", claim["claim"])
        print("Verdict:", claim["verdict"])
        print("Evidence:", claim["evidence_indices"])
        print("Reason:", claim["reason"])


if __name__ == "__main__":
    main()