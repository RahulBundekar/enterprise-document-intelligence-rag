import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from app.core.config import settings
from app.retrieval.search import DocumentRetriever
from app.generation.answer_generator import AnswerGenerator
from app.evaluation.rag_evaluator import RAGEvaluator
from app.evaluation.faithfulness_evaluator import FaithfulnessEvaluator


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

DATASET_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "qa_dataset.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "full_evaluation_report.json"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "data" / "evaluation" / "full_evaluation_checkpoint.json"
)

TOP_K = 5


# --------------------------------------------------
# DATASET HELPERS
# --------------------------------------------------

def load_dataset(dataset_path: Path) -> list:
    """Load and validate the evaluation dataset."""

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "Evaluation dataset must be a non-empty JSON list."
        )

    required_fields = {
        "question",
        "document_id",
        "expected_pages",
    }

    for index, item in enumerate(dataset, start=1):

        if not isinstance(item, dict):
            raise ValueError(
                f"Dataset item {index} must be an object."
            )

        missing_fields = required_fields - item.keys()

        if missing_fields:
            raise ValueError(
                f"Dataset item {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(
                f"Question {index} cannot be empty."
            )

        if not item["document_id"]:
            raise ValueError(
                f"Document ID is missing in question {index}."
            )

        if not item["expected_pages"]:
            raise ValueError(
                f"Expected pages are missing in question {index}."
            )

    return dataset


def get_dataset_signature(dataset: list) -> str:
    """Create a signature to detect changes in the evaluation dataset."""

    dataset_json = json.dumps(
        dataset,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        dataset_json.encode("utf-8")
    ).hexdigest()


def calculate_average(values: list) -> float | None:
    """Calculate an average safely."""

    if not values:
        return None

    return round(sum(values) / len(values), 4)


# --------------------------------------------------
# CHECKPOINT HELPERS
# --------------------------------------------------

def save_checkpoint(
    results: list,
    dataset_signature: str,
) -> None:
    """Save evaluation progress after each question."""

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "dataset_signature": dataset_signature,
        "updated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "results": results,
    }

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            checkpoint,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    temporary_path.replace(CHECKPOINT_PATH)


def load_checkpoint(dataset_signature: str) -> dict:
    """Load existing progress or create a fresh checkpoint."""

    if not CHECKPOINT_PATH.exists():

        print("\nNo previous checkpoint found.")
        print("Starting a new evaluation.")

        return {}

    print("\nExisting checkpoint found.")
    print("Loading previous evaluation progress...")

    with CHECKPOINT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        checkpoint = json.load(file)

    saved_signature = checkpoint.get("dataset_signature")

    if saved_signature != dataset_signature:
        raise ValueError(
            "The evaluation dataset has changed since the checkpoint "
            "was created. Please back up or remove the old checkpoint "
            "before starting a new evaluation."
        )

    results = checkpoint.get("results", [])

    if not isinstance(results, list):
        raise ValueError(
            "Invalid checkpoint: results must be a list."
        )

    print(
        f"Previously saved questions: {len(results)}"
    )

    return {
        result["question_number"]: result
        for result in results
        if isinstance(result, dict)
        and "question_number" in result
    }


# --------------------------------------------------
# RESULT HELPERS
# --------------------------------------------------

def create_question_result(
    question_number: int,
    item: dict,
) -> dict:
    """Create the initial result structure for one question."""

    return {
        "question_number": question_number,
        "question": item["question"],
        "document_id": item["document_id"],
        "expected_pages": item["expected_pages"],
        "retrieved_pages": [],
        "retrieval_metrics": None,
        "generated_answer": None,
        "sources": [],
        "citation_status": None,
        "citation_warning": None,
        "faithfulness": None,
        "status": "pending",
        "generation_error": None,
        "faithfulness_error": None,
        "evidence_passages": [],
    }


def save_final_report(
    dataset: list,
    results: list,
) -> dict:
    """Calculate metrics and save the final evaluation report."""

    total_questions = len(dataset)

    retrieval_precision_scores = []
    retrieval_recall_scores = []
    retrieval_reciprocal_ranks = []
    retrieval_hits = []

    faithfulness_scores = []

    total_supported_claims = 0
    total_unsupported_claims = 0
    total_insufficient_claims = 0
    total_evaluated_claims = 0

    generated_answers = 0
    generation_failures = 0
    faithfulness_evaluation_failures = 0
    completed_evaluations = 0
    abstained_answers = 0

    for result in results:

        # Retrieval metrics
        retrieval_metrics = result.get("retrieval_metrics")

        if retrieval_metrics:

            retrieval_precision_scores.append(
                retrieval_metrics["precision"]
            )

            retrieval_recall_scores.append(
                retrieval_metrics["recall"]
            )

            retrieval_reciprocal_ranks.append(
                retrieval_metrics["reciprocal_rank"]
            )

            retrieval_hits.append(
                retrieval_metrics["hit"]
            )

        # Answer generation metrics
        if result.get("generated_answer") is not None:

            generated_answers += 1

            answer_text = result["generated_answer"].strip().lower()

            if (
                "i cannot provide a reliable answer" in answer_text
                or "insufficient information" in answer_text
                or "i don't have enough information" in answer_text
                or "i do not have enough information" in answer_text
            ):
                abstained_answers += 1

        else:
            generation_failures += 1

        # Faithfulness metrics
        faithfulness_report = result.get("faithfulness")

        if faithfulness_report:

            completed_evaluations += 1

            if faithfulness_report.get("total_claims", 0) > 0:

                score = faithfulness_report.get(
                    "faithfulness_score"
                )

                if score is not None:
                    faithfulness_scores.append(score)

            total_supported_claims += (
                faithfulness_report.get("supported_claims", 0)
            )

            total_unsupported_claims += (
                faithfulness_report.get("unsupported_claims", 0)
            )

            total_insufficient_claims += (
                faithfulness_report.get(
                    "insufficient_evidence_claims", 0
                )
            )

            total_evaluated_claims += (
                faithfulness_report.get("total_claims", 0)
            )

        elif result.get("generated_answer") is not None:
            faithfulness_evaluation_failures += 1

    # Retrieval summary
    retrieval_summary = {
        "total_questions": total_questions,
        "questions_with_retrieval": len(retrieval_hits),
        "hit_rate_at_k": calculate_average(retrieval_hits),
        "precision_at_k": calculate_average(
            retrieval_precision_scores
        ),
        "recall_at_k": calculate_average(
            retrieval_recall_scores
        ),
        "mrr": calculate_average(
            retrieval_reciprocal_ranks
        ),
    }

    # Faithfulness summary
    faithfulness_summary = {
        "questions_with_faithfulness_scores": len(
            faithfulness_scores
        ),
        "completed_evaluations": completed_evaluations,
        "average_faithfulness_score": calculate_average(
            faithfulness_scores
        ),
        "total_claims": total_evaluated_claims,
        "supported_claims": total_supported_claims,
        "unsupported_claims": total_unsupported_claims,
        "insufficient_evidence_claims": (
            total_insufficient_claims
        ),
        "overall_claim_support_ratio": (
            round(
                total_supported_claims / total_evaluated_claims,
                4,
            )
            if total_evaluated_claims > 0
            else None
        ),
    }

    # Execution summary
    execution_summary = {
        "total_questions": total_questions,
        "generated_answers": generated_answers,
        "generation_failures": generation_failures,
        "completed_faithfulness_evaluations": completed_evaluations,
        "faithfulness_evaluation_failures": (
            faithfulness_evaluation_failures
        ),
        "abstained_answers": abstained_answers,
        "remaining_questions": (
            total_questions
            - sum(
                1 for result in results
                if result.get("status") == "completed"
            )
        ),
    }

    final_report = {
        "project": "Enterprise Document Intelligence RAG",
        "evaluation_date": datetime.now().isoformat(
            timespec="seconds"
        ),
        "document_id": settings.apple_document_id,
        "top_k": TOP_K,
        "retrieval_summary": retrieval_summary,
        "faithfulness_summary": faithfulness_summary,
        "execution_summary": execution_summary,
        "results": [
            {
                key: value
                for key, value in result.items()
                if key != "evidence_passages"
            }
            for result in results
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            final_report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    return final_report


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    print("\n==========================================")
    print(" ENTERPRISE RAG FULL EVALUATION")
    print("==========================================")

    if not settings.apple_document_id:
        raise ValueError(
            "APPLE_DOCUMENT_ID is missing from your .env file."
        )

    dataset = load_dataset(DATASET_PATH)

    dataset_signature = get_dataset_signature(dataset)

    print(f"\nDataset loaded: {len(dataset)} questions")
    print(f"Retrieval limit: {TOP_K}")

    # Load previous checkpoint
    saved_results = load_checkpoint(dataset_signature)

    # Initialize components once
    print("\nInitializing evaluation components...")

    retriever = DocumentRetriever()

    generator = AnswerGenerator(
        retriever=retriever
    )

    faithfulness_evaluator = FaithfulnessEvaluator()

    retrieval_evaluator = RAGEvaluator(
        retriever=retriever
    )

    # --------------------------------------------------
    # PROCESS QUESTIONS
    # --------------------------------------------------

    for question_number, item in enumerate(dataset, start=1):

        question = item["question"]
        document_id = item["document_id"]
        expected_pages = item["expected_pages"]

        # Load an existing result or create a new one
        question_result = saved_results.get(
            question_number,
            create_question_result(question_number, item),
        )

        print("\n------------------------------------------")
        print(f"Question {question_number}/{len(dataset)}")
        print("------------------------------------------")
        print(question)

        # Skip questions that are fully completed
        if question_result.get("status") == "completed":

            print("\nThis question is already completed.")
            print("Skipping...")

            continue

        # --------------------------------------------------
        # STEP 1: RETRIEVE EVIDENCE AND GENERATE IF NEEDED
        # --------------------------------------------------

        needs_generation = (
            question_result.get("generated_answer") is None
        )

        needs_evidence = not question_result.get(
            "evidence_passages"
        )

        if needs_generation or needs_evidence:

            try:
                # Retrieve evidence if it is missing.
                if needs_evidence:

                    print("\nRetrieving evidence...")

                    passages = retriever.retrieve(
                        query=question,
                        limit=TOP_K,
                        document_id=document_id,
                    )

                    if not passages:
                        raise RuntimeError(
                            "No relevant passages were retrieved."
                        )

                    question_result["evidence_passages"] = passages
                    question_result["evidence_error"] = None

                    retrieved_pages = [
                        passage["page_number"]
                        for passage in passages
                    ]

                    question_result["retrieved_pages"] = (
                        retrieved_pages
                    )

                    # Calculate retrieval metrics if not already saved.
                    if question_result.get("retrieval_metrics") is None:

                        retrieval_metrics = (
                            retrieval_evaluator.calculate_metrics(
                                retrieved_pages=retrieved_pages,
                                expected_pages=expected_pages,
                                k=TOP_K,
                            )
                        )

                        question_result["retrieval_metrics"] = (
                            retrieval_metrics
                        )

                    print("Retrieved pages:", retrieved_pages)

                else:
                    passages = question_result["evidence_passages"]

                    print(
                        "\nUsing previously saved evidence passages."
                    )

                # Generate only when the answer is missing.
                if needs_generation:

                    print("\nGenerating RAG answer...")

                    answer_result = generator.answer(
                        question=question,
                        limit=TOP_K,
                        document_id=document_id,
                        passages=passages,
                    )

                    generated_answer = answer_result["answer"]

                    question_result["generated_answer"] = (
                        generated_answer
                    )

                    question_result["sources"] = (
                        answer_result.get("sources", [])
                    )

                    question_result["citation_status"] = (
                        answer_result.get("citation_status")
                    )

                    question_result["citation_warning"] = (
                        answer_result.get("citation_warning")
                    )

                    print("\nGenerated Answer:")
                    print(generated_answer)

                else:

                    print(
                        "\nReusing previously generated answer."
                    )

                question_result["generation_error"] = None

                question_result["status"] = "answer_generated"

                saved_results[question_number] = question_result

                # Save answer and evidence immediately.
                save_checkpoint(
                    list(saved_results.values()),
                    dataset_signature,
                )

            except Exception as error:

                if needs_generation:
                    question_result["status"] = "generation_failed"
                    question_result["generation_error"] = str(error)
                else:
                    question_result["status"] = "evidence_retrieval_failed"
                    question_result["evidence_error"] = str(error)

                saved_results[question_number] = question_result

                save_checkpoint(
                    list(saved_results.values()),
                    dataset_signature,
                )

                print("\nERROR:", error)
                print("Continuing with the next question...")

                continue

        else:

            print(
                "\nPreviously generated answer and evidence found."
            )

        # --------------------------------------------------
        # STEP 2: FAITHFULNESS EVALUATION
        # --------------------------------------------------

        if question_result.get("faithfulness") is not None:

            question_result["status"] = "completed"

            saved_results[question_number] = question_result

            continue

        try:

            print("\nEvaluating answer faithfulness...")

            generated_answer = question_result["generated_answer"]

            passages = question_result.get(
                "evidence_passages",
                [],
            )

            if not passages:
                raise RuntimeError(
                    "Saved evidence passages are missing. "
                    "The answer must be regenerated to evaluate faithfulness."
                )

            faithfulness_report = (
                faithfulness_evaluator.evaluate(
                    question=question,
                    generated_answer=generated_answer,
                    passages=passages,
                )
            )

            question_result["faithfulness"] = (
                faithfulness_report
            )

            question_result["faithfulness_error"] = None

            question_result["status"] = "completed"

            print(
                "\nFaithfulness Score:",
                faithfulness_report["faithfulness_score"],
            )

            print(
                "Supported Claims:",
                faithfulness_report["supported_claims"],
            )

            print(
                "Unsupported Claims:",
                faithfulness_report["unsupported_claims"],
            )

            print(
                "Insufficient Evidence Claims:",
                faithfulness_report[
                    "insufficient_evidence_claims"
                ],
            )

        except Exception as error:

            # IMPORTANT:
            # Keep the generated answer.
            # Only mark faithfulness evaluation as failed.

            question_result["status"] = (
                "evaluation_failed"
            )

            question_result["faithfulness_error"] = str(error)

            print("\nFAITHFULNESS EVALUATION ERROR:")
            print(error)

            print(
                "Generated answer has been preserved."
            )

            print(
                "This question can be retried later "
                "without regenerating its answer."
            )

        # Save progress after every question
        saved_results[question_number] = question_result

        save_checkpoint(
            list(saved_results.values()),
            dataset_signature,
        )

    # --------------------------------------------------
    # STEP 3: BUILD FINAL REPORT
    # --------------------------------------------------

    results = [
        saved_results[number]
        for number in sorted(saved_results)
    ]

    final_report = save_final_report(
        dataset=dataset,
        results=results,
    )

    # --------------------------------------------------
    # STEP 4: PRINT FINAL SUMMARY
    # --------------------------------------------------

    retrieval_summary = final_report["retrieval_summary"]
    faithfulness_summary = final_report["faithfulness_summary"]
    execution_summary = final_report["execution_summary"]

    print("\n\n==========================================")
    print("           FINAL EVALUATION")
    print("==========================================")

    print("\nRETRIEVAL METRICS")
    print("------------------------------")

    print(
        "Hit Rate@5:",
        retrieval_summary["hit_rate_at_k"],
    )

    print(
        "Precision@5:",
        retrieval_summary["precision_at_k"],
    )

    print(
        "Recall@5:",
        retrieval_summary["recall_at_k"],
    )

    print(
        "MRR:",
        retrieval_summary["mrr"],
    )

    print("\nFAITHFULNESS METRICS")
    print("------------------------------")

    print(
        "Average Faithfulness:",
        faithfulness_summary["average_faithfulness_score"],
    )

    print(
        "Total Claims:",
        faithfulness_summary["total_claims"],
    )

    print(
        "Supported Claims:",
        faithfulness_summary["supported_claims"],
    )

    print(
        "Unsupported Claims:",
        faithfulness_summary["unsupported_claims"],
    )

    print(
        "Insufficient Evidence:",
        faithfulness_summary["insufficient_evidence_claims"],
    )

    print("\nEXECUTION SUMMARY")
    print("------------------------------")

    print(
        "Generated Answers:",
        execution_summary["generated_answers"],
    )

    print(
        "Generation Failures:",
        execution_summary["generation_failures"],
    )

    print(
        "Completed Faithfulness Evaluations:",
        execution_summary["completed_faithfulness_evaluations"],
    )

    print(
        "Faithfulness Evaluation Failures:",
        execution_summary["faithfulness_evaluation_failures"],
    )

    print(
        "Abstained Answers:",
        execution_summary["abstained_answers"],
    )

    print(
        "Remaining Questions:",
        execution_summary["remaining_questions"],
    )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nCheckpoint saved:")
    print(CHECKPOINT_PATH)

    print("\n==========================================")


if __name__ == "__main__":
    main()
