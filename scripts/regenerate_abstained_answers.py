
import json
import shutil
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(
    dotenv_path=PROJECT_ROOT / ".env"
)

import sys
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.retrieval.search import DocumentRetriever
from app.generation.answer_generator import AnswerGenerator
from app.evaluation.rag_evaluator import RAGEvaluator


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "qa_dataset.json"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "full_evaluation_checkpoint.json"
)

TOP_K = 5

# Only regenerate the old citation-validator abstentions.
TARGET_QUESTIONS = [4, 5, 6, 7, 8, 9, 11, 14, 15]


# --------------------------------------------------
# CHECKPOINT HELPERS
# --------------------------------------------------

def save_checkpoint(checkpoint: dict) -> None:
    """Save checkpoint atomically."""

    checkpoint["last_updated"] = datetime.now().isoformat(
        timespec="seconds"
    )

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


def is_old_abstention(answer: str | None) -> bool:
    """Identify answers rejected by the old citation validator."""

    if not answer:
        return True

    return (
        "did not include supporting document citations"
        in answer.lower()
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\n==========================================")
    print(" SELECTIVE ANSWER REGENERATION")
    print("==========================================")

    if not settings.apple_document_id:
        raise ValueError(
            "APPLE_DOCUMENT_ID is missing from .env."
        )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    with CHECKPOINT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        checkpoint = json.load(file)

    results = checkpoint.get("results", [])

    result_map = {
        item["question_number"]: item
        for item in results
    }

    dataset_map = {
        index: item
        for index, item in enumerate(dataset, start=1)
    }

    missing = [
        number
        for number in TARGET_QUESTIONS
        if number not in result_map or number not in dataset_map
    ]

    if missing:
        raise ValueError(
            f"Questions missing from dataset/checkpoint: {missing}"
        )

    # Create a backup before making any changes.
    backup_path = CHECKPOINT_PATH.with_name(
        "full_evaluation_checkpoint_before_regeneration_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".json"
    )

    shutil.copy2(
        CHECKPOINT_PATH,
        backup_path,
    )

    print("\nCheckpoint backup:")
    print(backup_path)

    print("\nInitializing components...")

    retriever = DocumentRetriever()

    generator = AnswerGenerator(
        retriever=retriever
    )

    retrieval_evaluator = RAGEvaluator(
        retriever=retriever
    )

    generated_count = 0
    failed_count = 0
    skipped_count = 0

    # --------------------------------------------------
    # REGENERATE SELECTED QUESTIONS
    # --------------------------------------------------

    for question_number in TARGET_QUESTIONS:

        item = result_map[question_number]
        dataset_item = dataset_map[question_number]

        question = dataset_item["question"]
        document_id = dataset_item["document_id"]
        expected_pages = dataset_item["expected_pages"]

        print("\n" + "=" * 65)
        print(
            f"QUESTION {question_number}/15"
        )
        print(question)
        print("=" * 65)

        # Do not overwrite an answer that has already been corrected.
        if not is_old_abstention(
            item.get("generated_answer")
        ):
            print(
                "\nExisting non-abstention answer found."
            )
            print("Skipping this question.")

            skipped_count += 1
            continue

        try:

            # 1. Retrieve evidence.
            print("\nRetrieving evidence...")

            passages = retriever.retrieve(
                query=question,
                limit=TOP_K,
                document_id=document_id,
            )

            if not passages:
                raise RuntimeError(
                    "No evidence passages retrieved."
                )

            retrieved_pages = [
                passage["page_number"]
                for passage in passages
            ]

            # 2. Calculate retrieval metrics.
            retrieval_metrics = (
                retrieval_evaluator.calculate_metrics(
                    retrieved_pages=retrieved_pages,
                    expected_pages=expected_pages,
                    k=TOP_K,
                )
            )

            # 3. Generate answer using the updated generator.
            print("\nGenerating answer...")

            answer_result = generator.answer(
                question=question,
                limit=TOP_K,
                document_id=document_id,
                passages=passages,
            )

            generated_answer = answer_result.get("answer")

            if not isinstance(generated_answer, str):
                raise RuntimeError(
                    "AnswerGenerator returned an invalid answer."
                )

            # 4. Save answer and evidence immediately.
            item["retrieved_pages"] = retrieved_pages
            item["retrieval_metrics"] = retrieval_metrics

            item["generated_answer"] = generated_answer

            item["sources"] = answer_result.get(
                "sources", []
            )

            item["citation_status"] = answer_result.get(
                "citation_status"
            )

            item["citation_warning"] = answer_result.get(
                "citation_warning"
            )

            item["evidence_passages"] = passages

            item["answer_model"] = answer_result.get(
                "model",
                settings.llm_model,
            )

            item["faithfulness"] = None
            item["faithfulness_error"] = None
            item["generation_error"] = None
            item["evidence_error"] = None
            item["error"] = None

            # Faithfulness will be evaluated separately.
            if (
                "did not include supporting document citations"
                in generated_answer.lower()
            ):
                item["status"] = "generation_abstained"
            else:
                item["status"] = (
                    "answer_generated_pending_evaluation"
                )

            save_checkpoint(checkpoint)

            generated_count += 1

            print("\nGENERATED ANSWER:")
            print(generated_answer)

            print(
                "\nCitation status:",
                item["citation_status"],
            )

            print(
                "Retrieved pages:",
                retrieved_pages,
            )

            print(
                "\nAnswer and evidence saved to checkpoint."
            )

        except Exception as error:

            item["status"] = "generation_failed"
            item["generation_error"] = str(error)

            save_checkpoint(checkpoint)

            failed_count += 1

            print("\nGENERATION FAILED:")
            print(error)

            print(
                "Continuing with the next question..."
            )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n\n==========================================")
    print(" REGENERATION SUMMARY")
    print("==========================================")

    print("Successfully generated:", generated_count)
    print("Generation failures:", failed_count)
    print("Skipped:", skipped_count)
    print("Target questions:", len(TARGET_QUESTIONS))

    print("\nCheckpoint saved:")
    print(CHECKPOINT_PATH)

    print("\nBackup saved:")
    print(backup_path)

    print("\n==========================================")


if __name__ == "__main__":
    main()
