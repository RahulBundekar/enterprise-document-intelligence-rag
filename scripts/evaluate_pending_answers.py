import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import sys

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.faithfulness_evaluator import FaithfulnessEvaluator


CHECKPOINT_PATH = Path(
    "data/evaluation/full_evaluation_checkpoint.json"
)

TARGET_QUESTIONS = {
    2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15
}

MODEL_NAME = "llama3.2:3b"


def get_question_number(record, fallback=None):
    value = record.get("question_number", fallback)
    digits = "".join(char for char in str(value) if char.isdigit())

    return int(digits) if digits else None


def get_records(results):
    if isinstance(results, dict):
        return list(results.items())

    if isinstance(results, list):
        return list(enumerate(results))

    raise TypeError("Checkpoint 'results' must be a dictionary or list.")


def save_checkpoint(data):
    temporary_path = CHECKPOINT_PATH.with_suffix(".json.tmp")

    temporary_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    temporary_path.replace(CHECKPOINT_PATH)


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = json.loads(
        CHECKPOINT_PATH.read_text(encoding="utf-8")
    )

    results = checkpoint.get("results")

    if not isinstance(results, (dict, list)):
        raise TypeError("Invalid checkpoint results structure.")

    # Preserve the original checkpoint before evaluation.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    backup_path = CHECKPOINT_PATH.with_name(
        f"full_evaluation_checkpoint_before_faithfulness_{timestamp}.json"
    )

    shutil.copy2(CHECKPOINT_PATH, backup_path)

    print(f"Backup created: {backup_path}")

    evaluator = FaithfulnessEvaluator()
    evaluator.model = MODEL_NAME

    print(f"\nFaithfulness evaluator model: {evaluator.model}")
    print("Starting targeted evaluation...\n")

    evaluated = 0
    skipped = 0
    failed = 0

    for key, record in get_records(results):

        if not isinstance(record, dict):
            continue

        question_number = get_question_number(record, key)

        if question_number not in TARGET_QUESTIONS:
            continue

        # Avoid evaluating an answer that already has a saved report.
        if record.get("faithfulness"):
            print(f"Q{question_number}: already evaluated; skipped.")
            skipped += 1
            continue

        question = record.get("question")
        answer = record.get("generated_answer")
        passages = record.get("evidence_passages") or []

        if not question or not answer or not passages:
            print(
                f"Q{question_number}: missing question, answer, "
                "or evidence passages. Skipped."
            )
            skipped += 1
            continue

        print(
            f"\nEvaluating Q{question_number} "
            f"({len(passages)} evidence passages)..."
        )

        try:
            report = evaluator.evaluate(
                question,
                answer,
                passages
            )

            if not isinstance(report, dict):
                raise TypeError(
                    "Evaluator did not return a dictionary."
                )

            if "faithfulness_score" not in report:
                raise ValueError(
                    "Evaluation report has no faithfulness_score."
                )

            record["faithfulness"] = report
            record["faithfulness_model"] = MODEL_NAME
            record["faithfulness_evaluated_at"] = (
                datetime.now(timezone.utc).isoformat()
            )
            record["faithfulness_status"] = "completed"
            record["status"] = "completed"

            record.pop("faithfulness_error", None)

            # Save immediately after each successful evaluation.
            save_checkpoint(checkpoint)

            print(
                f"Q{question_number}: SUCCESS | "
                f"Score: {report.get('faithfulness_score')} | "
                f"Supported: {report.get('supported_claims')} | "
                f"Unsupported: {report.get('unsupported_claims')}"
            )

            evaluated += 1

        except Exception as error:
            record["faithfulness_error"] = str(error)
            record["faithfulness_model"] = MODEL_NAME
            record["faithfulness_status"] = "failed"

            # Preserve the answer and save the error.
            save_checkpoint(checkpoint)

            print(f"Q{question_number}: FAILED | {error}")

            failed += 1

    print("\n" + "=" * 45)
    print("TARGETED FAITHFULNESS EVALUATION SUMMARY")
    print("=" * 45)
    print(f"Successfully evaluated: {evaluated}")
    print(f"Skipped:                {skipped}")
    print(f"Failed:                 {failed}")
    print(f"Model:                  {MODEL_NAME}")
    print(f"Checkpoint:             {CHECKPOINT_PATH}")
    print(f"Backup:                 {backup_path}")
    print("=" * 45)


if __name__ == "__main__":
    main()