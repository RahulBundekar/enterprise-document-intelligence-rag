
import json
from pathlib import Path

report_path = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "evaluation"
    / "full_evaluation_report.json"
)

with report_path.open("r", encoding="utf-8") as file:
    report = json.load(file)

print("\n========== FAILED QUESTIONS ==========\n")

failed = 0

for result in report["results"]:
    if result["error"]:
        failed += 1
        print(f"Question {result['question_number']}:")
        print(result["question"])
        print("Error:", result["error"])
        print("-" * 60)

print(f"\nTotal failed questions: {failed}")

print("\n========== SUCCESSFUL QUESTIONS ==========\n")

for result in report["results"]:
    if result["faithfulness"]:
        faithfulness = result["faithfulness"]
        print(
            f"Q{result['question_number']}: "
            f"Faithfulness = {faithfulness['faithfulness_score']}"
        )
