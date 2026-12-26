import json
from pathlib import Path

path = Path("data/evaluation/full_evaluation_checkpoint.json")

data = json.loads(path.read_text(encoding="utf-8"))
results = data["results"]

if isinstance(results, dict):
    records = results.values()
else:
    records = results

target_questions = {4, 5, 6, 7, 8, 9, 11, 14}

for record in records:
    if not isinstance(record, dict):
        continue

    number = record.get("question_number")

    if number not in target_questions:
        continue

    print("\n" + "=" * 75)
    print(f"QUESTION: {number}")
    print("=" * 75)

    print("\nANSWER:")
    print(record.get("generated_answer"))

    print("\nANSWER ORIGIN:")
    print(record.get("answer_origin"))

    report = record.get("faithfulness") or {}

    print("\nDETAILED FAITHFULNESS REPORT:")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    print("\nEVIDENCE PASSAGES:")
    for index, passage in enumerate(
        record.get("evidence_passages") or [], start=1
    ):
        print(
            f"\nPassage [{index}] | "
            f"Page: {passage.get('page_number')} | "
            f"Source: {passage.get('source')}"
        )
        print((passage.get("content") or "")[:700])