
from app.generation.answer_generator import AnswerGenerator


generator = AnswerGenerator()

questions = [
    "What was NVIDIA's revenue in fiscal 2025?",
    "What was NVIDIA's operating income in fiscal 2025?",
    "What was NVIDIA's revenue in fiscal 2035?",
]

for question in questions:

    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")
    print("=" * 80)

    try:
        result = generator.answer(
            question=question,
            limit=5,
        )

        print("\nANSWER:")
        print(result["answer"])

        print("\nCITATIONS:")

        if result["sources"]:
            for source in result["sources"]:
                print(
                    f"{source['citation']} "
                    f"{source['source']}, "
                    f"page {source['page_number']}"
                )
        else:
            print("No valid citation labels were returned.")

    except Exception as exc:
        print(f"ERROR: {exc}")
