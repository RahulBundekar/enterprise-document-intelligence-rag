
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import settings
from app.generation.answer_generator import AnswerGenerator

generator = AnswerGenerator()

document_id = settings.apple_document_id

questions = [
    "What are Apple's main business activities?",
    "What was Apple's total revenue in fiscal year 2025?",
    "Which product categories contributed to Apple's revenue in 2025?",
    "What digital services does Apple provide?"
]

for question in questions:
    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("=" * 80)

    result = generator.answer(
        question=question,
        limit=5,
        document_id=document_id
    )

    print("\nGENERATED ANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(source)
