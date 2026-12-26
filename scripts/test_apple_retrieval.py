import sys
from pathlib import Path

# Get project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python import path
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

from app.core.config import settings
from app.retrieval.search import DocumentRetriever

# Initialize retriever
retriever = DocumentRetriever()

# Read Apple document ID from .env
document_id = settings.apple_document_id

if not document_id:
    raise ValueError("APPLE_DOCUMENT_ID is missing from .env")

questions = [
    "What products does Apple design and manufacture?",
    "What digital services does Apple provide?",
    "What were Apple's financial performance highlights in fiscal 2025?",
    "What are Apple's main business activities?"
]

for question in questions:
    print("\n" + "=" * 80)
    print("QUESTION:", question)
    print("=" * 80)

    results = retriever.retrieve(
        query=question,
        limit=5,
        document_id=document_id
    )

    for index, result in enumerate(results, start=1):
        print(f"\n[{index}]")
        print("Score:", result["score"])
        print("Page:", result["page_number"])
        print("Type:", result["content_type"])
        print("Content:")
        print(result["content"])
