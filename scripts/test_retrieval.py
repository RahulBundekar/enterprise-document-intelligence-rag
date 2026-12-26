from pathlib import Path

from app.core.config import settings
from app.ingestion.chunker import create_chunks
from app.ingestion.pipeline import ingest_pdf
from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.qdrant_store import QdrantStore


BASE_DIR = Path(__file__).resolve().parents[1]

PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "nvidia"
    / "nvidia_2025_annual_report.pdf"
)

DOCUMENT_ID = "nvidia_2025_annual_report"


print("=" * 80)
print("PREPARING DOCUMENT")
print("=" * 80)

records = ingest_pdf(
    PDF_PATH,
    document_id=DOCUMENT_ID,
)

chunks = create_chunks(records)

print(f"Records: {len(records)}")
print(f"Chunks: {len(chunks)}")


print("\n" + "=" * 80)
print("LOADING EMBEDDING MODEL")
print("=" * 80)

embedding_model = EmbeddingModel(
    settings.embedding_model
)

store = QdrantStore()


queries = [
    "What was NVIDIA's revenue in fiscal 2025?",
    "What factors contributed to NVIDIA's revenue growth?",
    "What are NVIDIA's major risk factors?",
    "How much did NVIDIA spend on research and development?",
    "What is NVIDIA's business strategy?",
]


for query in queries:

    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    query_embedding = (
        embedding_model.embed_query(query)
    )

    results = store.search(
        query_embedding,
        limit=5,
    )

    for index, result in enumerate(
        results,
        start=1,
    ):

        payload = result.payload

        print("\n" + "-" * 80)

        print(
            f"RESULT #{index}"
        )

        print(
            f"Score: {result.score:.4f}"
        )

        print(
            f"Page: "
            f"{payload.get('page_number')}"
        )

        print(
            f"Section: "
            f"{payload.get('section')}"
        )

        print(
            f"Content type: "
            f"{payload.get('content_type')}"
        )

        content = payload.get(
            "content",
            "",
        )

        print("\nContent:")

        print(
            content[:700]
        )