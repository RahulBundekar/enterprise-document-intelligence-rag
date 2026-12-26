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
print("LOADING DOCUMENT")
print("=" * 80)

records = ingest_pdf(
    PDF_PATH,
    document_id=DOCUMENT_ID,
)

chunks = create_chunks(records)

print(f"Records : {len(records)}")
print(f"Chunks  : {len(chunks)}")


print("\n" + "=" * 80)
print("LOADING EMBEDDING MODEL")
print("=" * 80)

embedding_model = EmbeddingModel(
    settings.embedding_model
)

print(
    f"Model: {settings.embedding_model}"
)


print("\n" + "=" * 80)
print("GENERATING DOCUMENT EMBEDDINGS")
print("=" * 80)

texts = [
    chunk.content
    for chunk in chunks
]

embeddings = embedding_model.embed_documents(
    texts
)

print(
    f"Generated embeddings: "
    f"{len(embeddings)}"
)

print(
    f"Vector dimension: "
    f"{len(embeddings[0])}"
)


print("\n" + "=" * 80)
print("CONNECTING TO QDRANT")
print("=" * 80)

store = QdrantStore()

store.ensure_collection()

print(
    f"Collection: "
    f"{settings.qdrant_collection}"
)


print("\n" + "=" * 80)
print("UPLOADING CHUNKS")
print("=" * 80)

store.upsert_chunks(
    chunks,
    embeddings,
)

print(
    f"Points in collection: "
    f"{store.count()}"
)


print("\n" + "=" * 80)
print("SEMANTIC SEARCH TEST")
print("=" * 80)

query = (
    "What was NVIDIA's revenue "
    "in fiscal 2025?"
)

print(f"Query: {query}")

query_embedding = (
    embedding_model.embed_query(query)
)

results = store.search(
    query_embedding,
    limit=5,
)


print("\n" + "=" * 80)
print("SEARCH RESULTS")
print("=" * 80)

for index, result in enumerate(
    results,
    start=1,
):

    payload = result.payload

    print("\n" + "-" * 80)

    print(
        f"Result #{index}"
    )

    print(
        f"Score: "
        f"{result.score:.4f}"
    )

    print(
        f"Source: "
        f"{payload.get('source')}"
    )

    print(
        f"Page: "
        f"{payload.get('page_number')}"
    )

    print(
        f"Content type: "
        f"{payload.get('content_type')}"
    )

    print(
        f"Section: "
        f"{payload.get('section')}"
    )

    print(
        f"Subsection: "
        f"{payload.get('subsection')}"
    )

    print("\nContent:")

    print(
        payload.get("content", "")[:1000]
    )