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

print(f"Records: {len(records)}")
print(f"Chunks: {len(chunks)}")


print("\n" + "=" * 80)
print("LOADING EMBEDDING MODEL")
print("=" * 80)

print(f"Model: {settings.embedding_model}")

embedding_model = EmbeddingModel(
    settings.embedding_model
)


print("\n" + "=" * 80)
print("GENERATING EMBEDDINGS")
print("=" * 80)

texts = [
    chunk.content
    for chunk in chunks
]

embeddings = embedding_model.embed_documents(
    texts
)

print(
    f"Generated {len(embeddings)} embeddings."
)

print(
    f"Vector dimension: {len(embeddings[0])}"
)


print("\n" + "=" * 80)
print("CONNECTING TO QDRANT")
print("=" * 80)

store = QdrantStore()

store.ensure_collection()


print("\n" + "=" * 80)
print("UPLOADING VECTORS")
print("=" * 80)

store.upsert_chunks(
    chunks=chunks,
    embeddings=embeddings,
)


print("\n" + "=" * 80)
print("QDRANT VERIFICATION")
print("=" * 80)

count = store.count()

print(
    f"Points stored in Qdrant: {count}"
)

print("\nIndexing completed successfully.")