from pathlib import Path

from app.core.config import settings
from app.ingestion.chunker import create_chunks
from app.ingestion.pipeline import ingest_pdf
from app.retrieval.embeddings import EmbeddingModel

BASE_DIR = Path(__file__).resolve().parents[1]
PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "nvidia"
    / "nvidia_2025_annual_report.pdf"
)

print("=" * 80)
print("LOADING DOCUMENT")
print("=" * 80)

records = ingest_pdf(
    PDF_PATH,
    document_id="nvidia_2025_annual_report.pdf",
)

chunks = create_chunks(records)

print(f"Records : {len(records)}")
print(f"Chunks : {len(chunks)}")

print("\n" + "=" * 80)
print("LOADING EMBEDDING MODEL")
print("=" * 80)

print(
    f"Model: {settings.embedding_model}"
)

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

print("\n" + "=" * 80)
print("EMBEDDING RESULTS")
print("=" * 80)

print(
    f"Chunks: {len(chunks)}"
)

print(
    f"Embeddings: {len(embeddings)}"
)

print(
    f"Vector dimension: {len(embeddings[0])}"
)


print("\nFirst vector:")
print(
    embeddings[0][:10]
)


print("\n" + "=" * 80)
print("QUERY EMBEDDING TEST")
print("=" * 80)

query = (
    "What was NVIDIA's revenue in fiscal 2025?"
)

query_embedding = embedding_model.embed_query(
    query
)

print(
    f"Query: {query}"
)

print(
    f"Query vector dimension: "
    f"{len(query_embedding)}"
)

print(
    "First 10 query values:"
)

print(
    query_embedding[:10]
)