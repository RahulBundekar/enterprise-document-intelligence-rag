
from app.core.config import settings
from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.qdrant_store import QdrantStore


print("=" * 80)
print("INITIALIZING SEARCH")
print("=" * 80)

embedding_model = EmbeddingModel(
    settings.embedding_model
)

store = QdrantStore()

query = "What was NVIDIA's revenue in fiscal 2025?"

print(f"\nQuery: {query}")

query_embedding = embedding_model.embed_query(
    query
)

print(
    f"Query vector dimension: "
    f"{len(query_embedding)}"
)

results = store.search(
    query_embedding=query_embedding,
    limit=5,
)

print("\n" + "=" * 80)
print("SEARCH RESULTS")
print("=" * 80)

for rank, point in enumerate(results, start=1):
    payload = point.payload or {}

    print(f"\nRESULT #{rank}")
    print(f"Score: {point.score:.4f}")
    print(f"Source: {payload.get('source')}")
    print(f"Page: {payload.get('page_number')}")
    print(f"Section: {payload.get('section')}")
    print(f"Content type: {payload.get('content_type')}")
    print("-" * 80)

    content = payload.get("content", "")
    print(content[:1200])