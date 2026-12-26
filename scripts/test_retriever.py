
from app.retrieval.search import DocumentRetriever


retriever = DocumentRetriever()

query = "What was NVIDIA's revenue in fiscal 2025?"

results = retriever.retrieve(
    query=query,
    limit=3,
)

print(f"\nQuestion: {query}")

for index, result in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print(f"Score: {result['score']:.4f}")
    print(f"Source: {result['source']}")
    print(f"Page: {result['page_number']}")
    print(f"Section: {result['section']}")
    print(f"Content type: {result['content_type']}")
    print(f"Content: {result['content'][:500]}")