
from app.core.config import settings
from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.qdrant_store import QdrantStore


class DocumentRetriever:
    """
    Retrieves relevant document chunks from Qdrant.
    """

    def __init__(self):
        self.embedding_model = EmbeddingModel(
            settings.embedding_model
        )

        self.store = QdrantStore()

    def retrieve(
        self,
        query: str,
        limit: int = 5,
        document_id: str | None = None
    ) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if limit < 1:
            raise ValueError("Limit must be at least 1.")

        query_embedding = self.embedding_model.embed_query(
            query.strip()
        )

        results = self.store.search(
            query_embedding=query_embedding,
            limit=limit,
            document_id=document_id
        )

        passages = []

        for point in results:
            payload = point.payload or {}

            passages.append({
                "score": point.score,
                "content": payload.get("content", ""),
                "source": payload.get("source"),
                "page_number": payload.get("page_number"),
                "section": payload.get("section"),
                "subsection": payload.get("subsection"),
                "content_type": payload.get("content_type"),
                "document_id": payload.get("document_id"),
            })

        return passages