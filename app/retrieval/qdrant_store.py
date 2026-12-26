
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from app.core.config import settings


class QdrantStore:
    """Handles storage and similarity search in Qdrant."""

    VECTOR_SIZE = 384
    REQUEST_TIMEOUT = 60

    def __init__(self):
        self.client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            timeout=self.REQUEST_TIMEOUT,
        )

        self.collection_name = settings.qdrant_collection

    def ensure_collection(self) -> None:
        """Create the collection if it does not exist."""

        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

        print(
            f"Created Qdrant collection: {self.collection_name}"
        )

    def upsert_chunks(self, chunks, embeddings) -> None:
        """Store document chunks and their embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        points = []

        for chunk, embedding in zip(chunks, embeddings):
            point_id = str(
                uuid5(NAMESPACE_URL, chunk.chunk_id)
            )

            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source": chunk.source,
                "company": chunk.company,
                "year": chunk.year,
                "document_type": chunk.document_type,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "content_type": chunk.content_type,
                "section": chunk.section,
                "subsection": chunk.subsection,
                "metadata": chunk.metadata,
            }

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        print(f"Uploaded {len(points)} points to Qdrant.")

    def search(
        self,
        query_embedding,
        limit: int = 5,
        document_id: str | None = None,
    ):
        """Search for the most relevant document chunks."""

        query_filter = None

        if document_id:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document_id
                        ),
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        return results.points

    def count(self) -> int:
        """Return the number of stored points."""

        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )

        return result.count
