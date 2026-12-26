from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    """
    Wrapper around the Sentence Transformers embedding model
    """

    def __init__(
            self,
            model_name: str,
    ):
        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name,
            local_files_only=True
        )

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return embeddings.tolist()

    def embed_query(
            self,
            query: str,
    ) -> list[float]:

        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
        )

        return embedding.tolist()