import json
from pathlib import Path

from app.retrieval.search import DocumentRetriever


class RAGEvaluator:

    def __init__(self, retriever=None):
        self.retriever = retriever or DocumentRetriever()

    # --------------------------------------------------
    # 1. Load Evaluation Dataset
    # --------------------------------------------------
    def load_dataset(self, dataset_path: str) -> list:

        path = Path(dataset_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Evaluation dataset not found: {path}"
            )

        with path.open("r", encoding="utf-8") as file:
            dataset = json.load(file)

        if not isinstance(dataset, list):
            raise ValueError(
                "Evaluation dataset must be a JSON list."
            )

        return dataset

    # --------------------------------------------------
    # 2. Calculate Retrieval Metrics
    # --------------------------------------------------
    def calculate_metrics(
        self,
        retrieved_pages: list,
        expected_pages: list,
        k: int = 5
    ) -> dict:

        if k < 1:
            raise ValueError("k must be at least 1.")

        retrieved = retrieved_pages[:k]
        expected = set(expected_pages)

        if not expected:
            raise ValueError(
                "Expected pages cannot be empty."
            )

        # Find relevant pages in retrieved results
        relevant_pages = set(retrieved) & expected

        # Metric 1: Precision@K
        precision = len(relevant_pages) / k

        # Metric 2: Recall@K
        recall = len(relevant_pages) / len(expected)

        # Metric 3: Reciprocal Rank
        reciprocal_rank = 0

        for rank, page in enumerate(retrieved, start=1):

            if page in expected:
                reciprocal_rank = 1 / rank
                break

        # Metric 4: Hit Rate
        hit = 1 if relevant_pages else 0

        return {
            "precision": precision,
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
            "hit": hit
        }

    # --------------------------------------------------
    # 3. Evaluate Retrieval Performance
    # --------------------------------------------------
    def evaluate_retrieval(
        self,
        dataset_path: str,
        k: int = 5
    ) -> dict:

        if k < 1:
            raise ValueError("k must be at least 1.")

        dataset = self.load_dataset(dataset_path)

        if not dataset:
            raise ValueError(
                "Evaluation dataset is empty."
            )

        total_questions = len(dataset)

        hits = 0
        reciprocal_ranks = []
        precision_scores = []
        recall_scores = []

        results = []

        # Evaluate each question
        for item in dataset:

            question = item["question"]
            document_id = item["document_id"]
            expected_pages = set(item["expected_pages"])

            if not expected_pages:
                raise ValueError(
                    f"No expected pages defined for: {question}"
                )

            # Retrieve relevant passages from Qdrant
            passages = self.retriever.retrieve(
                query=question,
                limit=k,
                document_id=document_id
            )

            # Extract page numbers
            retrieved_pages = [
                passage["page_number"]
                for passage in passages
            ]

            # Calculate metrics for this question
            metrics = self.calculate_metrics(
                retrieved_pages=retrieved_pages,
                expected_pages=list(expected_pages),
                k=k
            )

            # Collect metric values
            hits += metrics["hit"]

            reciprocal_ranks.append(
                metrics["reciprocal_rank"]
            )

            precision_scores.append(
                metrics["precision"]
            )

            recall_scores.append(
                metrics["recall"]
            )

            # Find first relevant rank
            first_relevant_rank = (
                1 / metrics["reciprocal_rank"]
                if metrics["reciprocal_rank"] > 0
                else None
            )

            # Store individual question results
            results.append({
                "question": question,
                "expected_pages": sorted(expected_pages),
                "retrieved_pages": retrieved_pages,
                "first_relevant_rank": first_relevant_rank,
                "hit": bool(metrics["hit"]),
                "precision": round(metrics["precision"], 4),
                "recall": round(metrics["recall"], 4),
                "reciprocal_rank": round(
                    metrics["reciprocal_rank"], 4
                )
            })

        # Calculate average metrics
        hit_rate = hits / total_questions

        mean_precision = (
            sum(precision_scores) / total_questions
        )

        mean_recall = (
            sum(recall_scores) / total_questions
        )

        mrr = (
            sum(reciprocal_ranks) / total_questions
        )

        # Final evaluation report
        return {
            "total_questions": total_questions,
            "hit_rate_at_k": round(hit_rate, 4),
            "precision_at_k": round(mean_precision, 4),
            "recall_at_k": round(mean_recall, 4),
            "mrr": round(mrr, 4),
            "results": results
        }
