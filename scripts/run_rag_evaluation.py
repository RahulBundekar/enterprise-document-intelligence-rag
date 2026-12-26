
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.rag_evaluator import RAGEvaluator


evaluator = RAGEvaluator()

dataset_path = (
    PROJECT_ROOT / "data" / "evaluation" / "qa_dataset.json"
)

report = evaluator.evaluate_retrieval(
    dataset_path=str(dataset_path),
    k=5
)

print("\n========== RAG EVALUATION REPORT ==========")

print("Total Questions:", report["total_questions"])
print("Hit Rate@5:", report["hit_rate_at_k"])
print("Precision@5:", report["precision_at_k"])
print("Recall@5:", report["recall_at_k"])
print("MRR:", report["mrr"])

for result in report["results"]:
    print("\nQuestion:", result["question"])
    print("Expected Pages:", result["expected_pages"])
    print("Retrieved Pages:", result["retrieved_pages"])
    print("First Relevant Rank:", result["first_relevant_rank"])
    print("Hit:", result["hit"])
