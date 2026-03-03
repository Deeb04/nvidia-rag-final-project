"""
RAG Evaluation Script.

Runs retrieval evaluation against sample Q&A pairs:
- Checks if expected page appears in top-K retrieved documents
- Computes retrieval hit rate and average similarity scores
"""

import json
import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.rag.retriever import retrieve_documents
from src.rag.vectorstore import get_document_count
from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger("evaluation")


def load_qa_pairs(qa_file: str = None) -> list:
    """Load Q&A pairs from JSON file."""
    if qa_file is None:
        qa_file = Path(__file__).parent / "qa_sample.json"
    
    with open(qa_file, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_retrieval(qa_pairs: list) -> dict:
    """
    Evaluate retrieval quality against sample Q&A pairs.
    
    Metrics:
    - Retrieval Hit Rate: % of queries where expected page is in top-K
    - Average Similarity: Mean similarity score across all queries
    - Per-query results with details
    """
    results = []
    total_hits = 0
    total_similarity = 0.0
    total_queries = len(qa_pairs)
    
    print("\n" + "=" * 70)
    print("RAG RETRIEVAL EVALUATION")
    print("=" * 70)
    print(f"Total Q&A pairs: {total_queries}")
    print(f"Retrieval K: {settings.retrieval_k}")
    print(f"Similarity Threshold: {settings.similarity_threshold}")
    print("=" * 70 + "\n")
    
    for i, qa in enumerate(qa_pairs, 1):
        question = qa["question"]
        expected_page = qa.get("expected_page")
        category = qa.get("category", "general")
        
        print(f"\n--- Query {i}/{total_queries} [{category}] ---")
        print(f"Q: {question}")
        
        # Retrieve documents
        retrieval = retrieve_documents(question, apply_threshold=False)
        
        # Check if expected page is in retrieved results
        retrieved_pages = []
        hit = False
        
        for doc in retrieval["documents"]:
            page_num = doc.metadata.get("page_number", -1)
            retrieved_pages.append(page_num)
            if expected_page and page_num == expected_page:
                hit = True
        
        if hit:
            total_hits += 1
        
        avg_score = retrieval["avg_score"]
        total_similarity += avg_score
        
        # Print per-query results
        print(f"  Retrieved pages: {retrieved_pages}")
        print(f"  Expected page: {expected_page}")
        print(f"  Hit: {'✅ YES' if hit else '❌ NO'}")
        print(f"  Avg similarity: {avg_score:.4f}")
        print(f"  Scores: {[round(s, 4) for s in retrieval['scores']]}")
        
        results.append({
            "question": question,
            "category": category,
            "expected_page": expected_page,
            "retrieved_pages": retrieved_pages,
            "hit": hit,
            "avg_score": avg_score,
            "scores": retrieval["scores"],
        })
    
    # Compute overall metrics
    hit_rate = total_hits / total_queries if total_queries > 0 else 0.0
    avg_similarity = total_similarity / total_queries if total_queries > 0 else 0.0
    
    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Retrieval Hit Rate:   {hit_rate:.2%} ({total_hits}/{total_queries})")
    print(f"  Average Similarity:   {avg_similarity:.4f}")
    print(f"  Documents in store:   {get_document_count()}")
    print("=" * 70 + "\n")
    
    return {
        "hit_rate": hit_rate,
        "avg_similarity": avg_similarity,
        "total_queries": total_queries,
        "total_hits": total_hits,
        "results": results,
    }


def main():
    """Run the evaluation."""
    # Check if documents are indexed
    doc_count = get_document_count()
    if doc_count == 0:
        print("\n⚠️  No documents indexed in the vector store.")
        print("Please ingest a document first:")
        print("  1. Start the backend: python -m uvicorn src.app.api:app --port 8000")
        print("  2. Upload a document via the /ingest endpoint or Gradio UI")
        print("  3. Then run this evaluation script again.")
        sys.exit(1)
    
    print(f"\n📊 Found {doc_count} document chunks in vector store.")
    
    # Load Q&A pairs
    qa_pairs = load_qa_pairs()
    print(f"📝 Loaded {len(qa_pairs)} evaluation questions.")
    
    # Run evaluation
    metrics = evaluate_retrieval(qa_pairs)
    
    # Save results
    results_file = Path(__file__).parent / "eval_results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        # Make scores JSON-serializable
        serializable = {
            "hit_rate": metrics["hit_rate"],
            "avg_similarity": metrics["avg_similarity"],
            "total_queries": metrics["total_queries"],
            "total_hits": metrics["total_hits"],
            "results": [
                {
                    "question": r["question"],
                    "category": r["category"],
                    "expected_page": r["expected_page"],
                    "retrieved_pages": r["retrieved_pages"],
                    "hit": r["hit"],
                    "avg_score": r["avg_score"],
                    "scores": [float(s) for s in r["scores"]],
                }
                for r in metrics["results"]
            ],
        }
        json.dump(serializable, f, indent=2)
    
    print(f"📁 Results saved to: {results_file}")


if __name__ == "__main__":
    main()
