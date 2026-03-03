"""
Document retriever with similarity scoring and threshold filtering.
Retrieves relevant documents from the vector store for a given query.
"""

from typing import List, Dict, Any

from langchain_core.documents import Document

from src.rag.vectorstore import similarity_search_with_scores
from src.rag.guardrails import check_similarity_threshold
from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


def retrieve_documents(
    query: str,
    k: int = None,
    apply_threshold: bool = True,
) -> Dict[str, Any]:
    """
    Retrieve relevant documents for a query with scoring.
    
    Args:
        query: User's question.
        k: Number of documents to retrieve.
        apply_threshold: Whether to filter by similarity threshold.
        
    Returns:
        Dictionary with:
        - documents: List of relevant Document objects
        - scores: List of similarity scores
        - citations: Formatted citation strings
        - above_threshold: Whether results pass the similarity threshold
        - avg_score: Average similarity score
    """
    k = k or settings.retrieval_k
    
    # Perform similarity search
    results = similarity_search_with_scores(query, k=k)

    if not results:
        logger.warning(f"No results found for query: '{query[:100]}...'")
        return {
            "documents": [],
            "scores": [],
            "citations": [],
            "above_threshold": False,
            "avg_score": 0.0,
        }

    documents = [doc for doc, _ in results]
    scores = [score for _, score in results]
    avg_score = sum(scores) / len(scores) if scores else 0.0

    # Log retrieval scores
    logger.info(f"Query: '{query[:80]}...'")
    for i, (doc, score) in enumerate(results):
        source = doc.metadata.get("source", "unknown")
        logger.info(f"  Result {i+1}: score={score:.4f} | {source}")
    logger.info(f"  Average score: {avg_score:.4f}")

    # Check similarity threshold
    above_threshold = True
    if apply_threshold:
        above_threshold = check_similarity_threshold(scores)

    # Build citations
    citations = _build_citations(documents)

    return {
        "documents": documents,
        "scores": scores,
        "citations": citations,
        "above_threshold": above_threshold,
        "avg_score": avg_score,
    }


def _build_citations(documents: List[Document]) -> List[str]:
    """
    Build formatted citation strings from retrieved documents.
    
    Args:
        documents: List of retrieved Document objects.
        
    Returns:
        List of unique citation strings.
    """
    seen = set()
    citations = []

    for doc in documents:
        filename = doc.metadata.get("filename", "Unknown")
        page_num = doc.metadata.get("page_number", "N/A")
        citation = f"{filename}, Page {page_num}"

        if citation not in seen:
            seen.add(citation)
            citations.append(citation)

    return citations
