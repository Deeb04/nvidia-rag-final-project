"""
Guardrails for the RAG system.
Prevents hallucination and ensures quality responses.
"""

from typing import List

from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


def check_similarity_threshold(scores: List[float]) -> bool:
    """
    Check if retrieval scores meet the minimum similarity threshold.
    
    Uses the best (highest) score among retrieved documents.
    
    Args:
        scores: List of similarity scores from retrieval.
        
    Returns:
        True if at least one score meets the threshold, False otherwise.
    """
    if not scores:
        logger.warning("No scores to check against threshold")
        return False

    best_score = max(scores)
    threshold = settings.similarity_threshold

    if best_score < threshold:
        logger.warning(
            f"Best similarity score ({best_score:.4f}) is below "
            f"threshold ({threshold}). Refusing to answer."
        )
        return False

    logger.info(
        f"Similarity check passed: best_score={best_score:.4f}, "
        f"threshold={threshold}"
    )
    return True


def get_refusal_message() -> str:
    """
    Get the standard refusal message when guardrails are triggered.
    
    Returns:
        Formatted refusal message.
    """
    return (
        "I'm sorry, but I couldn't find sufficiently relevant information "
        "in the uploaded document to answer your question confidently.\n\n"
        "The similarity scores of the retrieved passages were below the "
        "required threshold, which means the document may not contain "
        "information related to your question.\n\n"
        "Please try:\n"
        "- Rephrasing your question\n"
        "- Asking about topics covered in the uploaded document\n\n"
        "⚠️ Disclaimer: This is not legal advice."
    )
