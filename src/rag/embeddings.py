"""
Embedding model configuration using SentenceTransformers via LangChain.
Provides a local embedding model for creating document and query embeddings.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings

from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Module-level cache for embedding model
_embedding_model = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Get the configured embedding model (cached singleton).
    
    Returns:
        HuggingFaceEmbeddings instance.
    """
    global _embedding_model

    if _embedding_model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("Embedding model loaded successfully")

    return _embedding_model
