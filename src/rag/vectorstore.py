"""
Vector store management using ChromaDB with persistent storage.
Handles creating, populating, and querying the vector database.
"""

from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

from src.rag.embeddings import get_embedding_model
from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Module-level cache
_vectorstore = None

COLLECTION_NAME = "rag_documents"


def get_vectorstore() -> Chroma:
    """
    Get or create the ChromaDB vector store (cached singleton).
    
    Returns:
        Chroma vector store instance with persistent storage.
    """
    global _vectorstore

    if _vectorstore is None:
        persist_dir = str(settings.vector_db_abs_path)
        logger.info(f"Initializing ChromaDB at: {persist_dir}")

        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedding_model(),
            persist_directory=persist_dir,
        )
        logger.info("ChromaDB initialized successfully")

    return _vectorstore


def add_documents(documents: List[Document]) -> int:
    """
    Add documents to the vector store.
    
    Args:
        documents: List of LangChain Document objects to add.
        
    Returns:
        Number of documents added.
    """
    store = get_vectorstore()
    store.add_documents(documents)
    logger.info(f"Added {len(documents)} documents to vector store")
    return len(documents)


def similarity_search_with_scores(
    query: str, k: int = None
) -> List[Tuple[Document, float]]:
    """
    Perform similarity search and return documents with scores.
    
    Args:
        query: Search query string.
        k: Number of results to return (defaults to config).
        
    Returns:
        List of (Document, similarity_score) tuples.
    """
    k = k or settings.retrieval_k
    store = get_vectorstore()
    results = store.similarity_search_with_relevance_scores(query, k=k)

    for doc, score in results:
        logger.debug(
            f"Score: {score:.4f} | Source: {doc.metadata.get('source', 'unknown')}"
        )

    return results


def clear_vectorstore():
    """Clear all documents from the vector store and reset."""
    global _vectorstore
    
    persist_dir = str(settings.vector_db_abs_path)
    
    # Delete and recreate
    _vectorstore = None
    
    import shutil
    import os
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
        logger.info(f"Cleared vector store at: {persist_dir}")
    
    # Re-initialize
    get_vectorstore()


def get_document_count() -> int:
    """Get the number of documents in the vector store."""
    store = get_vectorstore()
    try:
        collection = store._collection
        return collection.count()
    except Exception:
        return 0
