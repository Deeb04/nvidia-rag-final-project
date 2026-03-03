"""
Document chunking using LangChain's RecursiveCharacterTextSplitter.
Attaches metadata (filename, page_number, chunk_index) to each chunk.
"""

from typing import List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


def create_chunks(
    pages: List[Tuple[int, str]],
    filename: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    Split page texts into smaller chunks with metadata.
    
    Args:
        pages: List of (page_number, text) tuples from file parsing.
        filename: Original filename for metadata.
        chunk_size: Size of each chunk (defaults to config).
        chunk_overlap: Overlap between chunks (defaults to config).
        
    Returns:
        List of LangChain Document objects with metadata.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks = []
    chunk_index = 0

    for page_number, page_text in pages:
        # Split this page's text into chunks
        texts = splitter.split_text(page_text)

        for text in texts:
            doc = Document(
                page_content=text,
                metadata={
                    "filename": filename,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "source": f"{filename} (Page {page_number})",
                },
            )
            all_chunks.append(doc)
            chunk_index += 1

    logger.info(
        f"Created {len(all_chunks)} chunks from '{filename}' "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})"
    )
    return all_chunks
