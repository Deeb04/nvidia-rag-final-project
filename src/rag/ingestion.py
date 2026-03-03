"""
Document ingestion pipeline.
Orchestrates: file parsing → chunking → embedding → vector store insertion.
"""

from pathlib import Path
from typing import Dict

from src.utils.file_parsers import parse_file
from src.rag.chunking import create_chunks
from src.rag.vectorstore import add_documents, clear_vectorstore
from src.utils.logging import get_logger

logger = get_logger(__name__)


def ingest_document(file_path: str, clear_existing: bool = True) -> Dict:
    """
    Ingest a document into the vector store.
    
    Pipeline:
    1. Parse the file (PDF or DOCX)
    2. Split into chunks with metadata
    3. Add chunks to the vector store
    
    Args:
        file_path: Path to the document file.
        clear_existing: Whether to clear existing documents first.
        
    Returns:
        Dictionary with ingestion results:
        - filename: Name of the ingested file
        - num_pages: Number of pages extracted
        - num_chunks: Number of chunks created
        - status: "success" or "error"
        - message: Status message
    """
    filename = Path(file_path).name
    logger.info(f"Starting ingestion of '{filename}'")

    try:
        # Step 1: Parse the file
        logger.info("Step 1/3: Parsing document...")
        pages = parse_file(file_path)

        if not pages:
            return {
                "filename": filename,
                "num_pages": 0,
                "num_chunks": 0,
                "status": "error",
                "message": "No text content found in the document.",
            }

        # Step 2: Clear existing data if requested
        if clear_existing:
            logger.info("Clearing existing vector store...")
            clear_vectorstore()

        # Step 3: Create chunks
        logger.info("Step 2/3: Creating chunks...")
        chunks = create_chunks(pages, filename)

        # Step 4: Add to vector store
        logger.info("Step 3/3: Adding to vector store...")
        num_added = add_documents(chunks)

        result = {
            "filename": filename,
            "num_pages": len(pages),
            "num_chunks": num_added,
            "status": "success",
            "message": (
                f"Successfully ingested '{filename}': "
                f"{len(pages)} pages, {num_added} chunks indexed."
            ),
        }
        logger.info(result["message"])
        return result

    except Exception as e:
        error_msg = f"Error ingesting '{filename}': {str(e)}"
        logger.error(error_msg, exc_info=True)
        return {
            "filename": filename,
            "num_pages": 0,
            "num_chunks": 0,
            "status": "error",
            "message": error_msg,
        }
