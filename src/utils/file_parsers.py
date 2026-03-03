"""
File parsing utilities for PDF and DOCX documents.
Extracts text with page-level metadata.
"""

from pathlib import Path
from typing import List, Tuple

from src.utils.logging import get_logger

logger = get_logger(__name__)


def parse_pdf(file_path: str) -> List[Tuple[int, str]]:
    """
    Parse a PDF file and extract text by page.
    
    Args:
        file_path: Path to the PDF file.
        
    Returns:
        List of (page_number, text) tuples (1-indexed page numbers).
    """
    import fitz  # PyMuPDF

    pages = []
    doc = fitz.open(file_path)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            pages.append((page_num + 1, text.strip()))
    
    doc.close()
    logger.info(f"Parsed PDF '{Path(file_path).name}': {len(pages)} pages with text")
    return pages


def parse_docx(file_path: str) -> List[Tuple[int, str]]:
    """
    Parse a DOCX file and extract text.
    
    DOCX files don't have explicit page numbers, so we treat
    each group of paragraphs as a logical page (every ~500 words).
    
    Args:
        file_path: Path to the DOCX file.
        
    Returns:
        List of (page_number, text) tuples.
    """
    from docx import Document

    doc = Document(file_path)
    
    # Collect all paragraph text
    all_text = []
    for para in doc.paragraphs:
        if para.text.strip():
            all_text.append(para.text.strip())
    
    # Group into logical pages (~500 words each)
    pages = []
    current_page_text = []
    current_word_count = 0
    page_num = 1
    
    for para_text in all_text:
        current_page_text.append(para_text)
        current_word_count += len(para_text.split())
        
        if current_word_count >= 500:
            pages.append((page_num, "\n".join(current_page_text)))
            current_page_text = []
            current_word_count = 0
            page_num += 1
    
    # Add remaining text
    if current_page_text:
        pages.append((page_num, "\n".join(current_page_text)))
    
    logger.info(f"Parsed DOCX '{Path(file_path).name}': {len(pages)} logical pages")
    return pages


def parse_file(file_path: str) -> List[Tuple[int, str]]:
    """
    Parse a file based on its extension.
    
    Args:
        file_path: Path to the file.
        
    Returns:
        List of (page_number, text) tuples.
        
    Raises:
        ValueError: If file format is not supported.
    """
    path = Path(file_path)
    extension = path.suffix.lower()
    
    if extension == ".pdf":
        return parse_pdf(file_path)
    elif extension in (".docx", ".doc"):
        return parse_docx(file_path)
    else:
        raise ValueError(
            f"Unsupported file format: '{extension}'. "
            f"Supported formats: .pdf, .docx"
        )
