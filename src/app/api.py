"""
FastAPI backend with LangServe integration.
Exposes /health, /ingest, /chat endpoints and a LangServe chain route.
"""

import os
import uuid
import tempfile
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.rag.ingestion import ingest_document
from src.rag.chain import query_rag, get_llm
from src.rag.vectorstore import get_document_count
from src.rag.state import clear_session
from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

# ============================================
# FastAPI App
# ============================================

app = FastAPI(
    title="RAG Agent API",
    description="Retrieval-Augmented Generation Agent powered by Grok (xAI)",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Request/Response Models
# ============================================

class ChatRequest(BaseModel):
    """Chat request model."""
    question: str
    session_id: Optional[str] = "default"


class ChatResponse(BaseModel):
    """Chat response model."""
    answer: str
    citations: list
    scores: list
    avg_score: float
    status: str


class IngestResponse(BaseModel):
    """Ingestion response model."""
    filename: str
    num_pages: int
    num_chunks: int
    status: str
    message: str


class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    vector_db_type: str
    document_count: int
    llm_model: str


# ============================================
# Endpoints
# ============================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        vector_db_type=settings.vector_db_type,
        document_count=get_document_count(),
        llm_model=settings.groq_model,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    """
    Ingest a PDF or DOCX file into the vector store.
    
    Accepts file upload, saves temporarily, processes, and indexes.
    """
    # Validate file extension
    filename = file.filename or "uploaded_file"
    extension = Path(filename).suffix.lower()

    if extension not in (".pdf", ".docx", ".doc"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {extension}. Use .pdf or .docx",
        )

    # Save to temporary file
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, filename)

    try:
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"Received file '{filename}' ({len(content)} bytes)")

        # Run ingestion pipeline
        result = ingest_document(temp_path, clear_existing=True)

        return IngestResponse(**result)

    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Cleanup temp file
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with the RAG agent.
    
    Retrieves relevant document context and generates a grounded answer.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    result = query_rag(
        question=request.question,
        session_id=request.session_id,
    )

    return ChatResponse(
        answer=result["answer"],
        citations=result["citations"],
        scores=[round(s, 4) for s in result["scores"]],
        avg_score=round(result["avg_score"], 4),
        status=result["status"],
    )


@app.post("/clear-session")
async def clear_session_endpoint(session_id: str = "default"):
    """Clear conversation history for a session."""
    clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


# ============================================
# LangServe Integration
# ============================================

def setup_langserve(app: FastAPI):
    """
    Add LangServe routes to the FastAPI app.
    
    Exposes the RAG chain at /rag endpoint.
    """
    try:
        from langserve import add_routes
        from langchain_core.runnables import RunnableLambda
        
        # Create a simple runnable that wraps our RAG query
        def rag_invoke(input_dict):
            question = input_dict.get("question", input_dict.get("input", ""))
            result = query_rag(question=question, session_id="langserve")
            return result["answer"]
        
        rag_runnable = RunnableLambda(rag_invoke)
        
        add_routes(
            app,
            rag_runnable,
            path="/rag",
        )
        logger.info("LangServe routes added at /rag")
    except ImportError:
        logger.warning("LangServe not available, skipping route setup")
    except Exception as e:
        logger.warning(f"Could not setup LangServe: {e}")


# Setup LangServe on import
setup_langserve(app)


# ============================================
# Main entry point
# ============================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.app.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
