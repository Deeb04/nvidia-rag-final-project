"""
RAG chain using LangChain with Grok API (xAI).
Combines retriever + prompt + LLM into a complete RAG pipeline.
"""

from typing import Dict, Any

from langchain_groq import ChatGroq

from src.rag.retriever import retrieve_documents
from src.rag.prompts import RAG_PROMPT
from src.rag.guardrails import get_refusal_message
from src.rag.state import add_to_history, get_langchain_history
from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Module-level LLM cache
_llm = None


def get_llm() -> ChatGroq:
    """
    Get the configured Groq LLM (cached singleton).
    
    Returns:
        ChatGroq instance configured for Groq API.
    """
    global _llm

    if _llm is None:
        logger.info(
            f"Initializing Groq LLM: model={settings.groq_model}"
        )
        _llm = ChatGroq(
            model_name=settings.groq_model,
            groq_api_key=settings.groq_api_key,
            temperature=0.1,
            max_tokens=1024,
        )
        logger.info("Groq LLM initialized successfully")

    return _llm


def query_rag(
    question: str,
    session_id: str = "default",
) -> Dict[str, Any]:
    """
    Execute a RAG query: retrieve → check guardrails → generate answer.
    
    Args:
        question: User's question.
        session_id: Session ID for conversation history.
        
    Returns:
        Dictionary with:
        - answer: Generated answer text
        - citations: List of citation strings
        - scores: Retrieval similarity scores
        - avg_score: Average similarity score
        - status: "success", "no_context", or "error"
    """
    try:
        # Step 1: Retrieve relevant documents
        logger.info(f"RAG query: '{question[:80]}...'")
        retrieval = retrieve_documents(question)

        # Step 2: Check guardrails
        if not retrieval["documents"] or not retrieval["above_threshold"]:
            refusal = get_refusal_message()
            add_to_history(session_id, question, refusal)
            return {
                "answer": refusal,
                "citations": [],
                "scores": retrieval["scores"],
                "avg_score": retrieval["avg_score"],
                "status": "no_context",
            }

        # Step 3: Build context from retrieved documents
        context = "\n\n---\n\n".join(
            [doc.page_content for doc in retrieval["documents"]]
        )
        citations_text = "\n".join(
            [f"- {cite}" for cite in retrieval["citations"]]
        )

        # Step 4: Get conversation history
        chat_history = get_langchain_history(session_id)

        # Step 5: Generate answer using LLM
        llm = get_llm()
        prompt = RAG_PROMPT.format_messages(
            context=context,
            citations=citations_text,
            chat_history=chat_history,
            question=question,
        )

        response = llm.invoke(prompt)
        answer = response.content

        # Step 6: Save to history
        add_to_history(session_id, question, answer)

        logger.info("RAG query completed successfully")
        return {
            "answer": answer,
            "citations": retrieval["citations"],
            "scores": retrieval["scores"],
            "avg_score": retrieval["avg_score"],
            "status": "success",
        }

    except Exception as e:
        error_msg = f"Error processing query: {str(e)}"
        logger.error(error_msg, exc_info=True)
        return {
            "answer": f"An error occurred while processing your question: {str(e)}",
            "citations": [],
            "scores": [],
            "avg_score": 0.0,
            "status": "error",
        }
