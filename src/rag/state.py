"""
Conversation state management.
Maintains chat history per session for multi-turn conversations.
"""

from typing import Dict, List, Tuple, Optional
from langchain_core.messages import HumanMessage, AIMessage

from src.utils.logging import get_logger

logger = get_logger(__name__)

# In-memory session storage
_sessions: Dict[str, List[Tuple[str, str]]] = {}


def get_session_history(session_id: str) -> List[Tuple[str, str]]:
    """
    Get conversation history for a session.
    
    Args:
        session_id: Unique session identifier.
        
    Returns:
        List of (question, answer) tuples.
    """
    return _sessions.get(session_id, [])


def add_to_history(session_id: str, question: str, answer: str):
    """
    Add a Q&A pair to the session history.
    
    Args:
        session_id: Unique session identifier.
        question: User's question.
        answer: System's answer.
    """
    if session_id not in _sessions:
        _sessions[session_id] = []

    _sessions[session_id].append((question, answer))
    logger.debug(
        f"Session '{session_id}': {len(_sessions[session_id])} messages"
    )


def get_langchain_history(session_id: str) -> list:
    """
    Get conversation history in LangChain message format.
    
    Args:
        session_id: Unique session identifier.
        
    Returns:
        List of HumanMessage and AIMessage objects.
    """
    history = get_session_history(session_id)
    messages = []

    for question, answer in history:
        messages.append(HumanMessage(content=question))
        messages.append(AIMessage(content=answer))

    return messages


def clear_session(session_id: str):
    """Clear conversation history for a session."""
    if session_id in _sessions:
        del _sessions[session_id]
        logger.info(f"Cleared session: {session_id}")


def clear_all_sessions():
    """Clear all session histories."""
    _sessions.clear()
    logger.info("Cleared all sessions")
