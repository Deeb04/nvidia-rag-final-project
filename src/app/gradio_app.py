"""
Gradio frontend for the RAG Agent.
Two-tab interface: Upload & Process documents, and Chat with the agent.
"""

import os
import uuid
import tempfile
from pathlib import Path

import gradio as gr

from src.rag.ingestion import ingest_document
from src.rag.chain import query_rag
from src.rag.state import clear_session
from src.rag.vectorstore import get_document_count
from src.utils.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ============================================
# Upload & Ingestion Logic
# ============================================

def process_document(file):
    """
    Process an uploaded document through the ingestion pipeline.
    
    Args:
        file: Uploaded file from Gradio.
        
    Returns:
        Status message string.
    """
    if file is None:
        return "❌ Please upload a file first."

    try:
        file_path = file.name if hasattr(file, 'name') else str(file)
        filename = Path(file_path).name
        
        logger.info(f"Processing uploaded file: {filename}")
        
        # Run ingestion
        result = ingest_document(file_path, clear_existing=True)

        if result["status"] == "success":
            return (
                f"✅ **Document Processed Successfully!**\n\n"
                f"📄 **File:** {result['filename']}\n"
                f"📑 **Pages extracted:** {result['num_pages']}\n"
                f"🔢 **Chunks indexed:** {result['num_chunks']}\n\n"
                f"You can now switch to the **Chat** tab to ask questions!"
            )
        else:
            return f"❌ **Error:** {result['message']}"

    except Exception as e:
        logger.error(f"Upload processing error: {e}", exc_info=True)
        return f"❌ **Error processing file:** {str(e)}"


# ============================================
# Chat Logic
# ============================================

# Global session ID for Gradio
_gradio_session_id = str(uuid.uuid4())


def chat_response(message, history):
    """
    Process a chat message and return the RAG response.
    
    Args:
        message: User's message string.
        history: List of [user_msg, assistant_msg] pairs.
        
    Returns:
        Assistant's response string.
    """
    global _gradio_session_id

    if not message.strip():
        return "Please enter a question."

    # Check if any documents are indexed
    doc_count = get_document_count()
    if doc_count == 0:
        return (
            "⚠️ No documents have been indexed yet.\n\n"
            "Please go to the **Upload** tab and process a document first."
        )

    try:
        # Query the RAG chain
        result = query_rag(
            question=message,
            session_id=_gradio_session_id,
        )

        return result["answer"]

    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        return f"❌ An error occurred: {str(e)}"


def reset_chat():
    """Reset the chat session."""
    global _gradio_session_id
    clear_session(_gradio_session_id)
    _gradio_session_id = str(uuid.uuid4())
    return [], ""


# ============================================
# Gradio Interface
# ============================================

def create_gradio_app() -> gr.Blocks:
    """
    Create the Gradio interface with Upload and Chat tabs.
    
    Returns:
        Gradio Blocks application.
    """
    with gr.Blocks(
        title="📚 RAG Document Agent",
    ) as demo:

        # Header
        gr.Markdown(
            """
            # 📚 RAG Document Agent
            ### Powered by Grok (xAI) | LangChain | ChromaDB
            
            Upload a PDF or DOCX document and ask questions grounded in its content.
            """,
            elem_classes="main-header",
        )

        with gr.Tabs():
            # ==============================
            # Tab 1: Upload & Process
            # ==============================
            with gr.Tab("📤 Upload Document", id="upload"):
                gr.Markdown(
                    "### Upload a PDF or DOCX file to index for Q&A"
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        file_input = gr.File(
                            label="Select Document",
                            file_types=[".pdf", ".docx", ".doc"],
                            type="filepath",
                        )
                        process_btn = gr.Button(
                            "🔄 Process Document",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column(scale=1):
                        status_output = gr.Markdown(
                            value="Upload a file and click **Process Document** to begin.",
                            label="Status",
                            elem_classes="status-box",
                        )

                process_btn.click(
                    fn=process_document,
                    inputs=[file_input],
                    outputs=[status_output],
                )

            # ==============================
            # Tab 2: Chat
            # ==============================
            with gr.Tab("💬 Chat", id="chat"):
                gr.Markdown(
                    "### Ask questions about your uploaded document"
                )

                chatbot = gr.Chatbot(
                    label="Document Q&A",
                    height=450,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask a question about the uploaded document...",
                        scale=4,
                        lines=1,
                    )
                    send_btn = gr.Button(
                        "Send",
                        variant="primary",
                        scale=1,
                    )

                with gr.Row():
                    clear_btn = gr.Button("🗑️ Clear Chat", size="sm")

                # Chat interaction - using the messages format
                def respond(message, chat_history):
                    if not message.strip():
                        return chat_history, ""
                    
                    # Add user message
                    chat_history = chat_history or []
                    chat_history.append({"role": "user", "content": message})
                    
                    # Get bot response
                    bot_response = chat_response(message, chat_history)
                    chat_history.append({"role": "assistant", "content": bot_response})
                    
                    return chat_history, ""

                send_btn.click(
                    fn=respond,
                    inputs=[msg_input, chatbot],
                    outputs=[chatbot, msg_input],
                )

                msg_input.submit(
                    fn=respond,
                    inputs=[msg_input, chatbot],
                    outputs=[chatbot, msg_input],
                )

                def clear_chat():
                    reset_chat()
                    return [], ""

                clear_btn.click(
                    fn=clear_chat,
                    outputs=[chatbot, msg_input],
                )

        # Footer
        gr.Markdown(
            """
            ---
            *⚠️ Disclaimer: This system provides information based on uploaded documents only. 
            This is not legal advice. Always consult qualified professionals for legal matters.*
            """,
        )

    return demo


# ============================================
# Main entry point
# ============================================

if __name__ == "__main__":
    demo = create_gradio_app()
    demo.launch(
        server_name="0.0.0.0",
        server_port=settings.gradio_port,
        share=False,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="gray",
        ),
        css="""
        .main-header { text-align: center; margin-bottom: 20px; }
        .status-box { padding: 15px; border-radius: 8px; }
        """,
    )
