# 📚 RAG Document Agent

## Building RAG Agents with LLMs — NVIDIA Final Project

A modular Retrieval-Augmented Generation (RAG) system that allows users to upload PDF or DOCX documents, ask questions, and receive grounded answers with citations.

**Powered by:** Grok (xAI) • LangChain • ChromaDB • SentenceTransformers • FastAPI • Gradio

---

## ✨ Features

- **Document Ingestion:** Upload PDF or DOCX files for automatic processing
- **Intelligent Chunking:** RecursiveCharacterTextSplitter with configurable chunk sizes
- **Local Embeddings:** SentenceTransformers (all-MiniLM-L6-v2) — no API calls for embedding
- **Persistent Vector Store:** ChromaDB with disk persistence
- **Grounded Answers:** Responses cite exact page numbers from source documents
- **Conversation History:** Multi-turn chat with session management
- **Guardrails:** Similarity threshold filtering to prevent hallucination
- **Dual Interface:** FastAPI REST API + Gradio Web UI
- **LangServe Integration:** Chain exposed as a LangServe endpoint

---

## 📁 Project Structure

```
Final Project AntiGravity/
├── README.md                   # This file
├── one_page_summary.md         # Design decisions justification
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variables template
├── test_data/                  # Sample test documents
│   └── Smart_Contract_Assistant_Spec.pdf
├── data/
│   └── vectorstore/            # Persistent ChromaDB storage
├── logs/                       # Application logs
├── src/
│   ├── __init__.py
│   ├── app/
│   │   ├── __init__.py
│   │   ├── api.py              # FastAPI backend + LangServe
│   │   └── gradio_app.py       # Gradio frontend
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── ingestion.py        # Document ingestion pipeline
│   │   ├── chunking.py         # Text splitting with metadata
│   │   ├── embeddings.py       # SentenceTransformers embeddings
│   │   ├── vectorstore.py      # ChromaDB operations
│   │   ├── retriever.py        # Similarity search with scoring
│   │   ├── prompts.py          # RAG prompt templates
│   │   ├── chain.py            # LangChain RAG chain (Grok)
│   │   ├── guardrails.py       # Similarity threshold checks
│   │   └── state.py            # Conversation history
│   └── utils/
│       ├── __init__.py
│       ├── config.py           # Pydantic settings (env vars)
│       ├── logging.py          # Centralized logger
│       └── file_parsers.py     # PDF/DOCX text extraction
└── eval/
    ├── qa_sample.json          # Sample Q&A for evaluation
    └── run_eval.py             # Retrieval evaluation script
```

---

## 🚀 Quick Start (Windows)

### Prerequisites

- **Python 3.10+** (tested with 3.10, 3.11, 3.12)
- **Grok API key** from [xAI Console](https://console.x.ai/)

### Step 1: Create Virtual Environment

```cmd
cd "f:\Personal\Career\Nvidia-ITI\Final Project AntiGravity"
python -m venv venv
venv\Scripts\activate
```

### Step 2: Install Dependencies

```cmd
pip install -r requirements.txt
```

### Step 3: Configure Environment

```cmd
copy .env.example .env
```

Then edit `.env` and add your Grok API key:
```
GROK_API_KEY=xai-your-actual-api-key-here
```

### Step 4: Run the Backend (FastAPI)

```cmd
python -m uvicorn src.app.api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at: `http://localhost:8000`

- Swagger docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### Step 5: Run the Frontend (Gradio)

In a **new terminal** (with venv activated):

```cmd
cd "f:\Personal\Career\Nvidia-ITI\Final Project AntiGravity"
venv\Scripts\activate
python -m src.app.gradio_app
```

The Gradio UI will be available at: `http://localhost:7860`

### Step 6: Run Evaluation (Optional)

After ingesting a document:

```cmd
python eval/run_eval.py
```

---

## 🔌 API Endpoints

| Method | Endpoint     | Description                    |
|--------|-------------|--------------------------------|
| GET    | `/health`   | Health check & system status   |
| POST   | `/ingest`   | Upload and ingest a document   |
| POST   | `/chat`     | Ask a question (RAG pipeline)  |
| POST   | `/clear-session` | Clear conversation history |
| *      | `/rag`      | LangServe chain endpoint       |

### Example: cURL Test

**Health Check:**
```cmd
curl http://localhost:8000/health
```

**Ingest a Document:**
```cmd
curl -X POST http://localhost:8000/ingest -F "file=@test_data/Smart_Contract_Assistant_Spec.pdf"
```

**Ask a Question:**
```cmd
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"question\": \"What is this document about?\", \"session_id\": \"test\"}"
```

---

## 🧪 Example Questions

After ingesting a document, try these:

1. "What is the purpose of this document?"
2. "What are the main requirements mentioned?"
3. "What technologies are discussed?"
4. "Summarize the key sections."

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GROK_API_KEY` | *(required)* | xAI Grok API key |
| `GROK_MODEL` | `grok-3-latest` | Grok model name |
| `GROK_BASE_URL` | `https://api.x.ai/v1` | Grok API endpoint |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | SentenceTransformers model |
| `VECTOR_DB_TYPE` | `chroma` | Vector database type |
| `VECTOR_DB_PATH` | `data/vectorstore` | Vector DB persistence path |
| `CHUNK_SIZE` | `1000` | Text chunk size (characters) |
| `CHUNK_OVERLAP` | `200` | Chunk overlap (characters) |
| `RETRIEVAL_K` | `5` | Number of retrieved documents |
| `SIMILARITY_THRESHOLD` | `0.3` | Min similarity score |

---

## 📝 License

This project was created as a final project for the NVIDIA DLI course: "Building RAG Agents with LLMs".
