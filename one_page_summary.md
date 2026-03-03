# One Page Summary — Design Decisions

## Project: RAG Document Agent
**Course:** Building RAG Agents with LLMs (NVIDIA DLI)

---

## Why Grok (xAI) as the LLM?

**Grok** was chosen as the primary LLM for several strategic reasons:

1. **OpenAI-Compatible API:** Grok provides a fully OpenAI-compatible API endpoint (`https://api.x.ai/v1`), making it seamlessly integrable with LangChain's `ChatOpenAI` class. This means zero custom adapter code — just change the base URL and API key.

2. **High-Quality Reasoning:** Grok models (grok-3-latest) deliver strong reasoning and instruction-following capabilities, which are critical for RAG systems that must stay grounded in retrieved context and avoid hallucination.

3. **Cost-Effective:** Compared to GPT-4-class models, Grok offers competitive performance at a lower cost point, making it ideal for development and educational projects.

4. **Fast Inference:** Grok's inference speed is optimized for real-time chat applications, providing responsive answers in the Gradio interface.

5. **Active Development:** As xAI continues to improve Grok, the model benefits from rapid iteration and improvements.

---

## Why ChromaDB as the Vector Database?

**ChromaDB** was selected over FAISS for the following reasons:

1. **Native Persistence:** ChromaDB supports built-in persistent storage to disk (`persist_directory` parameter). Data survives application restarts without any manual serialization, which is critical for a production-like system.

2. **Python-Native:** ChromaDB is written in Python and installs as a simple pip package with no system dependencies. This ensures straightforward setup on Windows, Linux, and macOS.

3. **Metadata Filtering:** ChromaDB natively supports metadata storage and filtering on documents. We leverage this to store and retrieve `filename`, `page_number`, and `chunk_index` — essential for providing accurate citations.

4. **Relevance Scoring:** ChromaDB provides similarity scores alongside retrieved documents, enabling our guardrails system to filter low-confidence results and prevent hallucinated answers.

5. **LangChain Integration:** LangChain provides first-class support for ChromaDB via `langchain-community`, making integration straightforward with `Chroma` class and its `similarity_search_with_relevance_scores` method.

6. **No External Services:** Unlike managed vector databases (Pinecone, Weaviate), ChromaDB runs entirely locally with no network dependencies, making the project fully reproducible.

---

## Why all-MiniLM-L6-v2 as the Embedding Model?

**all-MiniLM-L6-v2** from SentenceTransformers was chosen for embeddings:

1. **Lightweight & Fast:** At only 80MB, this model loads quickly and generates embeddings in milliseconds on CPU. No GPU required, making it accessible on any machine.

2. **Quality Performance:** Despite its compact size, all-MiniLM-L6-v2 achieves strong performance on semantic similarity benchmarks, ranking among the best models in its size class.

3. **384-Dimensional Embeddings:** The 384-dimension output provides a good balance between representation quality and storage efficiency in ChromaDB.

4. **Local Execution:** Unlike API-based embedding services (OpenAI, Cohere), SentenceTransformers runs entirely locally. This means no additional API costs, no rate limits, and no data leaving the local machine.

5. **Wide Adoption:** As one of the most popular SentenceTransformers models, it has extensive documentation, community support, and known-good performance characteristics.

6. **Configurable:** The embedding model is configurable via the `EMBEDDING_MODEL` environment variable, allowing users to swap in larger models (e.g., `all-mpnet-base-v2`) if higher quality is needed.

---

## Architecture Summary

```
User → Gradio UI ─────────────────────────────────────────┐
                                                          │
User → FastAPI (/chat) → Retriever → ChromaDB → Grok LLM │
         │                  ↓                       ↓     │
         │           Guardrails Check          RAG Chain   │
         │                  ↓                       ↓     │
         └──────── Citations + Answer ←── Grounded Output │
```

The system enforces strict grounding: every answer must be traceable to specific pages in the uploaded document, with citations and a legal disclaimer appended automatically.
