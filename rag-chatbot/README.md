# RAG Chatbot (FastAPI + LangChain + FAISS)

This project is an end-to-end Retrieval-Augmented Generation (RAG) chatbot that lets users upload **PDF** and **TXT** documents, index them with embeddings into a **local FAISS vector database**, and answer questions using **only retrieved context** from those documents.

If the retrieved context is insufficient, the API returns:
`I don’t have enough information from the provided documents.`

---

## RAG Architecture

1. **Document processing**
   - Upload a `.pdf` or `.txt` file
   - Extract text using LangChain document loaders
   - Split text into overlapping chunks:
     - `chunk_size = 500`
     - `chunk_overlap = 50`

2. **Vector indexing (FAISS)**
   - Convert each chunk into an embedding (OpenAI or HuggingFace)
   - Store embeddings in a local FAISS index
   - Persist the index on disk so future runs can reuse it

3. **Retrieval**
   - For each user question, embed the query
   - Perform similarity search in FAISS
   - Retrieve the top `k = 3` most relevant chunks

4. **Response generation**
   - Build a prompt that includes:
     - the user question
     - the retrieved context chunks
   - Use an LLM (OpenAI or Groq) to generate an answer
   - Prompt instruction:
     > "You are a helpful assistant. Answer only from the provided context. If the answer is not found, say you don't know."

If retrieval gating decides the context is not relevant enough, the API returns the required unknown-context message.

---

## Project Structure

- `app.py` - FastAPI main application (API endpoints)
- `rag_pipeline.py` - Core RAG logic (load -> split -> retrieve -> generate)
- `vector_store.py` - Embeddings + FAISS persistence and similarity search
- `utils.py` - Helpers for environment/config, upload validation, saving files
- `data/` - Stores uploaded documents and the persisted FAISS index
- `streamlit_app.py` - Bonus Streamlit UI (upload + chat)
- `requirements.txt` - Python dependencies
- `.env.example` - Environment variable template

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
venv\\Scripts\\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and fill in keys:

```bash
copy .env.example .env
```

Example (OpenAI):
- `LLM_PROVIDER=openai`
- `EMBEDDING_PROVIDER=openai`
- `OPENAI_API_KEY=...`

Example (Groq):
- `LLM_PROVIDER=groq`
- `GROQ_API_KEY=...`

---

## Run the API

```bash
uvicorn app:app --reload
```

Default server:
- `http://localhost:8000`

Health check:

```bash
curl http://localhost:8000/
```

---

## API Usage

### 1) Upload and index a document

```bash
curl -X POST "http://localhost:8000/upload" ^
  -H "accept: application/json" ^
  -F "file=@C:\\path\\to\\your-document.pdf"
```

Expected response:
```json
{
  "status": "indexed",
  "source_filename": "your-document.pdf",
  "saved_path": "data/uploads/upload_<uuid>.pdf",
  "chunks_added": 42
}
```

### 2) Chat with the document corpus

```bash
curl -X POST "http://localhost:8000/chat" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What does the document say about X?\"}"
```

Expected response:
```json
{
  "answer": "..."
}
```

---

## Example Outputs

Assume you upload a PDF containing a section titled **"Installation"**.

1. Question: `How do I install the package?`
   - Typical answer (grounded in retrieved context):
     `Run the installer command described in the Installation section...`

2. Question: `What is the capital of France?`
   - If not found in retrieved chunks, the API returns:
     `I don’t have enough information from the provided documents.`

---

## Bonus: Streamlit UI

Run the Streamlit app:

```bash
streamlit run streamlit_app.py
```

The UI provides:
- Document upload (PDF/TXT)
- A chat interface that calls your FastAPI backend

---

## Notes / Configuration

- Retrieval settings (from `.env`):
  - `TOP_K` (default `3`)
  - `MIN_SIMILARITY_SCORE` (default `0.25`)
  - `SCORE_HIGHER_IS_BETTER` (default `true`)
  - `DISTANCE_STRATEGY` (default `cosine`)

- Supported file types:
  - `.pdf`
  - `.txt`

