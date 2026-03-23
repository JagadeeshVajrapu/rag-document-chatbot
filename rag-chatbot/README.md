# RAG Chatbot

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.34+-red.svg)](https://streamlit.io/)

A professional Retrieval-Augmented Generation (RAG) chatbot built with FastAPI, LangChain, and FAISS. Upload documents (PDF/TXT), index them locally, and get accurate answers based solely on your uploaded content.

## Features

- **Document Upload**: Support for PDF and TXT files
- **Local Vector Storage**: FAISS-based indexing with persistent storage
- **Flexible Embeddings**: Choose between OpenAI or HuggingFace embeddings
- **LLM Integration**: Powered by OpenAI GPT or Groq models
- **Contextual Responses**: Answers based only on retrieved document context
- **Web UI**: Bonus Streamlit interface for easy interaction
- **API-First Design**: RESTful API with FastAPI for integrations

## Architecture

1. **Document Processing**: Extract and chunk text from uploaded files
2. **Vector Indexing**: Generate embeddings and store in FAISS
3. **Retrieval**: Similarity search for relevant context
4. **Generation**: LLM generates responses using retrieved context

## Project Structure

```
rag-chatbot/
├── app.py                 # FastAPI application
├── rag_pipeline.py        # Core RAG logic
├── vector_store.py        # FAISS vector operations
├── utils.py               # Utility functions
├── streamlit_app.py       # Streamlit web UI
├── requirements.txt       # Dependencies
├── .env.example           # Environment template
├── data/                  # Uploaded files and FAISS index
└── README.md
```

## Installation

### Prerequisites
- Python 3.8+
- API keys for OpenAI or Groq

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/rag-chatbot.git
   cd rag-chatbot
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your API keys:
   ```env
   LLM_PROVIDER=openai  # or groq
   EMBEDDING_PROVIDER=openai  # or huggingface
   OPENAI_API_KEY=your_openai_key
   GROQ_API_KEY=your_groq_key
   ```

## Usage

### Running the API
```bash
uvicorn app:app --reload
```
Visit `http://localhost:8000/docs` for interactive API documentation.

### Running the Streamlit App
```bash
streamlit run streamlit_app.py
```
Access the web interface at `http://localhost:8501`.

### API Endpoints
- `GET /` - Health check
- `POST /upload` - Upload a document
- `POST /chat` - Ask a question

## Configuration

- **Chunk Size**: 500 characters with 50 overlap
- **Top K Retrieval**: 3 most similar chunks
- **Embeddings**: OpenAI `text-embedding-ada-002` or HuggingFace local models
- **LLMs**: OpenAI GPT models or Groq

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.



