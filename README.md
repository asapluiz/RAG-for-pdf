# PDF RAG Chat

A local RAG (Retrieval-Augmented Generation) chat system. Upload PDFs and ask questions across all of them, powered by Claude.

## Stack

- **Backend**: FastAPI
- **PDF parsing**: pdfplumber + PyPDF2
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (runs locally, free)
- **Vector store**: FAISS (persisted to disk)
- **LLM**: Anthropic Claude (claude-opus-4-6)
- **Frontend**: Single-page HTML/CSS/JS (no framework)

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Anthropic API key

```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3. Run

```bash
uvicorn main:app --reload
```

Then open **http://localhost:8000** in your browser.

## Usage

1. **Upload PDFs** — drag-and-drop or click the upload area in the sidebar.
2. **Ask questions** — type in the chat box; the system retrieves the most relevant chunks from all uploaded files and uses Claude to answer.
3. **Delete files** — click the ✕ button next to any file to remove it from disk and the index.
4. **Clear chat** — the "Clear chat" button resets the conversation history.

## Project Structure

```
.
├── main.py            # FastAPI app & API routes
├── pdf_processor.py   # PDF text extraction & chunking
├── vector_store.py    # FAISS index management & semantic search
├── rag.py             # RAG pipeline (retrieval + Claude call)
├── static/
│   └── index.html     # Frontend UI
├── uploads/           # Uploaded PDF files (created automatically)
├── vector_db/         # FAISS index + metadata (created automatically)
├── requirements.txt
└── .env               # Your API key (not committed)
```
