import os
import shutil
from pathlib import Path
from typing import List

import aiofiles
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

import pdf_processor
import rag
import vector_store

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
Path("static").mkdir(exist_ok=True)

app = FastAPI(title="PDF RAG Chat")
app.mount("/static", StaticFiles(directory="static"), name="static")

# In-memory chat history per session (simple single-session for now)
chat_history: List[dict] = []


# ── Models ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[dict] = []


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    index = Path("static/index.html")
    return HTMLResponse(content=index.read_text(encoding="utf-8"))


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    dest = UPLOAD_DIR / file.filename
    async with aiofiles.open(dest, "wb") as f:
        content = await file.read()
        await f.write(content)

    # Extract and index
    try:
        chunks = pdf_processor.extract_text_from_pdf(str(dest))
    except ValueError as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(e))

    if not chunks:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail="No text could be extracted from this PDF.")

    vector_store.add_chunks(chunks)

    return {
        "filename": file.filename,
        "chunks_indexed": len(chunks),
        "message": f"Successfully indexed {len(chunks)} chunks from '{file.filename}'.",
    }


@app.get("/files")
async def list_files():
    indexed = set(vector_store.list_indexed_files())
    files = []
    for p in sorted(UPLOAD_DIR.iterdir()):
        if p.suffix.lower() == ".pdf":
            files.append({
                "name": p.name,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "indexed": p.name in indexed,
            })
    return {"files": files, "total_chunks": vector_store.get_chunk_count()}


@app.delete("/files/{filename}")
async def delete_file(filename: str):
    dest = UPLOAD_DIR / filename
    if not dest.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    dest.unlink()
    vector_store.delete_chunks_for_file(filename)
    return {"message": f"'{filename}' deleted and removed from index."}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    global chat_history
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # Retrieve sources for display
    sources = vector_store.search(req.message, k=4)
    source_info = [
        {"source": s["source"], "page": s["page"]}
        for s in sources
    ]
    # Deduplicate
    seen = set()
    unique_sources = []
    for s in source_info:
        key = (s["source"], s["page"])
        if key not in seen:
            seen.add(key)
            unique_sources.append(s)

    answer_text = rag.answer(req.message, chat_history)

    chat_history.append({"role": "user", "content": req.message})
    chat_history.append({"role": "assistant", "content": answer_text})

    # Keep history bounded
    if len(chat_history) > 40:
        chat_history = chat_history[-40:]

    return ChatResponse(answer=answer_text, sources=unique_sources)


@app.delete("/chat/history")
async def clear_history():
    global chat_history
    chat_history = []
    return {"message": "Chat history cleared."}
