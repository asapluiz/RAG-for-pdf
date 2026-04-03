import os
from typing import List, Dict

from google import genai
from google.genai import types
from dotenv import load_dotenv
from vector_store import search

load_dotenv()

_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
MODEL = "gemini-2.5-flash"


def answer(question: str, chat_history: List[Dict] = None) -> str:
    """
    Retrieve relevant chunks and generate an answer using Gemini 2.5 Flash.
    chat_history: list of {"role": "user"|"assistant", "content": str}
    """
    chunks = search(question, k=3)

    if not chunks:
        return (
            "No documents have been uploaded yet. "
            "Please upload PDF files first so I can answer questions from them."
        )

    # Build context block from retrieved chunks
    context_parts = []
    seen = set()
    for chunk in chunks:
        key = (chunk["source"], chunk["page"])
        if key not in seen:
            seen.add(key)
            context_parts.append(f"[{chunk['source']}, page {chunk['page']}]\n{chunk['text']}")

    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are a helpful assistant that answers questions strictly based on the provided document excerpts. "
        "Always cite the source file and page number when referencing specific information. "
        "If the answer cannot be found in the excerpts, say so clearly. "
        "Do not make up information.\n\n"
        "DOCUMENT EXCERPTS:\n"
        f"{context}"
    )

    # Convert history to Gemini format
    gemini_history = []
    if chat_history:
        for msg in chat_history[-6:]:
            role = "model" if msg["role"] == "assistant" else "user"
            gemini_history.append(
                types.Content(role=role, parts=[types.Part(text=msg["content"])])
            )

    chat = _client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(system_instruction=system_prompt),
        history=gemini_history,
    )
    response = chat.send_message(question)
    return response.text
