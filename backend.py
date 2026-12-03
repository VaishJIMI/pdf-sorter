import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Dict, Any

import fitz  # PyMuPDF
import faiss
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import requests

# ------------------------------------------------------------
# PDF RAG chatbot: extraction -> chunking -> embeddings -> FAISS
# -> retrieve top chunks -> LLM answer with page citations.
# ------------------------------------------------------------

app = FastAPI(title="PDF Chatbot API", version="1.0")

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
TOP_K = int(os.getenv("TOP_K", "5"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Choose "groq" or "ollama".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# In-memory storage for a simple local demonstration.
chunks: List[Dict[str, Any]] = []
vector_index = None
chat_history: List[Dict[str, str]] = []


class AskRequest(BaseModel):
    question: str


def extract_pdf_pages(pdf_path: str, file_name: str) -> List[Dict[str, Any]]:
    """Extract text page by page and preserve the original page number."""
    pages = []
    try:
        document = fitz.open(pdf_path)
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({
                    "text": text,
                    "file_name": file_name,
                    "page_number": page_number,
                })
        document.close()
    except Exception as exc:
        raise ValueError(f"Could not read {file_name}: {exc}") from exc
    return pages


def split_into_chunks(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Split each page into overlapping chunks; never mix page metadata."""
    output = []
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)

    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                output.append({
                    "text": piece,
                    "file_name": page["file_name"],
                    "page_number": page["page_number"],
                })
            start += step
    return output


def rebuild_vector_store() -> None:
    """Embed all chunks and build a FAISS cosine-similarity index."""
    global vector_index

    if not chunks:
        vector_index = None
        return

    texts = [item["text"] for item in chunks]
    vectors = embedding_model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")

    vector_index = faiss.IndexFlatIP(vectors.shape[1])
    vector_index.add(vectors)


def retrieve_relevant_chunks(question: str) -> List[Dict[str, Any]]:
    """Return the top matching chunks for a question."""
    if vector_index is None or not chunks:
        return []

    query_vector = embedding_model.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")

    count = min(TOP_K, len(chunks))
    scores, indices = vector_index.search(query_vector, count)

    results = []
    for score, index in zip(scores[0], indices[0]):
        if index >= 0:
            result = dict(chunks[int(index)])
            result["similarity"] = float(score)
            results.append(result)
    return results


def call_llm(question: str, retrieved: List[Dict[str, Any]]) -> str:
    """Ask the selected LLM to answer strictly from retrieved PDF text."""
    if not retrieved:
        return "Not found in the uploaded PDFs."

    context_parts = []
    for item in retrieved:
        context_parts.append(
            f'FILE: {item["file_name"]} | PAGE: {item["page_number"]}\n'
            f'{item["text"]}'
        )
    context = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are a PDF question-answering assistant. Answer ONLY using the "
        "provided PDF context. Do not use outside knowledge or make up facts. "
        "If the context does not contain enough information, reply exactly: "
        "'Not found in the uploaded PDFs.' Cite every factual answer using "
        "the source file name and page number, for example "
        "'(Kuroshio_Test_Energy_Report_Q3_2026.pdf, page 2)'. "
        "If sources disagree, explain the disagreement without guessing."
    )
    user_prompt = f"PDF CONTEXT:\n{context}\n\nQUESTION:\n{question}"

    if LLM_PROVIDER == "ollama":
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your environment, "
            "or set LLM_PROVIDER=ollama."
        )

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": GROQ_MODEL,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


@app.post("/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    """Upload one or more PDFs, extract, chunk, embed and index them."""
    global chunks

    added_pages = 0
    added_chunks = 0

    for uploaded_file in files:
        if not uploaded_file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"{uploaded_file.filename} is not a PDF file.",
            )

        content = await uploaded_file.read()
        if not content:
            continue

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp:
                temp.write(content)
                temp_path = temp.name

            page_items = extract_pdf_pages(temp_path, uploaded_file.filename)
            new_chunks = split_into_chunks(page_items)

            chunks.extend(new_chunks)
            added_pages += len(page_items)
            added_chunks += len(new_chunks)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    if added_chunks:
        rebuild_vector_store()

    return {
        "message": "PDF upload and indexing complete.",
        "pages_with_text": added_pages,
        "chunks_added": added_chunks,
        "total_chunks": len(chunks),
    }


@app.post("/ask")
def ask_question(request: AskRequest):
    """Retrieve relevant chunks and generate a grounded answer."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if not chunks:
        raise HTTPException(status_code=400, detail="Upload PDF files first.")

    retrieved = retrieve_relevant_chunks(question)
    try:
        answer = call_llm(question, retrieved)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}")
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    source_list = []
    seen = set()
    for item in retrieved:
        key = (item["file_name"], item["page_number"])
        if key not in seen:
            seen.add(key)
            source_list.append({
                "file_name": item["file_name"],
                "page_number": item["page_number"],
            })

    chat_history.append({"question": question, "answer": answer})
    return {
        "question": question,
        "answer": answer,
        "sources": source_list,
    }


@app.get("/history")
def get_history():
    """Return this server session's question and answer history."""
    return {"history": chat_history}


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": len(chunks)}
