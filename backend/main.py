"""
main.py — FastAPI Application Entry Point
==========================================
This is the heart of the backend. It defines the two core API endpoints:
  - POST /upload-pdf  : accepts a PDF file, processes it, and stores embeddings
  - POST /ask-question: accepts a user question and returns an AI-generated answer

The actual RAG logic lives in rag_pipeline.py, keeping this file clean.
"""

import os
import uuid
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from rag_pipeline import RAGPipeline

# ── App Setup ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AI PDF Chatbot",
    description="Upload PDFs and ask questions using RAG + LLM",
    version="1.0.0",
)

# Allow the frontend (served on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Temporary folder where uploaded PDFs are saved before processing
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# One shared RAG pipeline instance (holds the in-memory vector store)
rag = RAGPipeline()

# ── Request / Response Models ─────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    doc_id: str          # Which uploaded document to search in


class QuestionResponse(BaseModel):
    answer: str
    sources: list[str]   # Snippets of the chunks used to generate the answer


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    message: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Health check — visit http://localhost:8000 to confirm the server is up."""
    return {"status": "running", "message": "AI PDF Chatbot API is ready!"}


@app.post("/upload-pdf", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """
    1. Receive the PDF file from the browser.
    2. Save it to disk temporarily.
    3. Run it through the RAG pipeline (extract → chunk → embed → store).
    4. Return a doc_id the frontend will use when asking questions.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Give each upload a unique ID so multiple docs can coexist
    doc_id = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{doc_id}.pdf"

    try:
        # Stream the file to disk (avoids loading huge files into RAM)
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Process: extract text → split → embed → store in vector DB
        num_chunks = rag.process_pdf(str(save_path), doc_id)

        return UploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            num_chunks=num_chunks,
            message=f"✅ PDF processed successfully into {num_chunks} chunks.",
        )

    except Exception as e:
        # Clean up the file if processing failed
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {str(e)}")


@app.post("/ask-question", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    1. Embed the user's question.
    2. Search the vector store for the most relevant document chunks.
    3. Build a prompt that includes those chunks as context.
    4. Call the LLM and return its answer + the source snippets used.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer, sources = rag.answer_question(request.question, request.doc_id)
        return QuestionResponse(answer=answer, sources=sources)

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")


@app.delete("/delete-doc/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document and all its embeddings from the vector store."""
    rag.delete_document(doc_id)
    pdf_path = UPLOAD_DIR / f"{doc_id}.pdf"
    if pdf_path.exists():
        pdf_path.unlink()
    return {"message": f"Document {doc_id} deleted successfully."}
