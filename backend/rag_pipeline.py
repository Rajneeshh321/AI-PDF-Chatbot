"""
rag_pipeline.py — RAG Orchestrator
====================================
This module wires together all the RAG components:
  pdf_loader  → extract raw text from a PDF
  chunker     → split long text into overlapping chunks
  embeddings  → turn each chunk into a vector
  vector_store→ FAISS index to store and search vectors
  llm         → OpenAI chat model to generate the final answer

HOW RAG WORKS (plain English):
────────────────────────────────
Traditional LLMs have a fixed knowledge cutoff and can't read your files.
RAG solves this by:
  1. Breaking your document into small, searchable pieces (chunks).
  2. Converting each chunk into a numeric "fingerprint" (embedding).
  3. When you ask a question, converting THAT into a fingerprint too.
  4. Finding the chunks whose fingerprints are closest to the question's.
  5. Stuffing those chunks into the LLM prompt as "context."
  6. The LLM reads the context and answers — grounded in YOUR document.
"""

import os
from typing import Optional

from openai import OpenAI

from pdf_loader import extract_text_from_pdf, chunk_text
from embeddings import EmbeddingModel
from vector_store import VectorStore

# ── Constants ─────────────────────────────────────────────────────────────────

TOP_K = 4          # How many chunks to retrieve per question
MAX_CONTEXT_CHARS = 6000  # Rough cap so we don't blow the LLM context window

SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions about documents.
You are given relevant excerpts from a document as context.
Answer the user's question based ONLY on the provided context.
If the context doesn't contain enough information, say so honestly.
Be concise, accurate, and cite specific details from the context when possible."""


class RAGPipeline:
    """
    Orchestrates the full RAG flow:
      process_pdf()    → ingest a PDF into the vector store
      answer_question()→ retrieve + generate an answer
      delete_document()→ remove all chunks for a doc_id
    """

    def __init__(self):
        # Lazy-init: we only create the OpenAI client when first used
        self._openai_client: Optional[OpenAI] = None
        self.embedding_model = EmbeddingModel()
        self.vector_store = VectorStore()

    # ── Private helpers ───────────────────────────────────────────────────────

    @property
    def openai_client(self) -> OpenAI:
        """Return (or create) the OpenAI client, reading the key from env."""
        if self._openai_client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "OPENAI_API_KEY is not set. "
                    "Export it before starting the server: export OPENAI_API_KEY=sk-..."
                )
            self._openai_client = OpenAI(api_key=api_key)
        return self._openai_client

    def _build_context(self, chunks: list[str]) -> str:
        """
        Join retrieved chunks into a single context block.
        We number them so the LLM can reference them easily.
        """
        parts = []
        total = 0
        for i, chunk in enumerate(chunks, 1):
            entry = f"[Excerpt {i}]\n{chunk.strip()}"
            if total + len(entry) > MAX_CONTEXT_CHARS:
                break   # Don't exceed context window
            parts.append(entry)
            total += len(entry)
        return "\n\n".join(parts)

    # ── Public API ────────────────────────────────────────────────────────────

    def process_pdf(self, pdf_path: str, doc_id: str) -> int:
        """
        Full ingestion pipeline for one PDF:
          1. Extract raw text from all pages.
          2. Split into overlapping chunks (so context doesn't get cut off at boundaries).
          3. Embed each chunk → fixed-length float vector.
          4. Store (vector, chunk_text, doc_id) in the FAISS index.

        Returns the number of chunks stored.
        """
        print(f"[RAG] Extracting text from {pdf_path} ...")
        raw_text = extract_text_from_pdf(pdf_path)

        if not raw_text.strip():
            raise ValueError("Could not extract any text from the PDF. Is it a scanned image-only PDF?")

        print(f"[RAG] Splitting into chunks ...")
        chunks = chunk_text(raw_text)
        print(f"[RAG] Created {len(chunks)} chunks.")

        print(f"[RAG] Generating embeddings ...")
        embeddings = self.embedding_model.embed_texts(chunks)

        print(f"[RAG] Storing in vector store ...")
        self.vector_store.add_documents(doc_id=doc_id, chunks=chunks, embeddings=embeddings)

        print(f"[RAG] ✅ Done! {len(chunks)} chunks indexed for doc_id={doc_id}")
        return len(chunks)

    def answer_question(self, question: str, doc_id: str) -> tuple[str, list[str]]:
        """
        Full retrieval + generation pipeline:
          1. Embed the user's question.
          2. Search FAISS for the TOP_K nearest chunks.
          3. Build a prompt with those chunks as context.
          4. Call GPT to generate the answer.

        Returns (answer_text, list_of_source_snippets).
        """
        # Step 1 — embed the question
        query_vector = self.embedding_model.embed_texts([question])[0]

        # Step 2 — retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(
            doc_id=doc_id,
            query_vector=query_vector,
            top_k=TOP_K,
        )

        if not retrieved_chunks:
            raise ValueError(f"No document found for doc_id={doc_id}. Please upload the PDF first.")

        # Step 3 — build context string
        context = self._build_context(retrieved_chunks)

        # Step 4 — call the LLM
        user_message = f"""Context from the document:
{context}

Question: {question}

Please answer the question based on the context above."""

        response = self.openai_client.chat.completions.create(
            model="gpt-4o-mini",          # Fast and cost-effective; swap for gpt-4o if needed
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,              # Low temp = more factual, less creative
            max_tokens=1000,
        )

        answer = response.choices[0].message.content

        # Return short source previews (first 200 chars of each chunk)
        sources = [chunk[:200] + "..." if len(chunk) > 200 else chunk for chunk in retrieved_chunks]

        return answer, sources

    def delete_document(self, doc_id: str) -> None:
        """Remove all embeddings for a given doc_id from the vector store."""
        self.vector_store.delete_document(doc_id)
        print(f"[RAG] Deleted all data for doc_id={doc_id}")
