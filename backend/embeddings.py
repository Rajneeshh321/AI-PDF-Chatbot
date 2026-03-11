"""
embeddings.py — Text → Vector Conversion
==========================================
Converts strings (document chunks or user questions) into dense float vectors
using OpenAI's text-embedding-3-small model.

WHAT IS AN EMBEDDING?
──────────────────────
An embedding is a list of ~1536 floating-point numbers that captures the
*meaning* of a piece of text. Texts with similar meaning produce vectors that
are geometrically close to each other in this 1536-dimensional space.

For example:
  "What is machine learning?" and "Explain ML" will have very similar vectors.
  "What is machine learning?" and "I love pizza" will have very different vectors.

This is what allows the retrieval step of RAG to find the chunks that are
most relevant to the user's question — even if they don't share exact keywords.

HOW EMBEDDINGS ARE STORED:
────────────────────────────
  1. Each chunk is embedded → float32 numpy array of shape (1536,)
  2. These arrays are stacked into a matrix and inserted into a FAISS index.
  3. FAISS uses fast approximate nearest-neighbour search on that matrix.
  4. At query time, the question vector is compared against all chunk vectors
     using cosine / L2 distance. The closest TOP_K are returned.
"""

import os
import time
from typing import Optional

import numpy as np
from openai import OpenAI


# ── Configuration ─────────────────────────────────────────────────────────────

EMBEDDING_MODEL  = "text-embedding-3-small"   # 1536 dims, cheap & accurate
EMBEDDING_DIM    = 1536
BATCH_SIZE       = 100     # OpenAI allows up to 2048 items per call; 100 is safe
RETRY_ATTEMPTS   = 3
RETRY_DELAY_SECS = 2


class EmbeddingModel:
    """
    Thin wrapper around OpenAI's embedding endpoint.

    Usage:
        model = EmbeddingModel()
        vectors = model.embed_texts(["Hello world", "RAG is cool"])
        # vectors.shape == (2, 1536)
    """

    def __init__(self, model: str = EMBEDDING_MODEL):
        self.model = model
        self._client: Optional[OpenAI] = None

    # ── Private ───────────────────────────────────────────────────────────────

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
            self._client = OpenAI(api_key=api_key)
        return self._client

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Call the OpenAI embeddings endpoint for a single batch of texts.
        Retries on transient errors (rate limits, network blips).

        Returns:
            numpy array of shape (len(texts), EMBEDDING_DIM)
        """
        for attempt in range(RETRY_ATTEMPTS):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=texts,
                )
                # response.data is a list of Embedding objects sorted by index
                vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
                return np.array(vectors, dtype=np.float32)

            except Exception as e:
                if attempt == RETRY_ATTEMPTS - 1:
                    raise   # Give up after final attempt
                print(f"[Embeddings] Attempt {attempt+1} failed: {e}. Retrying in {RETRY_DELAY_SECS}s ...")
                time.sleep(RETRY_DELAY_SECS * (attempt + 1))   # Exponential back-off

    # ── Public API ────────────────────────────────────────────────────────────

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of strings, batching to respect API limits.

        Args:
            texts: List of strings to embed.

        Returns:
            numpy array of shape (len(texts), EMBEDDING_DIM), dtype float32.

        Example:
            vectors = model.embed_texts(["chunk one", "chunk two"])
            print(vectors.shape)   # (2, 1536)
        """
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        # Replace empty strings — the API rejects them
        cleaned = [t if t.strip() else " " for t in texts]

        all_vectors = []
        for i in range(0, len(cleaned), BATCH_SIZE):
            batch = cleaned[i : i + BATCH_SIZE]
            print(f"[Embeddings] Embedding batch {i // BATCH_SIZE + 1} ({len(batch)} texts) ...")
            vectors = self._embed_batch(batch)
            all_vectors.append(vectors)

        return np.vstack(all_vectors)

    @property
    def dimension(self) -> int:
        """Dimensionality of the embedding vectors produced by this model."""
        return EMBEDDING_DIM
