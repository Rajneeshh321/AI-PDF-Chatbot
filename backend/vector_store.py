"""
vector_store.py — FAISS-based Vector Database
===============================================
Manages the in-memory FAISS index(es) that store document chunk embeddings.

WHY FAISS?
───────────
FAISS (Facebook AI Similarity Search) is a battle-tested library for fast
approximate nearest-neighbour (ANN) search over dense vectors.
For a chatbot with a handful of PDFs, an in-memory flat index is fine.
For millions of chunks you'd switch to FAISS IVF or a hosted service
like Pinecone, Weaviate, or ChromaDB.

DATA STRUCTURE:
────────────────
We maintain one FAISS index per uploaded document (keyed by doc_id).
Alongside each index we store the original text chunks in a parallel list.
When FAISS returns index positions [0, 3, 7, ...] we look up the
corresponding text strings and return them as the retrieved context.

In-memory layout (per doc_id):
  {
    "abc-123": {
        "index":  faiss.IndexFlatL2(1536),    # holds all chunk vectors
        "chunks": ["chunk text 0", "chunk text 1", ...]  # parallel list
    }
  }
"""

from typing import Optional
import numpy as np
import faiss   # pip install faiss-cpu


class VectorStore:
    """
    Simple per-document FAISS vector store.

    Each document gets its own isolated IndexFlatL2 so that
    queries from doc A can never return results from doc B.
    """

    def __init__(self):
        # { doc_id: {"index": faiss.Index, "chunks": [str, ...]} }
        self._stores: dict[str, dict] = {}

    # ── Write Operations ──────────────────────────────────────────────────────

    def add_documents(
        self,
        doc_id: str,
        chunks: list[str],
        embeddings: np.ndarray,
    ) -> None:
        """
        Create (or replace) the FAISS index for `doc_id` and populate it.

        Args:
            doc_id:     Unique identifier for the document.
            chunks:     List of raw text strings (parallel to embeddings rows).
            embeddings: numpy float32 array of shape (len(chunks), embedding_dim).

        FAISS IndexFlatL2 explanation:
          - "Flat"  = exhaustive search — checks every vector (no approximation).
          - "L2"    = uses squared Euclidean distance.
          - For cosine similarity you'd normalise vectors first; L2 on
            normalised vectors is monotonically related to cosine distance.
        """
        if len(chunks) != embeddings.shape[0]:
            raise ValueError(
                f"Mismatch: {len(chunks)} chunks but {embeddings.shape[0]} embeddings."
            )

        dim = embeddings.shape[1]

        # Normalise to unit length so L2 distance ≈ cosine distance
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)   # Avoid division by zero
        normalised = (embeddings / norms).astype(np.float32)

        index = faiss.IndexFlatL2(dim)
        index.add(normalised)   # Adds all rows at once

        self._stores[doc_id] = {
            "index":  index,
            "chunks": list(chunks),
        }
        print(f"[VectorStore] Stored {index.ntotal} vectors for doc_id={doc_id}")

    # ── Read Operations ────────────────────────────────────────────────────────

    def search(
        self,
        doc_id: str,
        query_vector: np.ndarray,
        top_k: int = 4,
    ) -> list[str]:
        """
        Find the `top_k` most similar chunks to `query_vector`.

        Args:
            doc_id:       Which document's index to search.
            query_vector: 1-D float32 array (same dim as stored embeddings).
            top_k:        Number of results to return.

        Returns:
            List of chunk strings, ordered from most to least similar.

        Raises:
            ValueError: If doc_id has not been indexed yet.
        """
        if doc_id not in self._stores:
            raise ValueError(
                f"Document '{doc_id}' not found in vector store. "
                "Please upload the PDF first."
            )

        store = self._stores[doc_id]
        index  = store["index"]
        chunks = store["chunks"]

        # Normalise the query vector (must match how we normalised the stored vectors)
        q = query_vector.astype(np.float32)
        norm = np.linalg.norm(q)
        if norm > 0:
            q = q / norm

        # FAISS expects a 2-D array with shape (num_queries, dim)
        q = q.reshape(1, -1)

        actual_k = min(top_k, index.ntotal)   # Can't return more than we have
        distances, indices = index.search(q, actual_k)

        # indices[0] is a 1-D array of positions in the `chunks` list
        results = []
        for idx in indices[0]:
            if idx != -1:   # -1 means "not enough vectors found"
                results.append(chunks[idx])

        return results

    # ── Delete Operations ─────────────────────────────────────────────────────

    def delete_document(self, doc_id: str) -> None:
        """Remove all data for a given document from memory."""
        if doc_id in self._stores:
            del self._stores[doc_id]
            print(f"[VectorStore] Deleted doc_id={doc_id}")
        else:
            print(f"[VectorStore] doc_id={doc_id} not found — nothing to delete.")

    # ── Utility ───────────────────────────────────────────────────────────────

    def list_documents(self) -> list[dict]:
        """Return metadata about all indexed documents."""
        return [
            {
                "doc_id":     doc_id,
                "num_chunks": store["index"].ntotal,
            }
            for doc_id, store in self._stores.items()
        ]

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._stores
