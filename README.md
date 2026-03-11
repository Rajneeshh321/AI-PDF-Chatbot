# DocMind — AI PDF Chatbot

> **RAG-powered** document intelligence: upload any PDF and have a conversation with it.

---

## How It Works (RAG Architecture)

```
PDF → Extract Text → Chunk → Embed → FAISS (vector store)
                                           ↕  (at query time)
User Question → Embed → Nearest-Neighbour Search → Top-K Chunks
                                                         ↓
                                      GPT-4o-mini (with context) → Answer
```

**Retrieval-Augmented Generation (RAG)** in plain English:

1. **Ingest** — your PDF is sliced into ~800-character overlapping chunks, each converted to a 1536-dimensional float vector (embedding) that captures its meaning.
2. **Store** — those vectors are stored in a FAISS index alongside the original text.
3. **Retrieve** — when you ask a question, it is also embedded; FAISS finds the 4 chunks whose vectors are geometrically closest.
4. **Generate** — the chunks are pasted into the LLM prompt as context. The LLM answers based *only* on that context, not its training data.

---

## Why This Beats Vanilla LLMs

| Problem with vanilla LLMs | How RAG fixes it |
|---------------------------|-----------------|
| Knowledge cutoff — can't read your files | Retrieves from *your* document |
| Hallucination — makes things up | Grounds answer in actual text |
| Context-window limits | Injects only the *relevant* chunks |
| No citations | Returns the source excerpts used |

---

## Project Structure

```
ai-pdf-chatbot/
├── backend/
│   ├── main.py          # FastAPI app — defines /upload-pdf & /ask-question
│   ├── rag_pipeline.py  # Orchestrates: ingest → retrieve → generate
│   ├── pdf_loader.py    # PDF text extraction + sliding-window chunking
│   ├── embeddings.py    # OpenAI text-embedding-3-small wrapper
│   └── vector_store.py  # Per-document FAISS index manager
├── frontend/
│   ├── index.html       # App shell — sidebar + chat layout
│   ├── styles.css       # Dark editorial design system
│   └── script.js        # Upload, chat, render logic
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites
- Python 3.10+
- An OpenAI API key → https://platform.openai.com/api-keys

### 1 — Clone or download the project

```bash
git clone <repo-url>
cd ai-pdf-chatbot
```

### 2 — Set up a virtual environment

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Set your OpenAI API key

```bash
export OPENAI_API_KEY=sk-your-key-here   # Windows: set OPENAI_API_KEY=sk-...
```

Or create a `.env` file in `backend/`:
```
OPENAI_API_KEY=sk-your-key-here
```
Then add `from dotenv import load_dotenv; load_dotenv()` at the top of `main.py`.

### 5 — Start the backend server

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Visit `http://localhost:8000` — you should see `{"status": "running", ...}`.

Interactive API docs: `http://localhost:8000/docs`

### 6 — Open the frontend

Open `frontend/index.html` in your browser directly (double-click), or serve it:

```bash
cd frontend
python -m http.server 3000
# Open http://localhost:3000
```

---

## API Reference

### `POST /upload-pdf`

Upload and index a PDF document.

**Request** (multipart/form-data):
```
file: <PDF binary>
```

**Response**:
```json
{
  "doc_id":     "3f7a1c2b-...",
  "filename":   "annual-report.pdf",
  "num_chunks": 42,
  "message":    "✅ PDF processed successfully into 42 chunks."
}
```

**cURL example**:
```bash
curl -X POST http://localhost:8000/upload-pdf \
  -F "file=@/path/to/document.pdf"
```

---

### `POST /ask-question`

Ask a question about an uploaded document.

**Request** (JSON):
```json
{
  "question": "What was the company's revenue in Q3?",
  "doc_id":   "3f7a1c2b-..."
}
```

**Response**:
```json
{
  "answer":  "According to the document, Q3 revenue was $4.2 billion...",
  "sources": [
    "Q3 Financial Results\nTotal revenue for the third quarter reached $4.2 billion...",
    "Regional Breakdown\nNorth America contributed 62% of Q3 revenue..."
  ]
}
```

**cURL example**:
```bash
curl -X POST http://localhost:8000/ask-question \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic?", "doc_id": "YOUR_DOC_ID"}'
```

---

### `DELETE /delete-doc/{doc_id}`

Remove a document and its embeddings from memory.

```bash
curl -X DELETE http://localhost:8000/delete-doc/3f7a1c2b-...
```

---

## Key Concepts Explained

### Embeddings
A text embedding converts a string into a list of ~1536 numbers. Texts with similar *meaning* produce numerically similar vectors. This is how the system can find "The CEO announced record profits" when you ask "Who reported earnings growth?" — same concept, different words.

### FAISS Index
FAISS stores all chunk vectors in a matrix and uses `IndexFlatL2` (exhaustive Euclidean search) for 100% accurate retrieval. Querying is O(n) but fast enough for documents up to millions of chunks on a laptop.

### Chunking with Overlap
```
Chunk 1:  [==============]
Chunk 2:         [==============]
Chunk 3:                [==============]
            ↑ overlap ↑
```
Overlap (150 chars) prevents information loss at chunk boundaries.

### Temperature = 0.2
A low temperature makes the LLM stay close to facts in the context rather than free-associating. Crank it up for more creative / exploratory answers.

---

## Limitations & Improvements

| Limitation | Solution |
|---|---|
| In-memory FAISS (lost on restart) | Persist with `faiss.write_index()` or use ChromaDB |
| No OCR for scanned PDFs | Add `pytesseract` + `pdf2image` |
| Single-user, no auth | Add JWT authentication |
| One doc per question | Implement multi-doc retrieval with metadata filtering |
| English only | Use a multilingual embedding model |

---

## Cost Estimate (OpenAI)

| Operation | Model | Approx cost |
|---|---|---|
| Embed 100 chunks (~80k chars) | text-embedding-3-small | ~$0.001 |
| Answer 1 question | gpt-4o-mini | ~$0.0005 |

A typical 50-page PDF + 50 questions ≈ **< $0.10**.

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn |
| PDF parsing | pdfplumber |
| Embeddings | OpenAI text-embedding-3-small |
| Vector DB | FAISS (in-memory) |
| LLM | OpenAI GPT-4o-mini |
| Frontend | Vanilla HTML / CSS / JS |
