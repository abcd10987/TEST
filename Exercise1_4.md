# Exercise 1 & 4 — Mini RAG Pipeline + Containerised Inference API

Exercise 1 builds the core RAG pipeline. Exercise 4 wraps it in a production-ready FastAPI service with Docker support.

---

## Exercise 1 — Mini RAG Pipeline

A minimal RAG system built with `sentence-transformers`, `numpy`, `rank_bm25`, and `openai`.

### Architecture

| Class | Responsibility |
|---|---|
| `Indexer` | Embeds text chunks with `sentence-transformers` and stores them in a NumPy array. Also builds a BM25 index. |
| `Retriever` | Given a query, returns the top-k most relevant chunks using **hybrid BM25 + dense cosine similarity**. |
| `RAGPipeline` | Chains retriever → prompt construction → OpenAI LLM call → answer. |
| `RecursiveChunker` | Splits raw text into overlapping chunks using `RecursiveCharacterTextSplitter`. |
| `PDFIngester` | Extracts text from PDF files using PyMuPDF. |


### Advanced Retrieval Feature — Hybrid BM25 + Dense Search

#### Why BM25?

Dense embedding retrieval excels at semantic similarity but struggles with exact keyword matches — for example, a query containing a specific technical term, product name, or acronym may score poorly against a chunk that contains the exact term but uses different surrounding language. BM25 is a classical sparse retrieval function that scores documents purely on term frequency and inverse document frequency, making it strong precisely where dense retrieval is weak.

By combining both signals, the hybrid retriever compensates for each method's blind spots: BM25 anchors results to keyword relevance while dense embeddings lift semantically related chunks that share no literal terms with the query.

#### Fusion — Reciprocal Rank Fusion (RRF)

Rather than normalising and blending raw scores, the hybrid retriever uses **Reciprocal Rank Fusion (RRF)**. Each ranking list (dense and BM25) independently sorts all documents, and each document receives an RRF score based on its position in each list:

```
RRF_score(d) = 1 / (k + rank_dense(d)) + 1 / (k + rank_bm25(d))
```

where `k = 60` (a smoothing constant) and ranks are 1-indexed (rank 1 = best).

**Why RRF over weighted sum?**
The weighted sum approach requires min-max normalisation to bring BM25 and cosine scores onto the same scale — but this normalisation is sensitive to outliers and varies across queries. RRF avoids this entirely by operating on ranks rather than raw scores. A document that ranks highly in both lists gets a high RRF score regardless of the absolute score magnitude. This makes the fusion stable, parameter-free (no `alpha` to tune), and more robust in practice.

### Setup

```bash
pip install -r rag/requirements.txt
```

Create a `.env` file in `rag/`:

```
OPENAI_API_KEY=sk-...
```

### Run the demo

```bash
cd rag/
python demo.py
```

Ingests 5 PDFs from `data/`, indexes all chunks, then answers 5 domain-specific questions demonstrating correct retrieval and generation.

### Sample output

```
=== PDF Ingestion (PyMuPDF) + RecursiveChunker ===
Total chunks from PDFs: 71
Sample chunk: 'Long RAG Document 1 — AI System Tradeoffs & Retrieval-Augmented Generation ...'

Indexing chunks...
Initializing Retriever and RAG Pipeline...

Question 1: What are the four stages of a typical RAG pipeline, and which stage is considered the weakest link and why?
  Chunk 1 (score=1.000): 'generation on that context. A typical RAG pipeline consists of four stages: (1) document
    ingestion and chunking, (2) embedding computation and index construction, (3) query-time
    retrieval, and (4) con...'
  Chunk 2 (score=0.657): 'Long RAG Document 2 — RAG Quality Factors & Distributed System Challenges ...'
  Chunk 3 (score=0.634): 'response instead. This preserves overall system availability at the cost of momentarily
    stale results...'
Answer 1: A typical RAG pipeline has four stages:
  1. Document ingestion and chunking
  2. Embedding computation and index construction
  3. Query-time retrieval
  4. Context-conditioned generation
  The weakest link is not singled out as one specific stage, but document chunking strategy
  profoundly impacts retrieval quality, implying chunking (stage 1) can be a major source of error.

Question 2: How does the CAP theorem impact AI pipelines built on eventually consistent storage,
            and what practical SLA should teams define to manage index staleness?
  Chunk 1 (score=0.997): 'Distributed systems underpin modern AI infrastructure: training clusters, feature stores,
    model serving fleets, and document indexes all operate as distributed services...'
  Chunk 2 (score=0.703): 'may compute gradients based on model parameters that have already been updated by other
    workers, potentially slowing convergence or causing instability at large batch counts...'
  Chunk 3 (score=0.513): 'Read-your-writes consistency is a common middle ground: a client is guaranteed to see its
    own writes reflected immediately, while other clients may still observe stale data...'
Answer 2: The CAP theorem implies distributed systems cannot guarantee consistency, availability,
  and partition tolerance all at once. AI pipelines on eventually consistent storage may read
  stale data. Teams should define a maximum acceptable staleness window:
    - ≤ 1 hour for news corpora
    - ≤ 24 hours for reference documentation
  and monitor and alert when the staleness SLA is violated.

Test completed successfully!
```

---

## Exercise 4 — Containerised Inference API

FastAPI service wrapping the RAG pipeline above with structured JSON logging, Pydantic validation, and Docker support.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/index` | Index a list of text chunks |
| `POST` | `/query` | Answer a question using the RAG pipeline |
| `GET` | `/health` | Service status and indexed document count |

### Requirements met

- Async handlers (`async def`)
- Pydantic models for all request and response bodies
- Structured JSON logging via `python-json-logger`
- Graceful error handling — 422 on bad input, 500 on internal errors
- Dockerfile produces an image runnable with `docker run -p 8000:8000 rag-api`

### Run locally

```bash
cd rag/
uvicorn api:app --host 0.0.0.0 --port 8000
```

### Run with Docker

```bash
cd rag/
docker build -t rag-api .
docker run -p 8000:8000 --env OPENAI_API_KEY=sk-... rag-api
```

### curl examples

#### GET /health

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "indexed_documents": 0}
```

#### POST /index

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{
    "chunks": [
      "The Eiffel Tower is located in Paris, France.",
      "Python was created by Guido van Rossum in 1991.",
      "The speed of light is approximately 299,792 km/s.",
      "Photosynthesis converts sunlight into chemical energy.",
      "The Great Wall of China stretches over 21,000 kilometres."
    ]
  }'
```

```json
{"status": "success", "doc_count": 5}
```

#### POST /query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Where is the Eiffel Tower?", "top_k": 2}'
```

```json
{
  "answer": "The Eiffel Tower is located in Paris, France.",
  "retrieved_chunks": [
    {"chunk": "The Eiffel Tower is located in Paris, France.", "score": 0.923},
    {"chunk": "The Great Wall of China stretches over 21,000 kilometres.", "score": 0.341}
  ],
  "latency_ms": 312.5
}
```

#### Validation error (422)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "", "top_k": 0}'
```

```json
{"message": "Invalid input parameters", "details": [...]}
```
