import time
import logging
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from pythonjsonlogger import jsonlogger
from dotenv import load_dotenv

load_dotenv()

from rag import Indexer, Retriever, RAGPipeline

# Setup structured JSON logging
logger = logging.getLogger("rag-api")
logHandler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter('%(asctime)s %(levelname)s %(name)s %(message)s')
logHandler.setFormatter(formatter)
logger.addHandler(logHandler)
logger.setLevel(logging.INFO)

app = FastAPI(title="RAG API")

# Global instances for the RAG pipeline components
# In a real app, these might be injected or initialized on startup
# We initialize the indexer empty first.
global_indexer = Indexer()
global_retriever = Retriever(global_indexer)
global_rag_pipeline = RAGPipeline(global_retriever)

# --- Pydantic Models ---

class IndexRequest(BaseModel):
    chunks: List[str] = Field(..., description="List of text chunks to index", min_length=1)

class IndexResponse(BaseModel):
    status: str
    doc_count: int

class QueryRequest(BaseModel):
    question: str = Field(..., description="The user query", min_length=1)
    top_k: int = Field(default=3, description="Number of chunks to retrieve", ge=1)

class QueryResponse(BaseModel):
    answer: str
    retrieved_chunks: List[Dict[str, Any]]
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    indexed_documents: int

# --- Exception Handlers ---

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning("Validation error on request", extra={"errors": exc.errors()})
    return JSONResponse(
        status_code=422,
        content={"message": "Invalid input parameters", "details": exc.errors()},
    )

# --- Endpoints ---

@app.post("/index", response_model=IndexResponse)
async def index_documents(request: IndexRequest):
    """Indexes a list of text chunks."""
    logger.info("Received indexing request", extra={"chunk_count": len(request.chunks)})
    
    try:
        global_indexer.index(request.chunks)
        doc_count = len(global_indexer.chunks)
        logger.info("Indexing successful", extra={"total_docs": doc_count})
        return IndexResponse(status="success", doc_count=doc_count)
    except Exception as e:
        logger.error("Error during indexing", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during indexing.")

@app.post("/query", response_model=QueryResponse)
async def query_pipeline(request: QueryRequest):
    """Retrieves context and generates an answer."""
    start_time = time.time()
    logger.info("Received query request", extra={"question": request.question, "top_k": request.top_k})
    
    try:
        # Retrieve chunks once and reuse them for answer generation
        retrieved_items = global_retriever.retrieve(request.question, top_k=request.top_k, use_hybrid=True)

        # Generate answer (pass pre-retrieved chunks to skip a second retrieval)
        answer = await global_rag_pipeline.generate_answer(
            request.question,
            retrieved_items=retrieved_items,
        )
        
        latency_ms = (time.time() - start_time) * 1000.0
        
        logger.info("Query successful", extra={"latency_ms": latency_ms, "retrieved_count": len(retrieved_items)})
        
        return QueryResponse(
            answer=answer,
            retrieved_chunks=retrieved_items,
            latency_ms=latency_ms
        )
    except Exception as e:
        logger.error("Error during querying", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error during querying.")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Returns service status and number of indexed documents."""
    return HealthResponse(
        status="ok",
        indexed_documents=len(global_indexer.chunks)
    )
