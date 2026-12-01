import os
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field
import boto3

from src.bm25_store import load_bm25_records
from src.config import (
    AWS_REGION,
    CHUNKING_STRATEGY,
    S3_BUCKET_NAME,
    S3_RAW_PREFIX,
    SUPPORTED_DOCUMENT_TYPES,
)
from src.generation import generate_answer
from src.pipeline import process_document
from src.retrieval import (
    dense_retrieval,
    generate_query_embedding,
    hybrid_retrieval,
    infer_explicit_source_filter,
    combine_where_filters,
)
from src.reranking import rerank_results
from src.vector_store import get_collection_count


app = FastAPI(
    title="Hybrid RAG API",
    version="1.0.0",
    description="Ask questions over indexed documents and manage the document corpus.",
)

API_REQUESTS = Counter(
    "rag_http_requests_total",
    "Total HTTP requests handled by the RAG API.",
    ("method", "route", "status_code"),
)
API_REQUEST_DURATION = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ("method", "route"),
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
)
ANSWER_CONFIDENCE = Histogram(
    "rag_answer_confidence_score",
    "Confidence scores returned by successful answer requests.",
    buckets=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1),
)
ANSWER_OUTCOMES = Counter(
    "rag_answer_outcomes_total",
    "Answers classified by whether their evidence passed citation support checks.",
    ("outcome",),
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = Path(os.getenv("RAW_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    user_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_top_k: int = Field(default=10, ge=1, le=100)


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    user_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_top_k: int = Field(default=10, ge=1, le=100)


def _serialize_chunk(chunk):
    metadata = chunk.get("metadata") or {}
    return {
        "id": chunk.get("id") or metadata.get("chunk_id"),
        "text": chunk.get("text", ""),
        "metadata": metadata,
        "score": chunk.get("rerank_fused_score")
        or chunk.get("rerank_score")
        or chunk.get("rrf_score")
        or chunk.get("distance"),
    }


def _records_by_chunk_id():
    lookup = {}
    for record in load_bm25_records():
        metadata = record.get("metadata") or {}
        for identifier in (record.get("id"), metadata.get("chunk_id")):
            if identifier:
                lookup[str(identifier)] = record
    return lookup


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.middleware("http")
async def record_api_metrics(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        route_name = getattr(route, "path", "unmatched")
        API_REQUESTS.labels(request.method, route_name, str(status_code)).inc()
        API_REQUEST_DURATION.labels(request.method, route_name).observe(
            time.perf_counter() - started
        )

@app.get("/health")
def health():
    try:
        count = get_collection_count()
        return {"status": "ok", "vector_chunks": count}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/ask")
def ask(request: AskRequest):
    try:
        result = generate_answer(
            query=request.query.strip(),
            user_id=request.user_id,
            top_k=request.top_k,
            retrieval_top_k=request.retrieval_top_k,
        )
        record_lookup = _records_by_chunk_id()
        sources = []
        for source in result.get("sources", []):
            item = dict(source)
            identifier = item.get("chunk_id")
            record = record_lookup.get(str(identifier))
            item["text"] = record.get("text", "") if record else ""
            sources.append(item)
        result["sources"] = sources
        outcome = "supported" if result.get("is_supported") else "unsupported"
        ANSWER_OUTCOMES.labels(outcome).inc()
        confidence = result.get("confidence_score")
        if isinstance(confidence, (int, float)) and 0 <= confidence <= 1:
            ANSWER_CONFIDENCE.observe(float(confidence))
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/v1/documents")
def documents():
    try:
        grouped = {}
        for record in load_bm25_records():
            metadata = record.get("metadata") or {}
            source = metadata.get("source", "unknown")
            entry = grouped.setdefault(
                source,
                {"source": source, "chunks": 0, "corpus_ids": set()},
            )
            entry["chunks"] += 1
            corpus_id = metadata.get("corpus_id")
            if corpus_id:
                entry["corpus_ids"].add(corpus_id)
        result = [
            {**entry, "corpus_ids": sorted(entry["corpus_ids"])}
            for entry in sorted(grouped.values(), key=lambda item: item["source"].casefold())
        ]
        return {"documents": result, "document_count": len(result)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/ingest")
async def ingest(file: UploadFile = File(...), user_id: str | None = None):
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.casefold()
    if not filename or suffix not in SUPPORTED_DOCUMENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Supported formats: {', '.join(sorted(SUPPORTED_DOCUMENT_TYPES))}",
        )

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = (RAW_DATA_DIR / filename).resolve()
    if destination.parent != RAW_DATA_DIR.resolve():
        raise HTTPException(status_code=400, detail="Invalid filename")

    size = 0
    s3_key = None
    try:
        with destination.open("wb") as output:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    output.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="File exceeds upload size limit")
                output.write(block)

        if S3_BUCKET_NAME:
            s3_key = f"{S3_RAW_PREFIX.rstrip('/')}/{filename}"
            boto3.client("s3", region_name=AWS_REGION).upload_file(
                str(destination),
                S3_BUCKET_NAME,
                s3_key,
            )

        result = process_document(
            destination,
            strategy=CHUNKING_STRATEGY,
            user_id=user_id,
            replace_existing=True,
            corpus_id="general",
            run_evaluation=False,
        )
        if result.get("status") != "success":
            raise HTTPException(status_code=422, detail=result)
        return {
            "filename": filename,
            "size_bytes": size,
            "s3_key": s3_key,
            "result": result,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await file.close()


@app.post("/v1/compare")
def compare(request: CompareRequest):
    try:
        query = request.query.strip()
        where = combine_where_filters(None, infer_explicit_source_filter(query))
        hybrid_candidates = hybrid_retrieval(
            query=query,
            top_k=request.retrieval_top_k,
            user_id=request.user_id,
            where=where,
        )
        embedding = generate_query_embedding(query)
        dense_candidates = dense_retrieval(
            query_embedding=embedding,
            top_k=request.retrieval_top_k,
            user_id=request.user_id,
            where=where,
        )
        hybrid = rerank_results(query, hybrid_candidates, top_k=request.top_k)
        dense = rerank_results(query, dense_candidates, top_k=request.top_k)
        return {
            "query": query,
            "hybrid": [_serialize_chunk(chunk) for chunk in hybrid],
            "dense_only": [_serialize_chunk(chunk) for chunk in dense],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc



