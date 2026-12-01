# Hybrid RAG Document Assistant

A document question-answering application with hybrid vector and keyword retrieval, reranking, grounded answers, citations, evaluation reports, and operational dashboards.

## What is included

- PDF, TXT, DOCX, HTML, Markdown, and PowerPoint ingestion
- Fixed-size, recursive, and semantic chunking
- ChromaDB dense retrieval combined with BM25 search and reciprocal-rank fusion
- Citation verification, answer confidence, and evidence-based abstention
- FastAPI endpoints and automatic OpenAPI documentation
- Streamlit question, document, and retrieval-comparison screens
- Prometheus metrics and a provisioned Grafana admin dashboard
- A small sample corpus and a repeatable seed command

## Run locally with Docker Compose

Requirements: Docker Desktop with Docker Compose, internet access for the Ollama model and embedding model downloads, and enough memory for the containers and local language model.

1. Copy `.env.example` to `.env` (in Windows PowerShell, run `Copy-Item .env.example .env`). The example uses the local image name `rag-hybrid-search:local` and leaves S3 disabled. Keep `S3_BUCKET_NAME` blank for a local-only run.
2. From the repository root, build the application image:

   ```bash
   docker build -t rag-hybrid-search:local .
   ```

3. Start ChromaDB and Ollama:

   ```bash
   docker compose --env-file .env -f aws/docker-compose.aws.yml up -d chroma ollama
   ```

4. Download the configured Ollama model once:

   ```bash
   docker compose --env-file .env -f aws/docker-compose.aws.yml exec ollama ollama pull qwen3:4b
   ```

5. Index the included sample documents:

   ```bash
   docker compose --env-file .env -f aws/docker-compose.aws.yml --profile tools run --rm seed
   ```

   The seed command indexes the files in `data/sample_corpus` into the persistent ChromaDB and BM25 stores. It can be rerun safely; it replaces only the sample documents in the `phase5-demo` corpus.

6. Start the API, application dashboard, Prometheus, and Grafana:

   ```bash
   docker compose --env-file .env -f aws/docker-compose.aws.yml up -d api dashboard prometheus grafana
   ```

Open the app at `http://localhost:8501`, Grafana at `http://localhost:3000`, and the FastAPI/OpenAPI page at `http://localhost:8000/docs`. Grafana's default local credentials are `admin` / `admin`; change them before exposing Grafana outside your machine.

To stop the services while preserving their indexes and model download:

```bash
docker compose --env-file .env -f aws/docker-compose.aws.yml down
```

## Use S3 for uploaded documents

Set `S3_BUCKET_NAME` in `.env` to a private bucket in `AWS_REGION`, and provide AWS credentials with permission to list, read, and upload objects under the configured prefixes. Uploaded files are saved under `raw/`. To download and index documents already in that prefix, run:

```bash
docker compose --env-file .env -f aws/docker-compose.aws.yml --profile tools run --rm indexer
```

The bundled seed corpus does not require S3. Keep AWS credentials out of `.env.example` and source control.

## Evaluation artifacts

The `data/evaluation` directory contains the 63-question dataset, reports for fixed-size, recursive, and semantic chunking, and the strategy comparison report. To run the comparison against the evaluation corpus, make the six source documents listed in the dataset available under `data/raw`, start ChromaDB, and run:

```bash
python -m src.pipeline --raw-dir data/raw --compare-chunking-strategies
```

## AWS deployment

The AWS Compose file uses an ECR image URI and AWS settings supplied through environment variables. The API port is bound to EC2 localhost; access its OpenAPI page through an SSH port forward. The Streamlit and Grafana ports are exposed by Compose and should be restricted to trusted IPs in the EC2 security group.
