# Hybrid RAG Document Assistant

A document question-answering system that searches a document collection with both semantic vector search and exact keyword search. It uses the retrieved passages to produce concise answers with source citations, checks whether cited passages support the answer, and can abstain when the available evidence is insufficient.

This repository contains the ingestion and indexing pipeline, FastAPI service, Streamlit interface, evaluation framework, Docker Compose deployment, and Prometheus/Grafana monitoring setup.

## Contents

- [Project overview](#project-overview)
- [Architecture](#architecture)
- [Features and design](#features-and-design)
- [Technology stack](#technology-stack)
- [Run locally](#run-locally)
- [Use the application](#use-the-application)
- [API reference](#api-reference)
- [Evaluation](#evaluation)
- [AWS deployment](#aws-deployment)
- [Monitoring](#monitoring)
- [Repository structure](#repository-structure)
- [Security notes](#security-notes)
- [Known limitations and future work](#known-limitations-and-future-work)

## Project overview

Internal documents can be difficult to search with a single method. Semantic search can find passages with similar meaning, while keyword search is better at exact terms such as product names, error codes, and configuration keys. This project combines both approaches so that answers can be grounded in relevant document passages.

### Objectives

- Ingest common office and text document formats and preserve source metadata.
- Create configurable chunks and embeddings for semantic retrieval.
- Keep a BM25 keyword index synchronized with the vector index.
- Retrieve and rerank evidence using hybrid search.
- Generate answers with citations and expose supporting passages for inspection.
- Measure answer quality, faithfulness, retrieval quality, and citation quality.
- Package the application for local Docker use and AWS EC2 deployment.

## Architecture

```mermaid
flowchart TD
    DOC[PDF, TXT, DOCX, HTML, MD, PPTX] --> UI[Streamlit upload]
    UI --> API[FastAPI ingestion endpoint]
    API --> RAW[Local raw file storage]
    API -. Optional original-file backup .-> S3[(Amazon S3)]
    S3 --> S3IDX[Optional S3 indexer]
    S3IDX --> PARSE
    RAW --> PARSE[Parse documents and OCR scanned PDF pages]
    PARSE --> CLEAN[Normalize text and preserve page, slide, and source metadata]
    CLEAN --> CHUNK[Chunk text: fixed-size, recursive, or semantic]
    CHUNK --> DEDUP[Check for near-duplicate chunks]
    DEDUP --> EMB[Create sentence-transformer embeddings]
    EMB --> CHROMA[(ChromaDB vector index)]
    DEDUP --> BM25[(BM25 keyword index)]

    USER[User question] --> DASH[Streamlit question or comparison screen]
    DASH --> ASK[FastAPI question endpoint]
    ASK --> DENSE[Dense search]
    CHROMA --> DENSE
    ASK --> SPARSE[BM25 keyword search]
    BM25 --> SPARSE
    DENSE --> FUSION[Weighted reciprocal-rank fusion]
    SPARSE --> FUSION
    FUSION --> RERANK[Cross-encoder reranking]
    RERANK --> CONTEXT[Top evidence passages]
    CONTEXT --> OLLAMA[Ollama language model]
    OLLAMA --> VERIFY[Check citations, claim support, and confidence]
    VERIFY --> ANSWER[Cited answer or abstention]
    ANSWER --> DASH

    ASK --> METRICS[Prometheus metrics endpoint]
    METRICS --> PROM[Prometheus]
    PROM --> GRAFANA[Grafana RAG dashboard]
```

The first part of the diagram shows how source documents become two synchronized indexes. The second part shows how a question uses both indexes to find evidence and return a checked answer. The S3 storage and S3 indexer are optional; local uploads work without S3.

### Question-answer flow

1. The user asks a question in Streamlit or calls the API.
2. The retriever searches ChromaDB and BM25, then combines the ranked results with weighted reciprocal-rank fusion.
3. A cross-encoder reranks the candidates and selects the passages for the prompt.
4. Ollama generates an answer from those passages and cites their chunk IDs.
5. Citation checks verify that citations refer to retrieved passages and assess claim support.
6. The API returns the answer, sources, confidence information, and support status. The dashboard displays the answer and lets the user inspect cited passages.

## Features and design

### Document ingestion

Supported formats: PDF, TXT, DOCX, HTML, Markdown, and PPTX. PDF pages with little extractable text can be processed with Tesseract OCR. Extracted text is normalized while metadata such as the source file, page or slide number, and extraction method is retained.

Documents uploaded through the API are processed locally by the application. When S3 is configured, the original upload is also saved under the configured raw prefix. The optional S3 indexer downloads objects from that prefix and indexes them.

### Chunking and indexing

Three chunking strategies are implemented:

- **Fixed-size:** splits text into chunks with a configured character length and overlap.
- **Recursive:** splits at natural text boundaries where possible, then falls back to smaller boundaries.
- **Semantic:** groups sentences using embedding similarity and a configurable threshold.

Each chunk receives an embedding and metadata. ChromaDB stores vector-search data; BM25 stores searchable text and metadata. Index updates include consistency checks and deduplication to avoid repeatedly storing highly similar chunks.

Current default configuration in `src/config.py` uses recursive chunking, 1,000-character chunks, 200-character overlap, `sentence-transformers/all-MiniLM-L6-v2` embeddings, and dense/sparse fusion weights of 0.7/0.3. Values can be changed in that file. After changing chunking settings, reindex the documents so the stored indexes use the new chunks.

### Retrieval and answer generation

- Dense retrieval searches embeddings in ChromaDB.
- Sparse retrieval uses BM25 for exact words and phrases.
- Weighted reciprocal-rank fusion combines the two ranked lists.
- A cross-encoder reranks candidates before generation.
- Ollama runs the configured local language model; the default is `qwen3:4b`.
- Answers include source citations. The app displays the source passage when a citation is clicked.
- If evidence is insufficient or checks fail, the app can return an abstention rather than presenting an unsupported answer as reliable.

The confidence breakdown reports retrieval relevance, citation coverage, answer completeness, and composite confidence. These are system estimates and checks; they are not a guarantee that an answer is correct.

### User interface

The Streamlit dashboard includes:

- Document upload and indexing.
- A question-answering tab with citations, source passages, and confidence details.
- A document list with indexed chunk counts.
- A comparison view for hybrid and dense-only retrieval.

## Technology stack

| Area | Technology |
|---|---|
| Language | Python 3.11 |
| API | FastAPI 0.115.8, Uvicorn 0.34.0, Pydantic 2.10.6 |
| UI | Streamlit 1.42.0 |
| Document parsing | PyMuPDF 1.25.3, python-docx 1.1.2, python-pptx 1.0.2, BeautifulSoup 4.13.3, pytesseract 0.3.13, Pillow 11.1.0 |
| Chunking | LangChain Text Splitters 0.3.6, NLTK 3.9.1 |
| Embeddings and reranking | Sentence Transformers 3.4.1, Transformers 4.48.3 |
| Vector database | ChromaDB 0.6.3 |
| Keyword retrieval | rank-bm25 0.2.2 |
| Language model serving | Ollama; default model `qwen3:4b` |
| Cloud object storage | Amazon S3 through Boto3 1.36.26 |
| Containers | Docker and Docker Compose |
| Monitoring | Prometheus and Grafana |
| Evaluation | Project evaluation code, scikit-learn 1.6.1, optional Ollama LLM judge |

Python dependency versions are pinned in [`requirements.txt`](requirements.txt). The Compose file pins ChromaDB and Prometheus; the Ollama image currently uses the `latest` tag.

## Run locally

### Prerequisites

- Python 3.11 for running Python commands outside containers.
- Docker Desktop with Docker Compose.
- Internet access for downloading container images and language/embedding models.
- Enough memory and disk space for Ollama, ChromaDB, and the embedding/reranker models.
- Tesseract OCR installed if you need OCR for scanned PDFs. The Docker image installs Tesseract.

### 1. Configure the environment

From the repository root, copy the example environment file.

PowerShell:

```powershell
Copy-Item .env.example .env
```

The example is set up for a local image and has S3 disabled. To use a non-default Grafana password, add this to `.env`:

```dotenv
GRAFANA_ADMIN_PASSWORD=replace-with-a-strong-password
```

Do not commit `.env` or AWS credentials.

### 2. Build the application image

```powershell
docker build -t rag-hybrid-search:local .
```

### 3. Start ChromaDB and Ollama

```powershell
docker compose --env-file .env -f aws/docker-compose.aws.yml up -d chroma ollama
```

Download the configured Ollama model the first time:

```powershell
docker compose --env-file .env -f aws/docker-compose.aws.yml exec ollama ollama pull qwen3:4b
```

### 4. Optionally index the sample corpus

This indexes the fictional Northstar sample documents into the persistent ChromaDB and BM25 indexes under corpus ID `phase5-demo`:

```powershell
docker compose --env-file .env -f aws/docker-compose.aws.yml --profile tools run --rm seed
```

This is optional. It adds the sample documents to the same index service used by the application; do not run it if you do not want the demo documents in that environment.

### 5. Start the application and monitoring services

```powershell
docker compose --env-file .env -f aws/docker-compose.aws.yml up -d api dashboard prometheus grafana
```

Open:

- Streamlit: <http://localhost:8501>
- FastAPI Swagger/OpenAPI: <http://localhost:8000/docs>
- Grafana: <http://localhost:3000>

Prometheus is available to the other Compose services on the internal Docker network; its port is not published to the host by this Compose file. Use Grafana to view the provisioned monitoring dashboard.

Local Grafana defaults to username `admin` and password `admin` if no password is configured. Set `GRAFANA_ADMIN_PASSWORD` before using it beyond a local machine.

To see container status and logs:

```powershell
docker compose --env-file .env -f aws/docker-compose.aws.yml ps
docker compose --env-file .env -f aws/docker-compose.aws.yml logs -f api dashboard
```

Stop the services while preserving named volumes and local bind-mounted indexes:

```powershell
docker compose --env-file .env -f aws/docker-compose.aws.yml down
```

## Use the application

1. Open the Streamlit page.
2. Use the **＋** upload control to select a supported document and choose **Upload and index**.
3. Ask a question about the indexed document.
4. Read the answer and its confidence breakdown. Click a citation to display the associated source passage and page or slide when available.
5. Use **Documents** to review indexed files and chunk counts.
6. Use **Compare retrieval** to inspect hybrid results beside dense-only results.

For a quick sample-corpus walkthrough, try questions about the Northstar handbook and FAQ after running the seed command. The sample corpus is demonstration data, not factual company guidance.

## API reference

Interactive API documentation is available at `/docs` while the API is running.

| Method and path | Purpose |
|---|---|
| `GET /health` | API and vector-index health information. |
| `POST /v1/ask` | Retrieve evidence and generate a cited answer. |
| `GET /v1/documents` | List indexed documents and their chunk counts. |
| `POST /v1/ingest` | Upload and index a supported document. |
| `POST /v1/compare` | Compare hybrid retrieval results with dense-only results. |
| `GET /metrics` | Prometheus metrics endpoint; hidden from the public OpenAPI schema. |

Example question request:

```json
{
  "query": "What does the handbook say about incident escalation?",
  "top_k": 5,
  "retrieval_top_k": 10
}
```

Example using curl:

```bash
curl -X POST http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"What does the handbook say about incident escalation?"}'
```

Upload a document:

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -F "file=@./document.pdf"
```

The answer response includes the answer text, source citations, retrieved source information, confidence details, and support status. Exact response fields are documented in Swagger at `/docs`.

## Evaluation

The repository includes a 63-question dataset: 44 direct questions, 6 multi-hop questions, 6 ambiguous questions, and 7 unanswerable questions. Evaluation code measures answer match, faithfulness, retrieval, citation accuracy/coverage, completeness, and confidence-related measures.

Saved reports compare fixed-size, recursive, and semantic chunking. The results below are from the stored evaluation runs, not a promise of performance on every corpus:

| Chunking strategy | Answer token F1 | Source recall@k | Citation accuracy | LLM-judge faithfulness |
|---|---:|---:|---:|---:|
| Fixed-size | 0.6676 | 1.0000 | 0.9783 | 1.0000 |
| Recursive | 0.6582 | 1.0000 | 1.0000 | 0.9900 |
| Semantic | 0.4249 | 0.9732 | 0.9200 | 0.8000 |

Answer token F1 measures overlap with expected answers; it is not the same as a human-rated overall accuracy score. Source recall is used for comparing chunking strategies because changing chunk boundaries changes chunk IDs. In these saved results, recursive performed nearly as well as fixed-size on answer F1 and had the highest citation accuracy. Semantic chunking scored lower on this dataset.

### Re-run the comparison

The evaluation dataset references six source documents. To reproduce the saved reports, make those exact source files available under `data/raw`, start the required services and model, then run from the repository root:

```bash
python -m src.pipeline --raw-dir data/raw --compare-chunking-strategies
```

The saved dataset, reports, and comparison summary are under `data/evaluation/`. Evaluation uses the configured LLM judge when enabled and can take a long time on CPU-only machines. Preserve the original reports before rerunning if you want to compare historical results.

## AWS deployment

The AWS Compose configuration runs ChromaDB, Ollama, the API, Streamlit, Prometheus, and Grafana. The API is bound to EC2 localhost; Streamlit and Grafana are published on ports 8501 and 3000. Restrict those ports to trusted IP addresses in the EC2 security group. Use an EC2 IAM role for S3 access where possible.

### Build and push the image from Windows PowerShell

Prerequisites: AWS CLI configured with an ECR push profile, Docker Desktop running, an existing ECR repository, and permission to push to that repository. Replace the placeholders below with your AWS account ID, region, repository name, and profile.

```powershell
$AccountId = "<AWS_ACCOUNT_ID>"
$Region = "ap-south-1"
$Repository = "<ECR_REPOSITORY_NAME>"
$Profile = "<AWS_CLI_PROFILE>"
$Registry = "$AccountId.dkr.ecr.$Region.amazonaws.com"
$Image = "$Registry/${Repository}:latest"

aws ecr get-login-password --region $Region --profile $Profile | docker login --username AWS --password-stdin $Registry
docker build -t $Image .
docker push $Image
```

Wait for `Login Succeeded` and a successful push before updating EC2.

### Pull and restart services on EC2

SSH into the instance, change to the repository directory, and set the Compose variables to match your ECR image and S3 bucket. The following example shows the pattern; replace placeholders with your own values:

```bash
cd /home/ec2-user/rag-hybrid-search

export ECR_IMAGE_URI="<AWS_ACCOUNT_ID>.dkr.ecr.ap-south-1.amazonaws.com/<ECR_REPOSITORY_NAME>:latest"
export AWS_REGION="ap-south-1"
export S3_BUCKET_NAME="<S3_BUCKET_NAME>"

sudo env ECR_IMAGE_URI="$ECR_IMAGE_URI" AWS_REGION="$AWS_REGION" S3_BUCKET_NAME="$S3_BUCKET_NAME" \
  docker compose -f aws/docker-compose.aws.yml pull api dashboard

sudo env ECR_IMAGE_URI="$ECR_IMAGE_URI" AWS_REGION="$AWS_REGION" S3_BUCKET_NAME="$S3_BUCKET_NAME" \
  docker compose -f aws/docker-compose.aws.yml up -d --force-recreate api dashboard

sudo env ECR_IMAGE_URI="$ECR_IMAGE_URI" AWS_REGION="$AWS_REGION" S3_BUCKET_NAME="$S3_BUCKET_NAME" \
  docker compose -f aws/docker-compose.aws.yml ps
```

For a first deployment, start the supporting services too:

```bash
sudo env ECR_IMAGE_URI="$ECR_IMAGE_URI" AWS_REGION="$AWS_REGION" S3_BUCKET_NAME="$S3_BUCKET_NAME" \
  docker compose -f aws/docker-compose.aws.yml up -d
```

The indexer is an optional one-shot tool for downloading and indexing objects already present under the S3 raw prefix:

```bash
sudo env ECR_IMAGE_URI="$ECR_IMAGE_URI" AWS_REGION="$AWS_REGION" S3_BUCKET_NAME="$S3_BUCKET_NAME" \
  docker compose -f aws/docker-compose.aws.yml --profile tools run --rm indexer
```

The EC2 role needs the S3 permissions required by the selected workflow, such as listing and reading objects for indexing and uploading objects when documents are uploaded through the API. Keep the bucket private unless public access is a deliberate requirement.

## Monitoring

Prometheus scrapes the API's `/metrics` endpoint every 15 seconds and retains data for 7 days in Compose. Grafana is provisioned with a Prometheus data source and the RAG Admin dashboard in `aws/rag-admin-overview.json`.

The dashboard includes API availability, request rate, 5xx error rate, p95 question latency, average answer confidence, question request counts, supported and unsupported answer outcomes, and the latest Ollama call status. Some panels show **No data** until the corresponding API events have occurred within the selected time range.

## Repository structure

```text
.
├── .dockerignore                    # Files excluded from Docker image builds
├── .env.example                     # Safe example configuration; no credentials
├── .gitignore                       # Generated files, indexes, and secrets excluded from Git
├── Dockerfile                       # Python application image and OCR dependencies
├── aws/
│   ├── docker-compose.aws.yml       # App, databases, Ollama, and monitoring services
│   ├── grafana-dashboard-provider.yml # Loads the provisioned dashboard
│   ├── grafana-datasource.yml       # Connects Grafana to Prometheus
│   ├── package_source.py            # Packages source for deployment
│   ├── prometheus.yml               # API metrics scrape configuration
│   ├── rag-admin-overview.json      # Grafana dashboard panels
│   └── stack.yaml                   # AWS infrastructure template
├── data/
│   ├── evaluation/                  # QA dataset, reports, and generated exports
│   ├── raw/                          # Local input documents; contents are Git-ignored
│   └── sample_corpus/               # Optional Northstar demo documents
├── logs/                             # Runtime logs; generated files are Git-ignored
├── notebooks/                       # Exploration and development notebooks
├── scripts/
│   └── seed_sample_data.py          # Indexes the demo corpus
├── src/
│   ├── api.py                       # FastAPI routes, request handling, and metrics
│   ├── bm25_store.py                # Persistent BM25 text records
│   ├── chunking.py                  # Fixed-size, recursive, and semantic chunking
│   ├── citations.py                 # Citation verification and confidence scoring
│   ├── config.py                    # Model, storage, retrieval, and chunk settings
│   ├── dashboard.py                 # Streamlit user interface
│   ├── deduplication.py             # Near-duplicate chunk detection
│   ├── embeddings.py                # Embedding generation
│   ├── evaluation.py                # Dataset, metrics, and evaluation reports
│   ├── exception.py                 # Pipeline exception types
│   ├── export_chunks.py             # Chunk export utilities
│   ├── generation.py                # Ollama prompts and answer generation
│   ├── index_s3_documents.py        # Download and index documents from S3
│   ├── indexing.py                  # Keep ChromaDB and BM25 indexes in sync
│   ├── ingestion.py                 # Parse files and extract OCR text
│   ├── logger.py                    # Application logging setup
│   ├── pipeline.py                  # Ingestion, indexing, and evaluation orchestration
│   ├── preprocessing.py             # Text normalization and metadata handling
│   ├── reranking.py                 # Cross-encoder reranking
│   ├── retrieval.py                 # Dense, sparse, and hybrid retrieval
│   └── vector_store.py              # ChromaDB operations
├── storage/
│   ├── bm25/                         # Persistent BM25 index files; Git-ignored
│   └── chroma/                       # ChromaDB persistence; Git-ignored
├── requirements.txt                # Pinned Python dependencies
├── README.md                       # Project guide and runbook
└── LICENSE                         # Project license
```

## Security notes

- Never commit `.env`, access keys, tokens, or real credentials. `.env` is ignored by Git; `.env.example` contains placeholders/defaults only.
- Prefer an EC2 IAM role over long-lived AWS access keys.
- Keep the S3 bucket private and grant only the permissions the application needs.
- Change Grafana's default password and limit public access to ports 3000 and 8501.
- The API port is bound to EC2 localhost in the AWS Compose file. Use a trusted SSH tunnel or a secured reverse proxy to reach it remotely.
- The Compose setup is intended for a project/demo deployment. Add HTTPS, authentication, and production access controls before exposing it to untrusted users.

## Known limitations and future work

- CPU-only Ollama generation can take several minutes per question depending on the EC2 instance, prompt size, and model load.
- Evaluation results are based on the included 63-question dataset and its six source documents. More representative documents and human-reviewed questions would provide stronger evidence of general performance.
- Confidence values and LLM-judge scores are estimates and should be interpreted with the displayed citations and evaluation methodology.
- The evaluation source documents referenced in the dataset must be supplied separately under `data/raw` to reproduce those reports.
- Deployment currently uses a manual image build, push, and EC2 update workflow; CI/CD automation can be added later.

## License

See [`LICENSE`](LICENSE).
