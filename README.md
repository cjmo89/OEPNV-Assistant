# ÖPNV Knowledge Assistant

A local-first retrieval-augmented generation (RAG) assistant for public transport technical documentation, with a focus on the General Transit Feed Specification (GTFS).

The project explores how large language models can help transport engineers and software developers navigate complex specifications by retrieving relevant passages and generating answers grounded in those passages, rather than relying solely on the model's training data.

It is a standalone Python prototype designed to demonstrate an end-to-end RAG architecture, with particular emphasis on retrieval quality, source traceability and configurable model inference.

## Features

- **Document ingestion:** Markdown documents are split into overlapping chunks with source metadata and character offsets.
- **Persistent vector storage:** PostgreSQL and pgvector store document embeddings independently of the query process.
- **Dense retrieval:** Semantic similarity search using query and document embeddings.
- **Lexical retrieval:** PostgreSQL full-text search for exact terminology, identifiers and technical fields.
- **Hybrid retrieval:** Reciprocal Rank Fusion (RRF) combines semantic and lexical search results without requiring their scores to share a common scale.
- **Cross-encoder reranking:** A second-stage relevance model scores query–chunk pairs and selects the strongest candidates for generation.
- **Grounded answer generation:** Retrieved passages are supplied to an LLM as context, with instructions to cite sources and acknowledge insufficient evidence.
- **Source traceability:** Responses include a numbered source list with document paths and chunk IDs.
- **Local inference:** Model endpoints are configurable through environment variables, with an Ollama-based configuration provided for local execution.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[GTFS Markdown reference] --> B[Overlapping chunks]
        B --> C[Embedding model]
        C --> D[(PostgreSQL + pgvector)]
    end

    subgraph Retrieval and generation
        Q[User question] --> E[Query embedding]
        E --> F[Dense search]
        Q --> G[Full-text search]
        D --> F
        D --> G
        F --> H[Reciprocal Rank Fusion]
        G --> H
        H --> I[Cross-encoder reranking]
        I --> J[Context construction]
        Q --> K[LLM]
        J --> K
        K --> L[Answer with source references]
    end
```

The diagram shows the default retrieval pipeline. Dense-only and hybrid modes can be selected independently to compare their behavior.

### Retrieval strategies

| Mode | Approach | Default result count |
| --- | --- | ---: |
| `dense` | Exact cosine-distance search in pgvector | 3 |
| `hybrid` | Dense and lexical retrieval, combined using RRF | 3 |
| `rerank` | Hybrid retrieval followed by cross-encoder reranking | 3 |

In hybrid mode, each first-stage retriever returns up to 10 candidates. In rerank mode, the top 10 fused results are passed to the cross-encoder before selecting the final context.

Dense search currently uses exact nearest-neighbor retrieval. PostgreSQL full-text search uses a GIN index.

### Why use hybrid retrieval?

Semantic retrieval helps locate relevant passages even when a question is phrased differently from the documentation. Lexical retrieval complements it by matching domain-specific identifiers such as `stop_lat`, `stop_lon` and `trip_id`. Reranking provides an additional relevance check before the selected text reaches the language model.

## Technology stack

| Component | Technology |
| --- | --- |
| Language | Python 3.14+ |
| Dependency management | uv |
| Database | PostgreSQL 17 |
| Vector storage and search | pgvector |
| Lexical search | PostgreSQL full-text search |
| Model client | OpenAI Python SDK |
| Local model serving | Ollama |
| Generation model (example configuration) | Qwen3 8B |
| Embedding model (example configuration) | Qwen3 Embedding 0.6B |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` via Sentence Transformers |
| Development tooling | pytest, Ruff |
| Database deployment | Docker Compose |

## Getting started

### Prerequisites

- Python 3.14 or newer
- [uv](https://docs.astral.sh/uv/)
- Docker with Docker Compose
- [Ollama](https://ollama.com/) or a compatible model endpoint that supports both embeddings and the OpenAI Responses API

Local model inference requires adequate available RAM or GPU memory. The reranker may download its model weights on first use.

### 1. Clone the repository

```bash
git clone https://github.com/cjmo89/OEPNV-Assistant.git
cd OEPNV-Assistant
uv sync
```

### 2. Configure local models

Start Ollama if it is not already running and download the example models:

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
```

Create a local environment configuration:

```bash
cp .env.example .env
```

The supplied configuration uses the local Ollama endpoint:

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=qwen3:8b
EMBEDDING_MODEL=qwen3-embedding:0.6b
DATABASE_URL=postgresql://oepnv:oepnv@localhost:5432/oepnv
```

The database credentials above are intended for local development only. Do not commit a real API key or production credentials.

**Embedding compatibility:** the database schema expects 1024-dimensional vectors. If you change the embedding model, ensure that its output dimension matches the schema and re-ingest the reference document. Embeddings from different models should not be mixed, even if they have the same dimension.

### 3. Start the database and initialize the schema

```bash
docker compose up -d
docker compose exec -T postgres psql -U oepnv -d oepnv < schema.sql
```

The database container exposes PostgreSQL on localhost and uses a persistent Docker volume.

### 4. Ingest the documentation

```bash
uv run oepnv-knowledge-assistant --ingest
```

This loads the GTFS reference, splits it into chunks, generates embeddings and stores the resulting records in PostgreSQL. Re-ingestion replaces the existing chunk collection.

### 5. Start the assistant

```bash
uv run oepnv-knowledge-assistant
```

Alternatively, select a retrieval strategy explicitly:

```bash
uv run oepnv-knowledge-assistant --retrieval dense
uv run oepnv-knowledge-assistant --retrieval hybrid
uv run oepnv-knowledge-assistant --retrieval rerank
```

Enter a question at the prompt. Submit an empty line or press Ctrl+C to exit.

## Example questions

- Which fields define the geographic coordinates of a stop?
- What is the difference between `routes.txt` and `trips.txt`?
- Which file defines the order of stops along a trip?
- Can a vehicle visit the same stop more than once during a trip?
- In welchen Feldern werden die geografischen Koordinaten einer Haltestelle gespeichert?

For example, the stop-coordinate question should retrieve passages describing `stop_lat` and `stop_lon` in the GTFS specification. Answers include source references that allow the retrieved material to be inspected directly.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

Key files:

```text
.
├── compose.yaml                 # PostgreSQL / pgvector container
├── schema.sql                   # Database schema and full-text index
├── .env.example                 # Local inference configuration
├── pyproject.toml               # Project and dependency configuration
├── data/
│   └── gtfs_schedule_reference.md
└── src/oepnv_knowledge_assistant/
    ├── main.py                  # CLI and pipeline orchestration
    ├── ingestion.py             # Document loading and chunking
    ├── embeddings.py            # Embedding generation and similarity
    ├── database.py              # Persistence and search queries
    ├── retrieval.py             # Reciprocal Rank Fusion
    ├── reranking.py             # Cross-encoder relevance scoring
    └── rag.py                   # Context construction and generation
```

## Current scope and future work

This project is a research and engineering prototype, not a production transit information system.

- The knowledge base currently consists of a GTFS Schedule reference snapshot, not live timetable or real-time transit data.
- Fixed-size character chunking can split tables or sections; structure-aware chunking is a potential improvement.
- English full-text search and an English-oriented reranker may be less reliable for multilingual queries.
- Grounding instructions and citations help users inspect answers, but they do not guarantee factual correctness or prevent every prompt-injection attempt.
- Systematic retrieval evaluation, latency benchmarking, scalable vector indexing and broader document ingestion are natural next steps.
- Production use would additionally require document-level access controls, operational monitoring and further security testing.

## Knowledge source

The bundled reference is a snapshot of the [GTFS Schedule Reference](https://gtfs.org/schedule/reference/). For authoritative and current specification details, consult the official GTFS documentation.

## Author

Carlos Manrique Ortega
