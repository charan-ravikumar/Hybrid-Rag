# Advanced RAG

[![CI](https://github.com/charan-ravikumar/Advanced-Rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/charan-ravikumar/Advanced-Rag/actions/workflows/ci.yml)

Question answering over scientific papers ([Qasper](https://allenai.org/data/qasper)): hybrid retrieval, answers with verified citations, a FastAPI service and a Streamlit client.

- **Retrieval**: dense vector search (Snowflake Arctic embeddings, with the paper and section title in each chunk, and a HyDE rewrite of the question) plus BM25 keyword search, both on Qdrant Cloud, fused with weighted reciprocal rank fusion (RRF).
- **Answers**: Claude on Snowflake Cortex behind a gateway with timeouts, bounded retries, a circuit breaker and typed errors. Answers are structured claims, each citing the passages it relies on with a word-for-word quote. Every citation and quote is checked against the passages that were sent, and the model may abstain.
- **Service**: async FastAPI endpoints, Pydantic schemas, answers as server-sent events, rate limits, strict input validation, OpenAPI docs.
- **Evaluation**: offline retrieval and generation evaluation with a pre-registered protocol, paired bootstrap comparisons and a single run on Qasper's official test set.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit app<br/>app/] -->|HTTP / SSE| API
    subgraph Server["API process (no local model, no local index)"]
        API[FastAPI<br/>api/] --> SVC[RagService<br/>rag_core/]
        SVC --> RET[Retriever: dense + BM25,<br/>weighted RRF fusion<br/>rag/]
    end
    subgraph Snowflake["Snowflake Cortex"]
        EMB[AI_EMBED<br/>Arctic embeddings]
        LLM[AI_COMPLETE<br/>HyDE rewrite and answers]
    end
    subgraph Qdrant["Qdrant Cloud"]
        COL[(dense + bm25 vectors)]
    end
    SVC -->|rewrite, answer| LLM
    RET -->|query vectors| EMB
    RET -->|search| COL
```

The Streamlit app is only a client of the API. Every model call goes to Snowflake Cortex and Qdrant is the only index, so the API process loads no model.

## How a question is answered

```mermaid
flowchart LR
    Q[Question] --> G[Validation, rate limit, daily budget]
    G --> C{Answer cache}
    C -- hit --> A
    C -- miss --> H[HyDE rewrite]
    H --> E[Embed]
    E --> V[Vector search]
    G --> L[BM25 search]
    V --> F[Weighted RRF fusion]
    L --> F
    F --> X[Token-budgeted context]
    X --> LLM[LLM gateway]
    LLM --> A[Structured claims with checked quotes, or abstention]
```

- **Ingestion** ([rag/ingestion.py](rag/ingestion.py), [scripts/ingest.py](scripts/ingest.py)): offset-preserving chunking, deterministic chunk ids, incremental upserts, and an ingest signature that refuses to write to a store built with different chunking code.
- **Retrieval** ([rag/retriever.py](rag/retriever.py), [rag/fusion.py](rag/fusion.py)): one `Retriever` used by both the service and the evaluation runner, with per-stage latency.
- **Generation** ([rag_core/](rag_core)): `LLMGateway` with a per-call timeout, retry with backoff and jitter, a circuit breaker and typed errors. The answer is requested with a per-request JSON schema whose source ids are the ids that were sent ([rag_core/claims.py](rag_core/claims.py)); a reply that does not follow it is reported as invalid and the passages are shown instead. Only complete, cited answers are cached.
- **Safety and cost**: prompt-injection escaping of questions and passages, a daily answer budget, per-key rate limits, masked tracing by default. API keys are read from the environment only and are never logged.
- **Tracing**: optional OpenTelemetry tracing ([rag_core/otel_tracing.py](rag_core/otel_tracing.py)) exported to Langfuse and, optionally, any OTLP backend. A tracing failure never changes an answer.

## API

Interactive docs at `/docs` once the server is running. Errors are `{"error": {"code", "message"}}`.

| Method and path | What it does |
|---|---|
| `POST /v1/ask` | the answer as server-sent events: `sources`, then `token` events, then `done` |
| `POST /v1/answer` | the same pipeline as one JSON body |
| `POST /v1/retrieve` | retrieval only: the best passages, no model call |
| `POST /v1/feedback` | a thumbs up or down for an answer |
| `GET /v1/health` | liveness |
| `GET /v1/ready` | readiness, with a self-check of the index, models and keys |
| `GET /v1/meta` | what is running, the limits and the daily budget |
| `GET /v1/observability` | the shared Langfuse metrics snapshot |

- **Order of checks:** authentication, readiness, per-key rate limit (429), question validation (422), queue limit (503), daily budget.
- **Rate limiting** ([api/limits.py](api/limits.py)): per session id or client address; limits come from `app.*` in [config.yaml](config.yaml).
- **Validation** ([api/schemas.py](api/schemas.py)): unknown fields are refused, ids must be plain tokens, bodies over 16 KB are rejected, and control characters are removed from the question.
- **Authentication:** none by default. Set `ADVRAG_API_TOKEN` to require `Authorization: Bearer <token>` on everything except `/v1/health`.

```bash
curl -N -X POST http://127.0.0.1:8000/v1/ask -H "Content-Type: application/json" -d '{"question": "What dataset do they use?"}'
```

## Evaluation

The configuration was frozen with a protocol written before the run ([eval/PREREGISTRATION_final.md](eval/PREREGISTRATION_final.md)), then measured once on Qasper's official test set (416 papers, 1,450 questions), opened only through [eval/heldout.py](eval/heldout.py). Brackets are 95% bootstrap intervals over questions. The test text is not in the repository.

**Retrieval** (1,208 answerable questions with annotated evidence, 10 passages retrieved, hybrid search, no reranker):

| Setup | Embeddings | Chunk text | Query | nDCG@10 | Evidence-F1@10 |
|---|---|---|---|---|---|
| Baseline | MiniLM | raw | as asked | 0.476 [0.459, 0.494] | 0.151 [0.145, 0.157] |
| **Served** | Arctic (Cortex) | title and section header | HyDE | **0.598 [0.581, 0.615]** | **0.175 [0.169, 0.181]** |

**Answers** (all 1,450 questions, official Qasper metrics, 0-100 scale):

| System | Answer-F1 | Evidence-F1 |
|---|---|---|
| **This system** (5 retrieved passages sent) | **54.97 [52.94, 56.99]** | **51.39 [49.53, 53.19]** |
| Whole paper as context, no retrieval | 58.76 [56.89, 60.62] | |
| LED-base, published ([Dasigi et al., 2021](https://arxiv.org/abs/2105.03011)) | 33.63 | 29.85 |
| Human, published | 60.92 | 71.62 |

Giving the model the whole paper scores 3.8 points higher on Answer-F1 but costs about three times as much per correct answer. LED-base is a fine-tuned 2021 model, so it is a reference point and not a like-for-like comparison.

The served app uses the same configuration; only the corpus differs (the 281 development papers instead of the 416 test papers).

Method:

- Train/dev/test splits are by paper, not by question.
- Arms, metrics, comparisons and the decision rule are fixed in advance; deviations are appended, never rewritten.
- Paired per-question bootstrap, 5,000 resamples ([eval/compare.py](eval/compare.py)).
- Retrieval evaluation calls only `Retriever.retrieve`: no model, no network.

## Quick start

Requires Python 3.13.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps

# Only if the Qdrant collection does not exist yet (needs the QDRANT_* and SNOWFLAKE_* variables; resumable)
.venv/bin/python scripts/ingest.py --strategy recursive

.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000   # terminal 1: the API
.venv/bin/python -m streamlit run app/streamlit_app.py                  # terminal 2: the UI
```

On Windows, use `python -m venv .venv` and `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

Without Snowflake credentials the API still retrieves and the app shows the passages. Keep the API bound to 127.0.0.1 unless `ADVRAG_API_TOKEN` is set.

### Configuration

Settings live in [config.yaml](config.yaml). Environment variables (`.env.example` lists the names only):

| Variable | Read by | Purpose |
|---|---|---|
| `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | API | the index ([runbook](docs/runbook_qdrant.md)) |
| `SNOWFLAKE_ACCOUNT_URL`, `SNOWFLAKE_PAT` | API | query embeddings, the HyDE rewrite and answers |
| `SNOWFLAKE_WAREHOUSE` | API | optional; otherwise the user's default warehouse |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | API | optional tracing and metrics |
| `ADVRAG_API_TOKEN` | API and UI | optional shared bearer token |
| `ADVRAG_API_URL` | UI | where the API is (default `http://127.0.0.1:8000`) |
| `APP_ACCESS_CODE` | UI | optional access code for the page |

`APP_ACCESS_CODE`, `ADVRAG_API_TOKEN` and `ADVRAG_API_URL` are not read from `.env` by the Python entry points: export them in the shell.

### Tests

```bash
pytest --fast -p no:cacheprovider -q -rs   # everyday run, skips tests marked slow
pytest -p no:cacheprovider -q -rs          # full run
```

The suite is hermetic: it blocks non-loopback network access and uses fake providers instead of real keys.

## Docker

`compose.yaml` runs the API and the UI from one image. The image holds code and packages only; the index and API keys are supplied at run time.

```bash
docker compose run --rm --build ingest   # only if the collection does not exist yet
docker compose up --build                # API on http://127.0.0.1:8000/docs, UI on http://127.0.0.1:8501
docker compose down
```

Ports are published on `127.0.0.1` only. Put the Qdrant and Snowflake variables in your shell or a `.env` file. A hosted copy can run on Streamlit Community Cloud: see [docs/deploy_streamlit.md](docs/deploy_streamlit.md).

## Continuous integration

Pull requests and pushes to `main` run [ci.yml](.github/workflows/ci.yml): ruff, mypy on `rag_core`, the fast tests, Qdrant and Postgres integration tests against service containers, a Docker build with a smoke test, and `pip-audit` on the runtime lock. Ignored advisories are listed with their reasons in [pip-audit-ignore.txt](.github/pip-audit-ignore.txt).

## Repository map

| Path | What it holds |
|---|---|
| [rag/](rag) | chunking, embedders, lexical index, fusion, retriever, ingestion |
| [rag_core/](rag_core) | answer path: service, gateway, prompts, structured claims, cache, tracing |
| [api/](api) | FastAPI service and its Python client |
| [db/](db) | the stores: Qdrant (served), local Chroma (offline) and Postgres (experimental) |
| [app/](app) | Streamlit app, a client of the API |
| [eval/](eval) | pre-registrations, runners, metrics, paired comparison, datasets |
| [scripts/](scripts) | ingestion, builds, diagnostics |
| [observability/](observability) | logging setup, Grafana dashboard and alert rules |
| [tests/](tests) | unit, property and integration tests |
| [docs/](docs) | runbooks and deployment notes |

## Limitations

- Answer quality is measured on one benchmark with token-overlap metrics, and repeating a run does not reproduce the answers exactly.
- One process: rate limits and the daily budget are in memory, and there are no user accounts, only an optional shared token.
- Prompt-injection defences are tested with scripted providers, not measured against a real model.
- The served corpus is small (281 papers); behaviour at a larger scale has not been measured.
- HyDE adds latency: one extra model call and one extra embedding before the search can start.

## License

Code: MIT ([LICENSE](LICENSE)). Data: Qasper (Dasigi et al., 2021, Allen Institute for AI), CC BY 4.0; the Qasper files in `eval/datasets/` keep that license.
