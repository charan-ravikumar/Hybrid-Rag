# Hybrid RAG: cited question answering over scientific papers

[![CI](https://github.com/charan-ravikumar/Hybrid-Rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/charan-ravikumar/Hybrid-Rag/actions/workflows/ci.yml)

**[Live demo](https://advanced-rag.streamlit.app/)** (free hosting: if it is asleep, press the wake-up button and wait about a minute)

Ask a question about a research paper and get an answer in which every claim carries a word-for-word quote that code has checked against the source. The system says so when the paper does not contain the answer.

The project covers the whole path: ingestion, hybrid retrieval, a guarded LLM gateway, an async API, a UI, and an evaluation that decided which techniques to keep. Several popular ones were measured and left out.

| Measured once on Qasper's official test set (416 papers, 1,450 questions) | Baseline | This system |
|---|---|---|
| Retrieval, nDCG@10 (1,208 answerable questions) | 0.476 [0.459, 0.494] | **0.598 [0.581, 0.615]** |
| Answers, official Answer-F1 | 33.63 (LED-base, published 2021) | **54.97 [52.94, 56.99]** |

Check these numbers yourself in a few seconds, without API keys or models:

```bash
pip install numpy && python scripts/verify_evidence.py
```

**Stack:** Python 3.13, FastAPI, Qdrant Cloud, Snowflake Cortex (Arctic embeddings, Claude), Streamlit, OpenTelemetry, Langfuse, Docker, GitHub Actions.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit client] -->|HTTP / SSE| API
    subgraph Server["API process: loads no model, holds no index"]
        API[FastAPI] --> SVC[RagService]
        SVC --> RET[Retriever]
    end
    subgraph Snowflake["Snowflake Cortex"]
        EMB[Arctic embeddings]
        LLM[Claude: HyDE passage, answers]
    end
    subgraph Qdrant["Qdrant Cloud"]
        COL[(dense + BM25 vectors)]
    end
    SVC -->|gateway: timeout, retry, breaker| LLM
    RET -->|query vectors| EMB
    RET -->|two searches per query| COL
```

One question, end to end:

```mermaid
flowchart LR
    Q[Question] --> G[Validation, rate limit,<br/>queue limit, daily budget]
    G --> C{Answer cache}
    C -- hit --> A
    C -- miss --> H[HyDE: a hypothetical<br/>answer passage]
    H --> S["Dense + BM25 search<br/>for the question and the passage"]
    S --> F[Weighted RRF over<br/>four ranked lists]
    F --> X[Top 5 passages,<br/>token budget]
    X --> L[LLM with a per-request<br/>JSON schema]
    L --> V[Check every citation<br/>and quote in code]
    V --> A[Cited claims, or abstention]
```

## What each technique was worth

Each step was compared with the one before it on 870 development questions (281 papers) under a rule written down before the run: adopt it only if the 95% interval of the paired difference is above zero.

| Step | nDCG@10 | Difference [95% interval] | Decision |
|---|---|---|---|
| R0: MiniLM embeddings, dense + BM25, weighted RRF | 0.457 | | baseline |
| R1: Snowflake Arctic embeddings | 0.488 | vs R0: +0.032 [+0.018, +0.045] | adopted |
| R2: paper and section title in each chunk | 0.528 | vs R1: +0.040 [+0.028, +0.051] | adopted |
| R3: LLM query rewriting | 0.503 | vs R2: -0.025 [-0.040, -0.010] | **rejected: it made retrieval worse** |
| R4: HyDE | 0.559 | vs R2: +0.031 [+0.018, +0.043] | adopted |

Also tested and not adopted, on smaller development sets: Qwen3 embeddings (no gain, higher latency), a cheaper answer model (one tenth of the cost, but the quality loss could not be ruled out), and int8 and adaptive reranking.

The plain cross-encoder reranker is a mixed result. It helped on one held-out split (0.456 to 0.514) and not on the development set used to test the faster variants (0.500 without, 0.481 with). It also took about 1.2 s per query on a CPU. It is available in the code and is not served.

## Engineering decisions

| Decision | Why | Cost |
|---|---|---|
| Dense and BM25 search together | Questions mix paraphrase with exact names of datasets and methods | Two searches per query, run at the same time |
| RRF instead of adding scores | It uses only ranks, so cosine similarity and BM25 need no calibration | Ignores how large a score gap is |
| HyDE at query time | +0.031 nDCG@10 in the ablation above | One more model call before the search: retrieval p50 went from 0.9 s to 3.2 s |
| Claims as structured output with quotes | A citation number alone does not show support; a quote can be checked in code | Longer replies; long answers are asked for a second time if the format is invalid |
| No failover after the first token | Joining two models' text would produce an answer neither wrote | The client gets a typed error and the partial answer |
| Bounded queue that answers 503 | Without it, overload pushed p95 latency to about 28 s | Clients must retry |
| Retrieved passages when the budget or the model is gone | The user still gets something true | Lower retrieval quality, because HyDE is skipped too |

## Evaluation

The protocol, the arms and the decision rule were written before the run ([eval/PREREGISTRATION_final.md](eval/PREREGISTRATION_final.md)), the configuration was frozen, and the official test set was opened once through [eval/heldout.py](eval/heldout.py). Intervals are 95% bootstrap intervals over questions.

**Retrieval** (1,208 answerable questions with annotated evidence, top 10 passages, no reranker):

| Setup | nDCG@10 | Evidence-F1@10 |
|---|---|---|
| Baseline (R0) | 0.476 [0.459, 0.494] | 0.151 [0.145, 0.157] |
| **Served (R4)** | **0.598 [0.581, 0.615]** | **0.175 [0.169, 0.181]** |

**Answers** (all 1,450 questions, Qasper's official metrics, 0 to 100):

| System | Answer-F1 | Evidence-F1 |
|---|---|---|
| **This system**, 5 passages sent | **54.97 [52.94, 56.99]** | **51.39 [49.53, 53.19]** |
| Same model, whole paper sent, no retrieval | 58.76 [56.89, 60.62] | |
| LED-base, published ([Dasigi et al., 2021](https://arxiv.org/abs/2105.03011)) | 33.63 | 29.85 |
| Human, published | 60.92 | 71.62 |

How to read this:

- **Sending the whole paper scores higher.** Retrieval gives up 3.8 points of Answer-F1 and costs about a third as much per correct answer ($0.012 against $0.042). On one short paper long context wins; retrieval pays off on cost, and is the only option when the source does not fit in the context.
- **LED-base is a reference point, not a like-for-like baseline.** It is a fine-tuned 2021 model, and part of the gap simply reflects a newer language model.
- **Deviations are recorded, not hidden.** One of them changed how an earlier split was reported after its results were known. The original numbers are in [docs/archive](docs/archive/2026-12-11_clustered_holm_numbers.md).

`scripts/verify_evidence.py` recomputes the tables on this page from the per-question rows in [runs/](runs), checks the run folders' checksums and the hash of every pre-registration, and runs in CI. It does not repeat the model calls. Every other published number is in [docs/CLAIMS_LOG.md](docs/CLAIMS_LOG.md) with its run folder and scope.

## Load tests

`POST /v1/retrieve` only: no model call, no reranker. Open loop, 30 s per rate, two runs each, API and load generator on one Apple M1. "Sustained" means the highest rate within the p95 limit with at most 1% failed requests.

| Store | p95 limit | Sustained requests/s, before | After | What changed |
|---|---|---|---|---|
| Local Chroma | 300 ms | 20 and 20 | 35 and 50 | Global lock removed, legs in parallel, bounded worker pools |
| Qdrant Cloud (served) | 1,000 ms | 5 and 5 | 10 and 20 | 16 database workers instead of 4 |

At 20 requests/s on Chroma, p95 went from 164 and 92 ms to 36 and 32 ms. These are results from one laptop, not a capacity promise. They were measured with local MiniLM query embeddings, so they do not include Cortex embedding time.

## API

Interactive documentation is at `/docs`. Errors are `{"error": {"code", "message"}}`.

| Method and path | What it does |
|---|---|
| `POST /v1/ask` | the answer as server-sent events: `sources`, `token` events, `done` |
| `POST /v1/answer` | the same pipeline as one JSON body |
| `POST /v1/retrieve` | hybrid search with the question as asked: passages only, no model call, so no HyDE |
| `POST /v1/feedback` | a thumbs up or down for an answer |
| `GET /v1/health`, `/v1/ready`, `/v1/meta` | liveness; readiness with a self-check; limits and daily budget |
| `GET /v1/observability` | a cached snapshot of the Langfuse metrics |

A query passes these checks in order: authentication (optional bearer token), readiness, rate limit (429), validation (422), queue limit (503), daily budget.

```bash
curl -N -X POST http://127.0.0.1:8000/v1/ask -H "Content-Type: application/json" -d '{"question": "What dataset do they use?"}'
```

## Run it

Requires Python 3.13, a Qdrant Cloud cluster (the free tier is enough) and a Snowflake account with Cortex. Without them the server starts, `/v1/ready` lists what is missing and queries answer 503. If the embedding service fails while running, search falls back to keywords and the response says so.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.lock && .venv/bin/pip install -e . --no-deps
cp .env.example .env     # then fill in the values you have

# Only if the Qdrant collection does not exist yet (needs the QDRANT_* and SNOWFLAKE_* variables; resumable)
.venv/bin/python scripts/ingest.py --strategy recursive

.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000   # terminal 1: the API
.venv/bin/python -m streamlit run app/streamlit_app.py                  # terminal 2: the UI
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`. With Docker: `docker compose up --build` (ports are published on 127.0.0.1 only).

| Variable | Purpose |
|---|---|
| `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY` | the index ([runbook](docs/runbook_qdrant.md)) |
| `SNOWFLAKE_ACCOUNT_URL`, `SNOWFLAKE_PAT`, `SNOWFLAKE_WAREHOUSE` (optional) | embeddings, HyDE and answers |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` | optional tracing |
| `ADVRAG_API_TOKEN`, `ADVRAG_API_URL`, `APP_ACCESS_CODE` | optional API token, API address for the UI, page access code. Export these in the shell: they are not read from `.env` |

All other settings are in [config.yaml](config.yaml). To host the UI, see [docs/deploy_streamlit.md](docs/deploy_streamlit.md).

## Tests

```bash
pytest --fast -p no:cacheprovider -q     # about a minute; blocks network access, uses fake providers
python scripts/verify_evidence.py        # the published numbers against the evidence
```

CI runs ruff, mypy on the answer path, the fast tests, the evidence check, integration tests against real Qdrant and Postgres containers, a Docker smoke test and pip-audit.

## Repository map

| Path | What it holds |
|---|---|
| [rag/](rag) | chunking, embedders, fusion, retriever, query transforms, ingestion |
| [rag_core/](rag_core) | answer path: service, LLM gateway, structured claims, citation checks, cache, tracing |
| [api/](api), [app/](app) | FastAPI service; Streamlit client |
| [db/](db) | stores: Qdrant (served), Chroma (offline), Postgres with pgvector (experiment) |
| [eval/](eval), [runs/](runs) | protocols, runners, metrics; the saved results of every run |
| [tests/](tests), [docs/](docs) | unit, property and integration tests; runbooks, claims log |

Good places to start reading: [rag/retriever.py](rag/retriever.py), [rag_core/gateway.py](rag_core/gateway.py) and [rag_core/claims.py](rag_core/claims.py).

## Limitations

- Quality is measured on one benchmark with token-overlap metrics, and a repeated run does not reproduce the answers exactly.
- The served corpus is small (281 papers). Larger corpora have not been measured.
- HyDE runs before the search starts. Searching with the original question while the passage is being written would save time and has not been tried.
- Rate limits and the daily budget live in one process's memory. Several replicas would each count on their own.
- Prompt-injection defences are tested with scripted providers, not measured against a real model.

## License

Code: MIT ([LICENSE](LICENSE)). The Qasper files in `eval/datasets/` are CC BY 4.0 (Dasigi et al., 2021, Allen Institute for AI); see [NOTICE](NOTICE).
