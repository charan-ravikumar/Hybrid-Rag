# Changelog

## 2026-12-27

### Fixed
- `POST /v1/retrieve` and the over-budget view are documented as making no model call, but both ran the HyDE query expansion, one paid model call per
  new question outside the daily budget. They now search with the question as asked. `POST /v1/ask` and `/v1/answer` are unchanged.
- The README said that the API still retrieves without Snowflake credentials. It does not: the self-check fails and queries answer 503. The README and the
  `app/bootstrap.py` docstring now say so.
- `LICENSE` holds only the MIT text, so that GitHub can recognise it. The attribution of the Qasper data moved to `NOTICE`.
- A full `pytest` run on a fresh clone failed when the reranker model was not cached. That test now skips, as its marker says.
- `# noqa` comments use a form that ruff parses (44 warnings on every CI run). No code changed.
- `transformers` 5.25.0 instead of 5.23.0 (CVE-2026-145808, in its server command, which this project does not run).

### Added
- `scripts/verify_evidence.py` recomputes the README's result tables from the committed per-question rows and checks every run checksum and
  pre-registration hash. It needs only numpy, and runs in CI and in the test suite.
- README: what each technique was worth, load tests on both stores, engineering decisions with their costs, how to read the results.
- `docs/archive/2026-12-11_clustered_holm_numbers.md` is back. `eval/PREREGISTRATION.md` and the claims log point to it for the numbers as first reported.

### Changed
- The pre-registration hash rule moved from `eval/run_retrieval_eval.py` to `eval/prereg.py`, which needs only the standard library.
- Links use the repository's current name, Hybrid-Rag.
