"""Recompute the published numbers from the committed run folders. No API key, no model, no network; numpy is the only dependency.

    pip install numpy
    python scripts/verify_evidence.py            # exit code 1 if anything does not match

What it checks:
  1. every pre-registration still matches the hash recorded before its runs (``eval/prereg.py``: only a Deviations section may be appended);
  2. every run folder still matches its SHA256SUMS;
  3. the README's result tables, recomputed from the per-question rows with the same bootstrap (5,000 resamples, seed 0) and looked up in README.md,
     so that a number cannot be edited in the README without its evidence, or the other way round.

What it does NOT show: that a new run would give the same answers. The per-question rows are the output of paid model calls; repeating those calls
needs credentials, and the generated answers vary between runs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.compare import RESAMPLES, SEED, load_rows, metric_by_question, paired_bootstrap  # noqa: E402
from eval.prereg import preregistration_info  # noqa: E402

TEST_RETRIEVAL = "runs/final/20261210T100529Z_15bc2e90_test_paper"
TEST_GENERATION = "runs/final/20261210T140441Z_15bc2e90_test_generation"
DEV_ABLATION = "runs/eval/20261209T183253Z_875d5d16_dev_paper"  # the run eval/final_freeze.json was decided on
LOAD_TESTS = {
    "local Chroma, before": ("20261128T062622Z_ca94082c_before", "20261128T063418Z_ca94082c_before"),
    "local Chroma, after": ("20261128T072158Z_fa4c1730_after", "20261128T072702Z_fa4c1730_after"),
    "Qdrant Cloud, before": ("20261201T061534Z_077f18e6_qdrant_dbw4", "20261201T061849Z_077f18e6_qdrant_dbw4"),
    "Qdrant Cloud, after": ("20261201T063537Z_840b9837_qdrant_final", "20261201T063844Z_840b9837_qdrant_final"),
}


def interval(values: Iterable[float], digits: int, scale: float = 1.0) -> str:
    """``mean [low, high]`` as the README prints it."""
    b = paired_bootstrap([v * scale for v in values], RESAMPLES, SEED)  # the bootstrap of a mean: the values play the role of the differences
    return f"{b['mean_diff']:.{digits}f} [{b['ci_low']:.{digits}f}, {b['ci_high']:.{digits}f}]"


def difference(rows: list[dict], x: str, y: str, metric: str) -> str:
    a, b = metric_by_question(rows, x, metric), metric_by_question(rows, y, metric)
    d = paired_bootstrap([a[q] - b[q] for q in sorted(a.keys() & b.keys())], RESAMPLES, SEED)
    return f"{d['mean_diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"


def broken_preregistrations(folder: Path) -> list[str]:
    broken = []
    for hash_file in sorted(folder.glob("PREREGISTRATION*.sha256")):
        try:
            found = preregistration_info(hash_file.with_suffix(".md"), hash_file) is not None
        except SystemExit:
            found = False
        if not found:
            broken.append(hash_file.stem)
    return broken


def broken_checksums(runs: Path) -> list[str]:
    broken = []
    for sums in sorted(runs.rglob("SHA256SUMS")):
        for line in sums.read_text(encoding="utf-8").splitlines():
            digest, name = line.split("  ", 1)
            target = sums.parent / name
            if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                broken.append(str(target.relative_to(runs.parent)))
    return broken


def published_numbers() -> list[tuple[str, str]]:
    """``(what it is, the exact text the README must contain)``, all recomputed."""
    out: list[tuple[str, str]] = []
    rows = load_rows(ROOT / TEST_RETRIEVAL)
    for arm, name in (("R0", "baseline"), ("R4", "served")):
        for metric in ("nDCG@10", "OfficialEvidenceF1@10"):
            out.append((f"official test, {name}, {metric}", interval(metric_by_question(rows, arm, metric).values(), 3)))
    rows = load_rows(ROOT / TEST_GENERATION)
    for arm, name, metric in (("B1_short", "this system", "OfficialAnswerF1"), ("B1_long", "this system", "OfficialEvidenceF1"),
                              ("B5_short", "whole paper", "OfficialAnswerF1")):
        out.append((f"official test, {name}, {metric}", interval(metric_by_question(rows, arm, metric).values(), 2, 100.0)))
    rows = load_rows(ROOT / DEV_ABLATION)
    for x, y in (("R1", "R0"), ("R2", "R1"), ("R3", "R2"), ("R4", "R2")):
        out.append((f"dev ablation, {x} minus {y}, nDCG@10", difference(rows, x, y, "nDCG@10")))
    for name, folders in LOAD_TESTS.items():
        rates = sorted(json.loads((ROOT / "runs" / "load" / f / "summary.json").read_text(encoding="utf-8"))["sustained_qps"] for f in folders)
        out.append((f"load test, {name}, sustained requests/s", " and ".join(f"{r:g}" for r in rates)))
    return out


def main() -> int:
    failures = 0
    for title, broken in (("pre-registrations match their recorded hash", broken_preregistrations(ROOT / "eval")),
                          ("run folders match their SHA256SUMS", broken_checksums(ROOT / "runs"))):
        failures += len(broken)
        print(f"{'FAIL' if broken else 'ok  '}  {title}" + "".join(f"\n        {b}" for b in broken))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, text in published_numbers():
        found = text in readme
        failures += not found
        print(f"{'ok  ' if found else 'FAIL'}  {name}: {text}" + ("" if found else "   <- not in README.md"))
    print(f"\n{failures} problem(s)" if failures else "\nEvery published number matches its evidence.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
