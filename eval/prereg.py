"""The pre-registration hash rule, in a module that needs only the standard library.

A pre-registration may only be APPENDED to, under a ``## Deviations`` heading. The recorded hash therefore covers the text before that heading, in the
CRLF form in which it was first written. That is why a plain ``sha256sum -c`` of these files fails: it hashes today's line endings and the appended
deviations too. ``python scripts/verify_evidence.py`` applies this rule to every pre-registration.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PREREG_DEVIATIONS_MARKER = "## Deviations"


def preregistration_info(path: Path, hash_file: Path) -> dict | None:
    """sha256 of the pre-registration, recorded in every run's config.json.

    ``sha256_original_text`` covers the text BEFORE a ``## Deviations`` section (appending deviations must not change
    it); ``sha256_file`` covers the whole file. If a recorded hash exists and the original text no longer matches it,
    the run is refused: the pre-registration may only be appended to.
    """
    path = Path(path)
    if not path.exists():
        return None
    text = path.read_bytes()
    data = text.replace(b"\r\n", b"\n")  # editors may rewrite line endings; the text is what is pinned
    cut = data.find(("\n" + PREREG_DEVIATIONS_MARKER).encode())
    original = (data if cut < 0 else data[:cut].rstrip() + b"\n").replace(b"\n", b"\r\n")  # canonical CRLF form, as first recorded
    info = {"path": str(path), "sha256_original_text": hashlib.sha256(original).hexdigest(),
            "sha256_file": hashlib.sha256(text).hexdigest(), "has_deviations_section": cut >= 0, "recorded_sha256": None}
    hash_file = Path(hash_file)
    if hash_file.exists():
        info["recorded_sha256"] = hash_file.read_text(encoding="utf-8").split()[0]
        if info["recorded_sha256"] != info["sha256_original_text"]:
            raise SystemExit("REFUSED: the pre-registration text no longer matches its recorded sha256 "
                             "(it may only be appended to, under '## Deviations').")
    return info
