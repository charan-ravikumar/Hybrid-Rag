"""scripts/verify_evidence.py: the README's numbers equal the committed evidence, and the checker notices when they do not."""

import hashlib
import shutil

from scripts import verify_evidence as ve


def test_every_published_number_matches_its_evidence(capsys):
    assert ve.main() == 0, capsys.readouterr().out


def test_an_edited_preregistration_is_reported_but_an_appended_deviation_is_not(tmp_path):
    for suffix in (".md", ".sha256"):
        shutil.copy(ve.ROOT / "eval" / f"PREREGISTRATION_h13{suffix}", tmp_path)
    doc = tmp_path / "PREREGISTRATION_h13.md"
    original = doc.read_bytes()
    doc.write_bytes(original.rstrip() + b"\n\n## Deviations\n\nadded later\n")
    assert ve.broken_preregistrations(tmp_path) == []
    doc.write_bytes(original.replace(b"H13", b"H14", 1))
    assert ve.broken_preregistrations(tmp_path) == ["PREREGISTRATION_h13"]


def test_a_changed_or_missing_run_file_is_reported(tmp_path):
    run = tmp_path / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "summary.json").write_text("{}")
    digest = hashlib.sha256(b"{}").hexdigest()
    (run / "SHA256SUMS").write_text(f"{digest}  summary.json\n")
    assert ve.broken_checksums(tmp_path / "runs") == []
    (run / "summary.json").write_text('{"nDCG@10": 0.99}')
    assert len(ve.broken_checksums(tmp_path / "runs")) == 1
    (run / "summary.json").unlink()
    assert len(ve.broken_checksums(tmp_path / "runs")) == 1


def test_a_number_missing_from_the_readme_fails(tmp_path, monkeypatch):
    (tmp_path / "README.md").write_text("no numbers here")
    numbers = ve.published_numbers()
    monkeypatch.setattr(ve, "published_numbers", lambda: numbers)
    monkeypatch.setattr(ve, "ROOT", tmp_path)
    assert ve.main() == 1
