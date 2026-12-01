"""Unit tests for heatdraft/data/fetch_open_datasets.py (fixes P-128..P-135)."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from heatdraft.data.fetch_open_datasets import (
    _detect_physics_flags,
    _download_file,
    _md_escape,
    _safe_filename,
    _safe_relpath,
    _validate_https_url,
    inspect_corpus,
)


def test_safe_filename_and_relpath_block_traversal_and_windows_reserved(tmp_path: Path):
    """Verify P-128: path traversal, absolute paths, Windows device names, illegal chars."""
    assert _safe_filename('a:b?c*d"e<f>g|h.csv') == "a_b_c_d_e_f_g_h.csv"
    assert _safe_filename("CON.csv") == "_CON.csv"
    assert _safe_filename("aux") == "_aux"
    assert _safe_filename("normal.xlsx.") == "normal.xlsx"

    with pytest.raises(ValueError):
        _safe_relpath(tmp_path, "../escape.csv")
    with pytest.raises(ValueError):
        _safe_relpath(tmp_path, "nested/../../escape.csv")
    with pytest.raises(ValueError):
        _safe_relpath(tmp_path, "/etc/passwd")
    with pytest.raises(ValueError):
        _safe_relpath(tmp_path, "C:/Windows/system.ini")

    safe = _safe_relpath(tmp_path, "sub/dir/CON.csv")
    assert safe.is_relative_to(tmp_path.resolve())
    assert safe.name == "_CON.csv"


def test_validate_https_url_and_atomic_streaming_download_limits(tmp_path: Path):
    """Verify P-129 & P-134: https:// only, streaming MAX_FILE_BYTES cap, checksum check, atomic replace."""
    with pytest.raises(ValueError):
        _validate_https_url("http://example.com/file.csv")
    with pytest.raises(ValueError):
        _validate_https_url("file:///etc/passwd")
    assert _validate_https_url("https://example.com/file.csv") == "https://example.com/file.csv"

    payload = b"a,b\n1,2\n3,4\n"
    expected_md5 = hashlib.md5(payload).hexdigest()
    expected_sha = hashlib.sha256(payload).hexdigest()

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    dest = tmp_path / "data.csv"

    # 1. Exceeding max_bytes aborts and leaves zero leftover dest or .part files
    with patch("heatdraft.data.fetch_open_datasets._urlopen_with_retry", return_value=_FakeResp(payload)):
        with pytest.raises(ValueError, match="safety cap"):
            _download_file("https://example.com/data.csv", dest, max_bytes=4)
    assert not dest.exists()
    assert list(tmp_path.glob("*.part")) == []

    # 2. Checksum mismatch rejects download atomically
    with patch("heatdraft.data.fetch_open_datasets._urlopen_with_retry", return_value=_FakeResp(payload)):
        with pytest.raises(ValueError, match="Checksum mismatch"):
            _download_file("https://example.com/data.csv", dest, expected_checksum="md5:" + "0" * 32)
    assert not dest.exists()

    # 3. Valid download succeeds and returns (sha256, nbytes) — no dead bool (P-135)
    with patch("heatdraft.data.fetch_open_datasets._urlopen_with_retry", return_value=_FakeResp(payload)):
        sha, nbytes = _download_file("https://example.com/data.csv", dest, expected_checksum=f"md5:{expected_md5}")
    assert sha == expected_sha and nbytes == len(payload)
    assert dest.read_bytes() == payload

    # 4. Corrupted cached file is detected via checksum and automatically re-downloaded!
    dest.write_bytes(b"CORRUPTED")
    with patch("heatdraft.data.fetch_open_datasets._urlopen_with_retry", return_value=_FakeResp(payload)):
        sha2, nbytes2 = _download_file("https://example.com/data.csv", dest, expected_checksum=f"md5:{expected_md5}")
    assert sha2 == expected_sha and nbytes2 == len(payload)
    assert dest.read_bytes() == payload


def test_detect_physics_flags_has_zero_substring_false_positives():
    """Verify P-130: no false positives on hydrophobic, concentration, sorption, carbonate, or English 'a'."""
    false_cols = [
        "hydrophobic_index",
        "phosphate_mg_l",
        "TrOC concentration (mg/L)",
        "adsorption_ratio",
        "carbonate_alkalinity",
        "is a valid compound",
    ]
    assert _detect_physics_flags(false_cols) == []

    true_cols = [
        "SMILES",
        "TrOC Rejection (%)",
        "Pure water permeability (LMH/bar)",
        "Permeate Flux (LMH)",
        "Pressure (bar)",
        "Operating pH",
        "Temperature (°C)",
        "NaCl (g/L)",
        "Zeta potential (mV)",
        "MWCO (Da)",
    ]
    flags = _detect_physics_flags(true_cols)
    assert flags == [
        "SMILES",
        "Rejection",
        "PWP/A",
        "Flux",
        "Pressure",
        "pH",
        "Temp",
        "IonicStr/Salt",
        "Zeta/Charge",
        "MWCO/Pore",
    ]


def test_inspect_corpus_profiles_zip_and_escapes_markdown(tmp_path: Path):
    """Verify P-132: Markdown escaping, ZIP profiling, and UTC timestamp."""
    ds_dir = tmp_path / "demo_slug"
    ds_dir.mkdir()
    csv_name = "pipe_test.csv"
    pd.DataFrame({"Operating pH": [7.0, 8.0], "Rejection (%)": [90.0, 95.0]}).to_csv(ds_dir / csv_name, index=False)

    zpath = ds_dir / "bundle.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("inner.csv", "a,b\n1,2\n")
        zf.writestr("notes.txt", "hi")

    prov = {
        "slug": "demo_slug",
        "files": [
            {"name": csv_name, "bytes": 40, "sha256": "abc"},
            {"name": "bundle.zip", "bytes": 100, "sha256": "def"},
        ],
    }
    (ds_dir / "PROVENANCE.json").write_text(json.dumps(prov), encoding="utf-8")

    md = inspect_corpus(out_root=tmp_path)
    assert "Z\n" in md  # UTC ISO timestamp
    assert "`pipe_test.csv` | 2 | 2 | Rejection, pH" in md
    assert "`bundle.zip` (ZIP archive) | 2 files | 1 data" in md
    assert _md_escape("col|with\npipe`tick") == "col\\|with pipe'tick"
