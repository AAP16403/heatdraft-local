"""Download and inspect open-access NF/RO membrane rejection datasets with full provenance.

Sources:
  - Figshare (ACS ES&T, HKU, etc.) via official Figshare REST API
  - Zenodo via official Zenodo REST API
  - GitHub open research repositories (tabular data files + README only, via GitHub API)

Saves every source into datasets/open_corpus/<slug>/ with PROVENANCE.json + SHA-256 hashes,
then profiles every tabular file for row counts and physical parameter coverage, writing
datasets/open_corpus/CATALOG.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "datasets" / "open_corpus"
HEADERS = {"User-Agent": "HeatDraft-OpenData-Fetcher/2.1"}
DATA_EXTS = (".csv", ".xlsx", ".xls", ".tsv", ".json", ".parquet", ".zip")
MAX_FILE_BYTES = 60 * 1024 * 1024  # 60 MB safety cap per file
_STREAM_CHUNK_BYTES = 64 * 1024
_CSV_PREVIEW_LIMIT = 50_000
_MAX_EXCEL_SHEETS = 12

_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_NOISY_PATH_PARTS = (".ipynb_checkpoints", ".vscode", "__pycache__", "node_modules")

FIGSHARE_TARGETS: list[tuple[str, int]] = [
    ("figshare_25431100_est_trocs_polyamide", 25431100),
    ("figshare_22272254_est_inorg_ions", 22272254),
    ("figshare_29477063_hku_omp_membranes", 29477063),
    ("figshare_32091626_est_tfn_membranes", 32091626),
    ("figshare_31573588_negative_rejection", 31573588),
]

ZENODO_TARGETS: list[tuple[str, int]] = [
    ("zenodo_17732831_pharma_pest_pfas_membranes", 17732831),
    ("zenodo_18328556_phenolics_nf270", 18328556),
    ("zenodo_14764699_sea4value_nf", 14764699),
]

GITHUB_TARGETS: list[tuple[str, str]] = [
    ("github_open_membrane_database", "Open-Membrane-Database/membranes"),
    ("github_effortV_piml_hmps", "effortV/PIML-understanding-the-rejection-mechanism-of-HMPs"),
    ("github_nohyeong_est_inorg_ml", "Nohyeong/EST_inorg_ML"),
    ("github_ruoyuwang16_natwater_nf", "ruoyuwang16/NATWATER-22-0394-Data-and-Codes"),
    ("github_yuanjiZhang717_loose_nf", "yuanjiZhang717/loose-nanofiltration"),
    ("github_effortV_pa_nf_bo", "effortV/Mechanism-guided-design-of-polyamide-nanofiltration-membranes-for-salt-desalination-via-BO"),
    ("github_atlantis111_dynamic_pfas", "Atlantis111/_dynamicStreams_PFAS_RejectionPrediction"),
    ("github_xuanugly_gonf", "xuanugly/GONF"),
    ("github_yingtaoluo_nf_dl", "yingtaoluo/Nanofiltration-Membrane-Deep-Learning"),
    ("github_ignaczgerg_osn_solvent", "ignaczgerg/osn-solvent-model"),
    ("github_liubo520_osn_hift", "Liubo-520/OSN-HiFT"),
    ("github_chemengml_mp_fo", "ChemEngML/MP_FO_ML"),
]


def _utc_now_iso() -> str:
    """Return timezone-aware UTC ISO-8601 timestamp (P-134)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_https_url(url: str) -> str:
    """Enforce https:// URL scheme before any network request (P-134)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Refusing non-HTTPS or malformed URL: {url!r}")
    return url


def _safe_filename(name: str) -> str:
    """Sanitize a single path component for Windows & POSIX without traversal (P-128)."""
    clean = str(name).replace("\\", "/").split("/")[-1]
    clean = re.sub(r'[:?*"<>|\x00-\x1f]', "_", clean)
    clean = clean.strip(" .")
    if not clean or clean in {".", ".."}:
        raise ValueError(f"Unsafe or empty filename component: {name!r}")
    stem = clean.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED:
        clean = f"_{clean}"
    return clean


def _safe_relpath(base_dir: Path, raw_rel: str) -> Path:
    """Sanitize every path component and verify the resolved path stays inside base_dir (P-128)."""
    norm = str(raw_rel).replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Absolute path rejected: {raw_rel!r}")
    parts = [p for p in norm.split("/") if p]
    if not parts:
        raise ValueError(f"Empty relative path rejected: {raw_rel!r}")
    safe_parts: list[str] = []
    for p in parts:
        if p in {".", ".."}:
            raise ValueError(f"Path traversal component rejected: {raw_rel!r}")
        safe_parts.append(_safe_filename(p))
    base_resolved = base_dir.resolve()
    candidate = (base_resolved.joinpath(*safe_parts)).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise ValueError(f"Resolved path escapes base directory: {raw_rel!r}")
    return candidate


def _parse_expected_checksum(checksum: str | None) -> tuple[str, str] | None:
    """Parse API checksum ('md5:<hex>', 'sha256:<hex>', or raw 32/64-char hex)."""
    if not checksum:
        return None
    s = str(checksum).strip().lower()
    if ":" in s:
        algo, hex_val = s.split(":", 1)
        algo = algo.strip()
        hex_val = hex_val.strip()
        if algo in {"md5", "sha256"} and re.fullmatch(r"[0-9a-f]+", hex_val):
            return algo, hex_val
        return None
    if re.fullmatch(r"[0-9a-f]{32}", s):
        return "md5", s
    if re.fullmatch(r"[0-9a-f]{64}", s):
        return "sha256", s
    return None


def _hash_file_streaming(path: Path) -> tuple[str, str, int]:
    """Compute (sha256, md5, nbytes) by streaming in chunks."""
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    nbytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h_sha.update(chunk)
            h_md5.update(chunk)
            nbytes += len(chunk)
    return h_sha.hexdigest(), h_md5.hexdigest(), nbytes


def _urlopen_with_retry(
    req: urllib.request.Request,
    *,
    timeout: int = 30,
    max_retries: int = 3,
) -> Any:
    """Open URL with exponential backoff retry on HTTP 429 / 5xx / transient network errors (P-131)."""
    _validate_https_url(req.full_url)
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            retryable = exc.code in {429, 500, 502, 503, 504} or (
                exc.code == 403 and exc.headers.get("X-RateLimit-Remaining") == "0"
            )
            if not retryable or attempt == max_retries - 1:
                raise
            retry_after = exc.headers.get("Retry-After")
            wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else float(2 ** attempt)
            time.sleep(min(wait_s, 30.0))
        except urllib.error.URLError as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            time.sleep(float(2 ** attempt))
    assert last_exc is not None
    raise last_exc


def _get_json(url: str, extra_headers: dict[str, str] | None = None) -> Any:
    _validate_https_url(url)
    hdrs = dict(HEADERS)
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(url, headers=hdrs)
    with _urlopen_with_retry(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _download_file(
    url: str,
    dest: Path,
    *,
    expected_checksum: str | None = None,
    max_bytes: int = MAX_FILE_BYTES,
    extra_headers: dict[str, str] | None = None,
) -> tuple[str, int]:
    """Stream-download url atomically into dest with MAX_FILE_BYTES enforcement & checksum check (P-129, P-135)."""
    _validate_https_url(url)
    parsed_chk = _parse_expected_checksum(expected_checksum)
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Verify cached file before trusting it (P-129)
    if dest.exists() and dest.stat().st_size > 0:
        sha_c, md5_c, nbytes_c = _hash_file_streaming(dest)
        if nbytes_c <= max_bytes:
            if parsed_chk is None:
                return sha_c, nbytes_c
            algo, expected_hex = parsed_chk
            actual = sha_c if algo == "sha256" else md5_c
            if actual == expected_hex:
                return sha_c, nbytes_c
            # Cached file failed checksum -> re-download cleanly

    hdrs = dict(HEADERS)
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(url, headers=hdrs)
    tmp_path = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    nbytes = 0
    try:
        with _urlopen_with_retry(req, timeout=60) as resp, tmp_path.open("wb") as out_fh:
            while True:
                chunk = resp.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                nbytes += len(chunk)
                if nbytes > max_bytes:
                    raise ValueError(f"Download exceeded safety cap ({nbytes} > {max_bytes} bytes): {url}")
                out_fh.write(chunk)
                h_sha.update(chunk)
                h_md5.update(chunk)
        sha_hex = h_sha.hexdigest()
        md5_hex = h_md5.hexdigest()
        if parsed_chk is not None:
            algo, expected_hex = parsed_chk
            actual = sha_hex if algo == "sha256" else md5_hex
            if actual != expected_hex:
                raise ValueError(f"Checksum mismatch ({algo}): expected {expected_hex}, got {actual} for {url}")
        os.replace(tmp_path, dest)
        return sha_hex, nbytes
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def fetch_figshare(slug: str, article_id: int) -> dict[str, Any]:
    out_dir = OUT_ROOT / _safe_filename(slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _get_json(f"https://api.figshare.com/v2/articles/{article_id}")
    prov: dict[str, Any] = {
        "slug": slug,
        "provider": "figshare",
        "article_id": article_id,
        "title": str(meta.get("title", "")).replace("\n", " "),
        "doi": meta.get("doi", ""),
        "license": (meta.get("license") or {}).get("name", ""),
        "url": meta.get("url_public_html", ""),
        "downloaded_at": _utc_now_iso(),
        "files": [],
    }
    for f in meta.get("files", []):
        fname = _safe_filename(f["name"])
        size = int(f.get("size", 0))
        if size > MAX_FILE_BYTES:
            prov["files"].append({"name": fname, "skipped": f"too_large ({size} bytes)"})
            continue
        if not (fname.lower().endswith(DATA_EXTS) or fname.lower().endswith((".txt", ".md"))):
            continue
        dest = _safe_relpath(out_dir, fname)
        expected_md5 = f.get("computed_md5") or f.get("supplied_md5")
        try:
            sha, nbytes = _download_file(f["download_url"], dest, expected_checksum=expected_md5)
            prov["files"].append({"name": fname, "bytes": nbytes, "sha256": sha, "url": f["download_url"]})
            print(f"  [OK] {slug}/{fname} ({nbytes / 1024:.1f} KB)", flush=True)
        except Exception as e:
            prov["files"].append({"name": fname, "error": str(e)})
            print(f"  [ERR] {slug}/{fname}: {e}", flush=True)
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def fetch_zenodo(slug: str, record_id: int) -> dict[str, Any]:
    out_dir = OUT_ROOT / _safe_filename(slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _get_json(f"https://zenodo.org/api/records/{record_id}")
    md = meta.get("metadata", {})
    prov: dict[str, Any] = {
        "slug": slug,
        "provider": "zenodo",
        "record_id": record_id,
        "title": md.get("title", ""),
        "doi": meta.get("doi", ""),
        "license": (md.get("license") or {}).get("id", ""),
        "url": (meta.get("links") or {}).get("self_html", f"https://zenodo.org/records/{record_id}"),
        "downloaded_at": _utc_now_iso(),
        "files": [],
    }
    for f in meta.get("files", []):
        fname = _safe_filename(f["key"])
        size = int(f.get("size", 0))
        if size > MAX_FILE_BYTES:
            prov["files"].append({"name": fname, "skipped": f"too_large ({size} bytes)"})
            continue
        if not (fname.lower().endswith(DATA_EXTS) or fname.lower().endswith((".txt", ".md"))):
            continue
        links = f.get("links") or {}
        # Prefer explicit content/download endpoint over metadata self link (P-134)
        dl_url = links.get("content") or links.get("download") or links.get("self")
        if not dl_url:
            prov["files"].append({"name": fname, "error": "missing download link"})
            continue
        dest = _safe_relpath(out_dir, fname)
        try:
            sha, nbytes = _download_file(dl_url, dest, expected_checksum=f.get("checksum"))
            prov["files"].append({"name": fname, "bytes": nbytes, "sha256": sha, "url": dl_url})
            print(f"  [OK] {slug}/{fname} ({nbytes / 1024:.1f} KB)", flush=True)
        except Exception as e:
            prov["files"].append({"name": fname, "error": str(e)})
            print(f"  [ERR] {slug}/{fname}: {e}", flush=True)
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def fetch_github(slug: str, full_name: str) -> dict[str, Any]:
    out_dir = OUT_ROOT / _safe_filename(slug)
    out_dir.mkdir(parents=True, exist_ok=True)
    gh_hdrs: dict[str, str] = {"Accept": "application/vnd.github+json"}
    gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if gh_token:
        gh_hdrs["Authorization"] = f"Bearer {gh_token.strip()}"
    repo = _get_json(f"https://api.github.com/repos/{full_name}", extra_headers=gh_hdrs)
    branch = str(repo.get("default_branch", "main"))
    quoted_branch = urllib.parse.quote(branch, safe="")
    tree = _get_json(
        f"https://api.github.com/repos/{full_name}/git/trees/{quoted_branch}?recursive=1",
        extra_headers=gh_hdrs,
    )
    tree_truncated = bool(tree.get("truncated", False))
    if tree_truncated:
        print(f"  [WARN] {slug}: GitHub recursive tree was truncated; some nested files may be omitted", flush=True)
    prov: dict[str, Any] = {
        "slug": slug,
        "provider": "github",
        "repo": full_name,
        "branch": branch,
        "tree_truncated": tree_truncated,
        "description": repo.get("description") or "",
        "license": (repo.get("license") or {}).get("spdx_id", ""),
        "url": repo.get("html_url", f"https://github.com/{full_name}"),
        "downloaded_at": _utc_now_iso(),
        "files": [],
    }
    for item in tree.get("tree", []):
        if item.get("type") != "blob":
            continue
        rel = str(item["path"])
        low = rel.lower()
        # Filter noisy checkpoint/cache directories across ALL extensions (P-134)
        if any(bad in low for bad in _NOISY_PATH_PARTS):
            continue
        size = int(item.get("size", 0))
        is_readme = low in ("readme.md", "readme.txt")
        is_data = low.endswith(DATA_EXTS)
        # Skip noisy package/config json files
        if low.endswith(".json") and any(
            bad in low for bad in ("package.json", "tsconfig", "lock.json")
        ):
            continue
        if not (is_data or is_readme):
            continue
        if size > MAX_FILE_BYTES:
            prov["files"].append({"name": rel, "skipped": f"too_large ({size} bytes)"})
            continue
        try:
            dest = _safe_relpath(out_dir, rel)
            safe_rel = dest.relative_to(out_dir.resolve()).as_posix()
        except ValueError as e:
            prov["files"].append({"name": rel, "error": str(e)})
            print(f"  [ERR] {slug}/{rel}: {e}", flush=True)
            continue
        quoted_path = urllib.parse.quote(rel, safe="/")
        raw_url = f"https://raw.githubusercontent.com/{full_name}/{quoted_branch}/{quoted_path}"
        try:
            sha, nbytes = _download_file(raw_url, dest)
            prov["files"].append({"name": safe_rel, "bytes": nbytes, "sha256": sha, "url": raw_url})
            print(f"  [OK] {slug}/{safe_rel} ({nbytes / 1024:.1f} KB)", flush=True)
        except Exception as e:
            prov["files"].append({"name": safe_rel, "error": str(e)})
            print(f"  [ERR] {slug}/{safe_rel}: {e}", flush=True)
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


# Word-boundary / token-aware regexes evaluated per column header (fixes P-130 false positives!)
_PHYSICS_FLAG_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SMILES", re.compile(r"\b(?:smiles|inchikey|inchi)\b", re.IGNORECASE)),
    ("Rejection", re.compile(r"\b(?:reject\w*|removal\w*|transmis\w*|r_obs|r_real|retention)\b", re.IGNORECASE)),
    (
        "PWP/A",
        re.compile(r"\b(?:pwp|permeab\w*|permeance|water_perm\w*|a_pwp|a_pwp_\w+)\b|lmh\s*/\s*bar", re.IGNORECASE),
    ),
    ("Flux", re.compile(r"\b(?:flux|lmh|j_w|j_v|jv|permeate_flux)\b", re.IGNORECASE)),
    (
        "Pressure",
        re.compile(r"\b(?:press\w*|tmp|mpa|kpa)\b|\(\s*bar\s*\)|\b(?:bar|psi)\b(?!\w)", re.IGNORECASE),
    ),
    # Strict token boundary so 'hydrophobic', 'phosphate', 'phenyl', 'aliphatic' NEVER match pH!
    ("pH", re.compile(r"(?<![a-z0-9])ph(?![a-z])", re.IGNORECASE)),
    ("Temp", re.compile(r"\b(?:temp\w*|celsius|kelvin)\b|[°º]\s*c\b", re.IGNORECASE)),
    # Excludes generic 'conc' (which matches drug/TrOC feed concentration, not ionic strength!)
    (
        "IonicStr/Salt",
        re.compile(
            r"\b(?:ionic\w*|ios|nacl|mgso4|mgcl2|cacl2|na2so4|kcl|salt|tds|salinity|conductivity|cation|anion)\b",
            re.IGNORECASE,
        ),
    ),
    ("Zeta/Charge", re.compile(r"\b(?:zeta|zp|charge|iep|isoelectric)\b", re.IGNORECASE)),
    # Excludes bare 'rp' substring so 'sorption'/'adsorption' NEVER match MWCO/Pore!
    ("MWCO/Pore", re.compile(r"\b(?:mwco|pore\w*|r_p|rp_nm|rp_m|radius|radii)\b", re.IGNORECASE)),
]


def _detect_physics_flags(cols: list[str]) -> list[str]:
    """Detect physical column families per header using word-boundary regexes (P-130)."""
    col_strs = [str(c) for c in cols]
    flags: list[str] = []
    for label, pat in _PHYSICS_FLAG_PATTERNS:
        if any(pat.search(c) for c in col_strs):
            flags.append(label)
    return flags


def _md_escape(text: Any) -> str:
    """Escape pipes, backticks, and newlines for safe GitHub Markdown table cells (P-132)."""
    return str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|").replace("`", "'")


def inspect_corpus(out_root: Path = OUT_ROOT) -> str:
    """Profile every downloaded CSV/TSV/XLSX/JSON/Parquet/ZIP file and generate CATALOG.md (P-132)."""
    lines = [
        "# Open-Access Membrane Dataset Corpus Catalog",
        "",
        f"Generated: {_utc_now_iso()}",
        "",
        "| Source | File / Sheet | Rows | Cols | Detected Physical Columns |",
        "|---|---|---:|---:|---|",
    ]
    total_rows = 0
    total_tables = 0

    for prov_path in sorted(out_root.glob("*/PROVENANCE.json")):
        slug = _md_escape(prov_path.parent.name)
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        for fentry in prov.get("files", []):
            if "error" in fentry or "skipped" in fentry:
                continue
            fpath = prov_path.parent / fentry["name"]
            if not fpath.exists():
                continue
            fname_esc = _md_escape(fentry["name"])
            low = fpath.name.lower()
            try:
                if low.endswith((".csv", ".tsv")):
                    sep = "\t" if low.endswith(".tsv") else ","
                    df = pd.read_csv(fpath, sep=sep, nrows=_CSV_PREVIEW_LIMIT + 1, on_bad_lines="skip")
                    truncated = len(df) > _CSV_PREVIEW_LIMIT
                    n_rows = _CSV_PREVIEW_LIMIT if truncated else len(df)
                    row_label = f"{n_rows}+ (truncated)" if truncated else str(n_rows)
                    flags = _detect_physics_flags(list(df.columns))
                    lines.append(f"| `{slug}` | `{fname_esc}` | {row_label} | {df.shape[1]} | {', '.join(flags)} |")
                    total_rows += n_rows
                    total_tables += 1
                elif low.endswith((".xlsx", ".xls")):
                    xl = pd.ExcelFile(fpath)
                    sheet_names = list(xl.sheet_names)
                    for sh in sheet_names[:_MAX_EXCEL_SHEETS]:
                        df = xl.parse(sh)
                        if len(df) == 0:
                            continue
                        flags = _detect_physics_flags(list(df.columns))
                        lines.append(
                            f"| `{slug}` | `{fname_esc}` :: `{_md_escape(sh)}` | {len(df)} | {df.shape[1]} | {', '.join(flags)} |"
                        )
                        total_rows += len(df)
                        total_tables += 1
                    if len(sheet_names) > _MAX_EXCEL_SHEETS:
                        omitted = len(sheet_names) - _MAX_EXCEL_SHEETS
                        lines.append(
                            f"| `{slug}` | `{fname_esc}` | - | - | ({omitted} additional sheets omitted) |"
                        )
                elif low.endswith(".parquet"):
                    df = pd.read_parquet(fpath)
                    flags = _detect_physics_flags(list(df.columns))
                    lines.append(f"| `{slug}` | `{fname_esc}` | {len(df)} | {df.shape[1]} | {', '.join(flags)} |")
                    total_rows += len(df)
                    total_tables += 1
                elif low.endswith(".zip"):
                    with zipfile.ZipFile(fpath, "r") as zf:
                        members = [m for m in zf.namelist() if not m.endswith("/")]
                        data_members = [m for m in members if m.lower().endswith(DATA_EXTS)]
                    lines.append(
                        f"| `{slug}` | `{fname_esc}` (ZIP archive) | {len(members)} files | {len(data_members)} data | - |"
                    )
                elif low.endswith(".json") and fpath.name != "PROVENANCE.json":
                    obj = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                        cols = list(obj[0].keys())
                        flags = _detect_physics_flags(cols)
                        lines.append(
                            f"| `{slug}` | `{fname_esc}` (JSON list) | {len(obj)} | {len(cols)} | {', '.join(flags)} |"
                        )
                        total_rows += len(obj)
                        total_tables += 1
                    elif isinstance(obj, dict):
                        lines.append(
                            f"| `{slug}` | `{fname_esc}` (JSON dict) | {len(obj)} keys | - | - |"
                        )
            except Exception as e:
                lines.append(f"| `{slug}` | `{fname_esc}` | ERR | - | {_md_escape(str(e)[:80])} |")

    lines.append("")
    lines.append(f"**Total profiled tables:** {total_tables} · **Total raw rows across tables:** {total_rows:,}")
    md = "\n".join(lines) + "\n"
    (out_root / "CATALOG.md").write_text(md, encoding="utf-8")
    return md


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    print("=== Downloading Figshare datasets ===", flush=True)
    for slug, aid in FIGSHARE_TARGETS:
        try:
            fetch_figshare(slug, aid)
        except Exception as e:
            failures.append(f"figshare/{slug}: {e}")
            print(f"  [FAIL] {slug}: {e}", flush=True)

    print("\n=== Downloading Zenodo datasets ===", flush=True)
    for slug, rid in ZENODO_TARGETS:
        try:
            fetch_zenodo(slug, rid)
        except Exception as e:
            failures.append(f"zenodo/{slug}: {e}")
            print(f"  [FAIL] {slug}: {e}", flush=True)

    print("\n=== Downloading GitHub research datasets ===", flush=True)
    for slug, repo in GITHUB_TARGETS:
        try:
            fetch_github(slug, repo)
        except Exception as e:
            failures.append(f"github/{slug}: {e}")
            print(f"  [FAIL] {slug}: {e}", flush=True)

    print("\n=== Profiling downloaded tables ===", flush=True)
    md = inspect_corpus()
    print(md)

    if failures:
        print(f"\n[SUMMARY] {len(failures)} target(s) failed:", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
