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
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "datasets" / "open_corpus"
HEADERS = {"User-Agent": "HeatDraft-OpenData-Fetcher/2.0"}
DATA_EXTS = (".csv", ".xlsx", ".xls", ".tsv", ".json", ".parquet", ".zip")
MAX_FILE_BYTES = 60 * 1024 * 1024  # 60 MB safety cap per file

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


def _get_json(url: str, extra_headers: dict[str, str] | None = None) -> Any:
    hdrs = dict(HEADERS)
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def _download_file(url: str, dest: Path) -> tuple[bool, str, int]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        data = dest.read_bytes()
        return True, hashlib.sha256(data).hexdigest(), len(data)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return True, hashlib.sha256(data).hexdigest(), len(data)


def _safe_filename(name: str) -> str:
    return name.replace(":", "_").replace("?", "_").replace("*", "_").replace('"', "_")


def fetch_figshare(slug: str, article_id: int) -> dict[str, Any]:
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = _get_json(f"https://api.figshare.com/v2/articles/{article_id}")
    prov: dict[str, Any] = {
        "slug": slug,
        "provider": "figshare",
        "article_id": article_id,
        "title": meta.get("title", "").replace("\n", " "),
        "doi": meta.get("doi", ""),
        "license": (meta.get("license") or {}).get("name", ""),
        "url": meta.get("url_public_html", ""),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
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
        try:
            _, sha, nbytes = _download_file(f["download_url"], out_dir / fname)
            prov["files"].append({"name": fname, "bytes": nbytes, "sha256": sha, "url": f["download_url"]})
            print(f"  [OK] {slug}/{fname} ({nbytes/1024:.1f} KB)", flush=True)
        except Exception as e:
            prov["files"].append({"name": fname, "error": str(e)})
            print(f"  [ERR] {slug}/{fname}: {e}", flush=True)
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def fetch_zenodo(slug: str, record_id: int) -> dict[str, Any]:
    out_dir = OUT_ROOT / slug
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
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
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
        dl_url = f["links"]["self"]
        try:
            _, sha, nbytes = _download_file(dl_url, out_dir / fname)
            prov["files"].append({"name": fname, "bytes": nbytes, "sha256": sha, "url": dl_url})
            print(f"  [OK] {slug}/{fname} ({nbytes/1024:.1f} KB)", flush=True)
        except Exception as e:
            prov["files"].append({"name": fname, "error": str(e)})
            print(f"  [ERR] {slug}/{fname}: {e}", flush=True)
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def fetch_github(slug: str, full_name: str) -> dict[str, Any]:
    out_dir = OUT_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    gh_hdrs = {"Accept": "application/vnd.github+json"}
    repo = _get_json(f"https://api.github.com/repos/{full_name}", extra_headers=gh_hdrs)
    branch = repo.get("default_branch", "main")
    tree = _get_json(
        f"https://api.github.com/repos/{full_name}/git/trees/{branch}?recursive=1",
        extra_headers=gh_hdrs,
    )
    prov: dict[str, Any] = {
        "slug": slug,
        "provider": "github",
        "repo": full_name,
        "branch": branch,
        "description": repo.get("description") or "",
        "license": (repo.get("license") or {}).get("spdx_id", ""),
        "url": repo.get("html_url", f"https://github.com/{full_name}"),
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": [],
    }
    for item in tree.get("tree", []):
        if item.get("type") != "blob":
            continue
        rel = item["path"]
        low = rel.lower()
        size = int(item.get("size", 0))
        is_readme = low in ("readme.md", "readme.txt")
        is_data = low.endswith(DATA_EXTS)
        # Skip noisy package/config json files
        if low.endswith(".json") and any(
            bad in low for bad in ("package.json", "tsconfig", "lock.json", ".vscode", "ipynb_checkpoints")
        ):
            continue
        if not (is_data or is_readme):
            continue
        if size > MAX_FILE_BYTES:
            prov["files"].append({"name": rel, "skipped": f"too_large ({size} bytes)"})
            continue
        quoted = urllib.parse.quote(rel)
        raw_url = f"https://raw.githubusercontent.com/{full_name}/{branch}/{quoted}"
        try:
            _, sha, nbytes = _download_file(raw_url, out_dir / rel)
            prov["files"].append({"name": rel, "bytes": nbytes, "sha256": sha, "url": raw_url})
            print(f"  [OK] {slug}/{rel} ({nbytes/1024:.1f} KB)", flush=True)
        except Exception as e:
            prov["files"].append({"name": rel, "error": str(e)})
            print(f"  [ERR] {slug}/{rel}: {e}", flush=True)
    (out_dir / "PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def _detect_physics_flags(cols: list[str]) -> list[str]:
    joined = " | ".join(str(c).lower() for c in cols)
    flags = []
    checks = [
        ("SMILES", ("smiles", "inchikey")),
        ("Rejection", ("reject", "removal", "transmis", "r_obs", "r_real")),
        ("PWP/A", ("pwp", "permeab", "permeance", "lmh/bar", " a ", "water_perm")),
        ("Flux", ("flux", "lmh", "j_w", "jv")),
        ("Pressure", ("press", "tmp", "bar", "mpa", "kpa")),
        ("pH", ("ph",)),
        ("Temp", ("temp", "°c", "ºc", "celsius")),
        ("IonicStr/Salt", ("ionic", "ios", "nacl", "mgso4", "mgcl2", "salt", "conc", "cation", "anion", "tds")),
        ("Zeta/Charge", ("zeta", "zp", "charge", "iep")),
        ("MWCO/Pore", ("mwco", "pore", "radius", "rp")),
    ]
    for label, kws in checks:
        if any(kw in joined for kw in kws):
            flags.append(label)
    return flags


def inspect_corpus() -> str:
    """Profile every downloaded CSV/XLSX/JSON file and generate CATALOG.md."""
    lines = [
        "# Open-Access Membrane Dataset Corpus Catalog",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Source | File / Sheet | Rows | Cols | Detected Physical Columns |",
        "|---|---|---:|---:|---|",
    ]
    total_rows = 0
    total_tables = 0

    for prov_path in sorted(OUT_ROOT.glob("*/PROVENANCE.json")):
        slug = prov_path.parent.name
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        for fentry in prov.get("files", []):
            if "error" in fentry or "skipped" in fentry:
                continue
            fpath = prov_path.parent / fentry["name"]
            if not fpath.exists():
                continue
            low = fpath.name.lower()
            try:
                if low.endswith((".csv", ".tsv")):
                    sep = "\t" if low.endswith(".tsv") else ","
                    df = pd.read_csv(fpath, sep=sep, nrows=50000, on_bad_lines="skip")
                    flags = _detect_physics_flags(list(df.columns))
                    lines.append(f"| `{slug}` | `{fentry['name']}` | {len(df)} | {df.shape[1]} | {', '.join(flags)} |")
                    total_rows += len(df)
                    total_tables += 1
                elif low.endswith((".xlsx", ".xls")):
                    xl = pd.ExcelFile(fpath)
                    for sh in xl.sheet_names[:8]:
                        df = xl.parse(sh)
                        if len(df) == 0:
                            continue
                        flags = _detect_physics_flags(list(df.columns))
                        lines.append(
                            f"| `{slug}` | `{fentry['name']}` :: `{sh}` | {len(df)} | {df.shape[1]} | {', '.join(flags)} |"
                        )
                        total_rows += len(df)
                        total_tables += 1
                elif low.endswith(".json") and fpath.name != "PROVENANCE.json":
                    obj = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                        cols = list(obj[0].keys())
                        flags = _detect_physics_flags(cols)
                        lines.append(
                            f"| `{slug}` | `{fentry['name']}` (JSON list) | {len(obj)} | {len(cols)} | {', '.join(flags)} |"
                        )
                        total_rows += len(obj)
                        total_tables += 1
                    elif isinstance(obj, dict):
                        lines.append(
                            f"| `{slug}` | `{fentry['name']}` (JSON dict) | {len(obj)} keys | - | - |"
                        )
            except Exception as e:
                lines.append(f"| `{slug}` | `{fentry['name']}` | ERR | - | {str(e)[:60]} |")

    lines.append("")
    lines.append(f"**Total profiled tables:** {total_tables} · **Total raw rows across tables:** {total_rows:,}")
    md = "\n".join(lines) + "\n"
    (OUT_ROOT / "CATALOG.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=== Downloading Figshare datasets ===", flush=True)
    for slug, aid in FIGSHARE_TARGETS:
        try:
            fetch_figshare(slug, aid)
        except Exception as e:
            print(f"  [FAIL] {slug}: {e}", flush=True)

    print("\n=== Downloading Zenodo datasets ===", flush=True)
    for slug, rid in ZENODO_TARGETS:
        try:
            fetch_zenodo(slug, rid)
        except Exception as e:
            print(f"  [FAIL] {slug}: {e}", flush=True)

    print("\n=== Downloading GitHub research datasets ===", flush=True)
    for slug, repo in GITHUB_TARGETS:
        try:
            fetch_github(slug, repo)
        except Exception as e:
            print(f"  [FAIL] {slug}: {e}", flush=True)

    print("\n=== Profiling downloaded tables ===", flush=True)
    md = inspect_corpus()
    print(md)


if __name__ == "__main__":
    main()
