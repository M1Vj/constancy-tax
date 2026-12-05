"""Deterministic SHA-256 manifest generation, verification, and privacy-boundary scanning."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Sequence, Tuple


FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("gh_token", re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{30,}")),
    ("openai_sk", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("personal_email", re.compile(r"[A-Za-z0-9._%+\-]+@(?:gmail|yahoo|outlook|hotmail|icloud)\.com", re.IGNORECASE)),
    ("bearer_jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("local_home_path", re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._\-]+")),
    ("internal_harness", re.compile(r"(?:\.codex|\.colab_homes|colab_lease)", re.IGNORECASE)),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(
    results_dir: Path,
    manifest_path: Path,
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate deterministic SHA-256 manifest covering all result JSON/JSONL/NPZ files."""
    files_entry: Dict[str, Dict[str, Any]] = {}
    for p in sorted(results_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.resolve() == manifest_path.resolve():
            continue
        if p.name.startswith("."):
            continue
        rel = p.relative_to(results_dir).as_posix()
        files_entry[rel] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    manifest = {
        "schema_version": "constancy-tax-manifest-v1.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "file_count": len(files_entry),
        "files": files_entry,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_sha256_manifest(results_dir: Path, manifest_path: Path) -> Tuple[bool, List[str]]:
    """Verify every file listed in manifest matches its recorded SHA-256 checksum."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: List[str] = []
    for rel, info in manifest.get("files", {}).items():
        fpath = results_dir / rel
        if not fpath.is_file():
            errors.append(f"MISSING: {rel}")
            continue
        actual = sha256_file(fpath)
        if actual != info["sha256"]:
            errors.append(f"SHA_MISMATCH: {rel} expected={info['sha256']} actual={actual}")
    return (len(errors) == 0), errors


def scan_repo_privacy(repo_root: Path, skip_dirs: Sequence[str] = (".git", ".venv", "__pycache__", ".pytest_cache")) -> List[Dict[str, Any]]:
    """Scan all tracked/text files inside repo_root for secrets, personal emails, or profile leaks."""
    hits: List[Dict[str, Any]] = []
    skip_set = set(skip_dirs)
    for p in sorted(repo_root.rglob("*")):
        if any(part in skip_set for part in p.parts):
            continue
        if not p.is_file():
            continue
        # Inspect PNG text metadata chunks (tEXt / iTXt) instead of blindly skipping
        if p.suffix.lower() == ".png":
            try:
                raw_png = p.read_bytes()
                idx = 8
                while idx + 12 <= len(raw_png):
                    clen = int.from_bytes(raw_png[idx : idx + 4], "big")
                    ctype = raw_png[idx + 4 : idx + 8]
                    cdata = raw_png[idx + 8 : idx + 8 + clen]
                    idx += 12 + clen
                    if ctype in (b"tEXt", b"iTXt"):
                        txt_chunk = cdata.decode("utf-8", errors="ignore")
                        for rule_name, pat in FORBIDDEN_PATTERNS:
                            if pat.search(txt_chunk):
                                hits.append(
                                    {
                                        "file": p.relative_to(repo_root).as_posix(),
                                        "line": 0,
                                        "rule": f"png_chunk:{rule_name}",
                                    }
                                )
            except Exception:
                pass
            continue
        # Skip other binary files (images, pdfs, npz)
        if p.suffix.lower() in {".jpg", ".jpeg", ".pdf", ".npz", ".npy", ".pyc"}:
            continue
        # Skip the pattern definition itself in manifests.py
        if p.name == "manifests.py" and p.parent.name == "constancy_tax":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for rule_name, pat in FORBIDDEN_PATTERNS:
            for m in pat.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                hits.append(
                    {
                        "file": p.relative_to(repo_root).as_posix(),
                        "line": line_no,
                        "rule": rule_name,
                    }
                )
    return hits
