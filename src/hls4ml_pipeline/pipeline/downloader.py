"""
downloader.py
-------------
Handles downloading tarballs from HuggingFace and extracting inner project archives.

Intentionally separated from compilation so each stage can be run/retried
independently.
"""

import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

from .config import Config
from .registry import Registry


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_archive(
    type_: str,
    n: int,
    cfg: Config,
    registry: Registry,
    force: bool = False,
) -> Path | None:
    """
    Download the outer tarball for (type_, n) from HuggingFace.

    Returns the local tarball path.
    Skips if already downloaded (unless force=True).
    Updates registry status to DOWNLOADED on success.
    """
    rec = registry.get_archive(type_, n)
    if rec is None:
        registry.register_archive(type_, n)

    if not force:
        rec = registry.get_archive(type_, n)
        if rec["status"] in ("DOWNLOADED", "EXTRACTED", "READY"):
            tarball = Path(rec["tarball_path"]) if rec.get("tarball_path") else None
            extract_dir = cfg.extract_path_for(type_, n)
            if (tarball and tarball.is_file()) or extract_dir.is_dir():
                print(f"  [skip] {type_}/archive_{n} already available locally")
                return tarball
            raise FileNotFoundError(
                f"Registry says {type_}/archive_{n} is {rec['status']}, but neither "
                "its tarball nor extracted cache exists. Use --force-download to "
                "redownload this archive explicitly."
            )

    url = cfg.archive_url(type_, n)
    dest = cfg.tarball_path_for(type_, n)
    dest.parent.mkdir(parents=True, exist_ok=True)

    print(f"  [download] {url}")
    t0 = time.time()
    try:
        _download_with_progress(url, dest)
    except Exception as e:
        registry.update_archive(type_, n, status="FAILED", error=str(e))
        raise

    elapsed = time.time() - t0
    print(f"  [download] done in {elapsed:.1f}s → {dest}")

    registry.update_archive(
        type_, n,
        status="DOWNLOADED",
        tarball_path=str(dest),
    )
    return dest


def _download_with_progress(url: str, dest: Path, chunk_size: int = 1 << 20):
    """Download url → dest with a simple progress print."""
    with urllib.request.urlopen(url) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        with open(dest, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(f"\r    {downloaded >> 20}MB / {total >> 20}MB ({pct:.0f}%)", end="", flush=True)
        print()  # newline after progress


# ---------------------------------------------------------------------------
# Extract outer archive → inner project tarballs
# ---------------------------------------------------------------------------

def extract_outer_archive(
    type_: str,
    n: int,
    cfg: Config,
    registry: Registry,
    force: bool = False,
) -> Path:
    """
    Extract the outer tarball, revealing per-project inner tarballs.

    Returns the directory containing inner tarballs.
    """
    rec = registry.get_archive(type_, n)
    if rec is None or rec["status"] == "REGISTERED":
        raise RuntimeError(f"Archive {type_}/{n} not downloaded yet")

    extract_dir = cfg.extract_path_for(type_, n)

    if not force and rec["status"] in ("EXTRACTED", "READY") and extract_dir.is_dir():
        print(f"  [skip] {type_}/archive_{n} already extracted")
        return extract_dir

    if not rec.get("tarball_path"):
        raise FileNotFoundError(
            f"No tarball is available for {type_}/archive_{n}; use "
            "--force-download to restore the deliberately purged cache."
        )
    tarball = Path(rec["tarball_path"])
    if not tarball.is_file():
        raise FileNotFoundError(
            f"Registered tarball does not exist: {tarball}. Use "
            "--force-download to restore it."
        )
    if force and extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    print(f"  [extract] {tarball.name} → {extract_dir}")
    t0 = time.time()
    with tarfile.open(tarball, "r:gz") as tar:
        tar.extractall(path=extract_dir)
    print(f"  [extract] done in {time.time() - t0:.1f}s")

    if cfg.delete_tarballs_after_extract:
        tarball.unlink(missing_ok=True)
        print(f"  [purge] deleted tarball {tarball.name}")
        registry.update_archive(type_, n, tarball_path=None)

    registry.update_archive(
        type_, n,
        status="EXTRACTED",
        extract_dir=str(extract_dir),
    )
    return extract_dir


# ---------------------------------------------------------------------------
# Enumerate inner project tarballs
# ---------------------------------------------------------------------------

def list_inner_archives(extract_dir: Path) -> list[Path]:
    """
    Return sorted list of inner .tar.gz project files inside the extracted outer archive.
    Sorting ensures deterministic ordering across runs.
    """
    return sorted(extract_dir.glob("*.tar.gz"))


def extract_inner_archive(
    inner_tarball: Path,
    dest_dir: Path,
    force: bool = False,
) -> Path:
    """
    Extract a single inner project tarball into dest_dir.

    Returns the path to the project root directory inside dest_dir.
    Raises if the tarball doesn't have exactly one top-level directory.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(inner_tarball, "r:gz") as tar:
        top_levels = {
            member.name.split("/")[0]
            for member in tar.getmembers()
            if member.name and not member.name.startswith("./")
        }

    if len(top_levels) != 1:
        raise ValueError(
            f"Expected exactly one root folder in {inner_tarball.name}, "
            f"got: {top_levels}"
        )

    root_folder = next(iter(top_levels))
    project_path = dest_dir / root_folder

    if project_path.exists():
        if force:
            shutil.rmtree(project_path)
        else:
            return project_path

    with tarfile.open(inner_tarball, "r:gz") as tar:
        tar.extractall(path=dest_dir)

    return project_path
