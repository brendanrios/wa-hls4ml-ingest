"""
downloader.py
-------------
Handles downloading tarballs from HuggingFace and extracting inner project archives.

Intentionally separated from compilation so each stage can be run/retried
independently.
"""

import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

from .config import Config
from .model_ir import is_model_member, store_model_stream, write_manifest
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
    if not cfg.allow_downloads:
        raise FileNotFoundError(
            f"Downloads are disabled by configuration for {type_}/archive_{n}"
        )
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


def extract_inner_source(
    inner_tarball: Path,
    destination: Path,
    force: bool = False,
    retain_model_ir: bool = False,
) -> tuple[Path, str | None]:
    """Stream only the source files required by the pipeline from an inner archive.

    wa-hls4ml project archives can contain gigabytes of synthesis output even
    though compilation needs only ``firmware/`` and ``hls4ml_config.yml``.
    Future downloads additionally retain one compressed, checksummed serialized
    model so the snapshot can regenerate the hls4ml project independently.
    """

    destination = destination.resolve()
    if destination.exists() and not force:
        _validate_inner_source(destination)
        return destination, _inner_archive_root(inner_tarball)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    root_name: str | None = None
    firmware_seen = False
    config_seen = False
    model_record: dict | None = None

    try:
        with tarfile.open(inner_tarball, "r|gz") as tar:
            for member in tar:
                parts = tuple(
                    part
                    for part in Path(member.name).parts
                    if part not in ("", ".")
                )
                if not parts:
                    continue
                if member.name.startswith("/") or ".." in parts:
                    raise ValueError(
                        f"Unsafe path in {inner_tarball.name}: {member.name}"
                    )

                if root_name is None:
                    root_name = parts[0]
                elif parts[0] != root_name:
                    raise ValueError(
                        f"Multiple project roots in {inner_tarball.name}: "
                        f"{root_name!r} and {parts[0]!r}"
                    )

                relative = parts[1:]
                is_firmware = bool(relative) and relative[0] == "firmware"
                is_config = relative == ("hls4ml_config.yml",)
                is_model = retain_model_ir and is_model_member(relative)
                is_text_weight = (
                    len(relative) >= 3
                    and relative[:2] == ("firmware", "weights")
                    and Path(relative[-1]).suffix.lower() == ".txt"
                )
                selected = (
                    is_firmware and (not retain_model_ir or not is_text_weight)
                ) or is_config or is_model

                complete = firmware_seen and config_seen and (
                    model_record is not None or not retain_model_ir
                )
                outside_retained_regions = not (is_firmware or is_config or is_model)
                if complete and outside_retained_regions:
                    break
                if not selected:
                    continue

                if is_model:
                    if model_record is not None:
                        raise ValueError(
                            f"Multiple supported root model files in {inner_tarball.name}"
                        )
                    source = tar.extractfile(member)
                    if source is None:
                        raise RuntimeError(
                            f"Could not read {member.name} from {inner_tarball.name}"
                        )
                    with source:
                        model_record = store_model_stream(source, staging, relative[0])
                    continue

                target = staging.joinpath(*relative)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = tar.extractfile(member)
                    if source is None:
                        raise RuntimeError(
                            f"Could not read {member.name} from {inner_tarball.name}"
                        )
                    with source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    target.chmod(member.mode)
                else:
                    raise ValueError(
                        f"Unsupported source entry in {inner_tarball.name}: "
                        f"{member.name}"
                    )

                firmware_seen = firmware_seen or is_firmware
                config_seen = config_seen or is_config

        _validate_inner_source(staging)
        if retain_model_ir:
            if model_record is None:
                raise FileNotFoundError(
                    f"No supported serialized model found in {inner_tarball.name}"
                )
            write_manifest(staging, model_record)
        if destination.exists():
            shutil.rmtree(destination)
        staging.replace(destination)
        return destination, root_name
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _validate_inner_source(project_dir: Path) -> None:
    if not (project_dir / "firmware").is_dir():
        raise FileNotFoundError(f"Firmware directory not found: {project_dir}")
    if not (project_dir / "hls4ml_config.yml").is_file():
        raise FileNotFoundError(f"hls4ml config not found: {project_dir}")


def _inner_archive_root(inner_tarball: Path) -> str:
    with tarfile.open(inner_tarball, "r|gz") as tar:
        for member in tar:
            parts = tuple(
                part for part in Path(member.name).parts if part not in ("", ".")
            )
            if parts:
                return parts[0]
    raise ValueError(f"No project root found in {inner_tarball.name}")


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
