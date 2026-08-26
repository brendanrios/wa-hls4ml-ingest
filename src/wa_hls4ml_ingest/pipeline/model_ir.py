"""Minimal, self-contained model-IR retention for future downloads."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path


SCHEMA_VERSION = 1
MODEL_SUFFIXES = {".h5", ".keras", ".onnx", ".pt", ".pth"}
MODEL_DIR = "model_ir"
MANIFEST_NAME = "manifest.json"
_CONFIG_MODEL = re.compile(
    r"^(?P<prefix>\s*(?:KerasModel|OnnxModel|PytorchModel)\s*:\s*(?:!\w+\s*)?)"
    r"(?P<quote>['\"]?)(?P<path>.*?)(?P=quote)\s*$",
    re.MULTILINE,
)


def is_model_member(relative: tuple[str, ...]) -> bool:
    return len(relative) == 1 and Path(relative[0]).suffix.lower() in MODEL_SUFFIXES


def store_model_stream(source, destination: Path, original_name: str) -> dict:
    model_dir = destination / MODEL_DIR
    model_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{Path(original_name).name}.gz"
    stored = model_dir / stored_name
    digest = hashlib.sha256()
    original_bytes = 0
    with gzip.open(stored, "wb", compresslevel=6) as output:
        while chunk := source.read(1 << 20):
            digest.update(chunk)
            original_bytes += len(chunk)
            output.write(chunk)
    return {
        "schema_version": SCHEMA_VERSION,
        "original_name": Path(original_name).name,
        "stored_path": f"{MODEL_DIR}/{stored_name}",
        "format": Path(original_name).suffix.lower().lstrip("."),
        "compression": "gzip",
        "sha256": digest.hexdigest(),
        "original_bytes": original_bytes,
        "stored_bytes": stored.stat().st_size,
    }


def write_manifest(destination: Path, record: dict) -> Path:
    manifest = destination / MODEL_DIR / MANIFEST_NAME
    manifest.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return manifest


def validate_bundle(project_dir: Path) -> dict:
    manifest = project_dir / MODEL_DIR / MANIFEST_NAME
    if not manifest.is_file():
        raise FileNotFoundError(f"Self-contained model IR manifest not found: {manifest}")
    record = json.loads(manifest.read_text())
    stored = project_dir / record["stored_path"]
    if not stored.is_file() or not stored.stat().st_size:
        raise FileNotFoundError(f"Stored model IR not found: {stored}")
    return record


def materialize_model_ir(project_dir: Path, destination: Path) -> Path:
    """Copy a snapshot, restore its model, and rewrite the YAML model path."""

    project = project_dir.resolve()
    record = validate_bundle(project)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    shutil.copytree(project, destination)
    stored = destination / record["stored_path"]
    model = destination / record["original_name"]
    with gzip.open(stored, "rb") as source, model.open("wb") as output:
        shutil.copyfileobj(source, output)
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != record["sha256"]:
        raise ValueError(f"Model IR checksum mismatch: {model}")
    config = destination / "hls4ml_config.yml"
    rewritten, count = _CONFIG_MODEL.subn(
        lambda match: f"{match.group('prefix')}'{model}'",
        config.read_text(),
        count=1,
    )
    if count != 1:
        raise ValueError(f"No supported model reference found in {config}")
    config.write_text(rewritten)
    return destination
