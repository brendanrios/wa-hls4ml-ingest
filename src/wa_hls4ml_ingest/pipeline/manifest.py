"""
manifest.py
-----------
Generates and loads frozen manifest files.

A manifest is a JSON file listing exactly which (graph_path, label) pairs
are included in a training run. Once written, it never changes — this
guarantees reproducibility across experiments even as the registry grows.

Manifest format:
    {
      "version": 1,
      "created_at": 1234567890.0,
      "filters": { "types": ["2layer"], "min_archive": 1, "max_archive": 10 },
      "samples": [
        { "graph_path": "data/graphs/2layer/archive_1/proj_x.json",
          "label": { "lut": 1234, "ff": 5678, ... } },
        ...
      ]
    }
"""

import json
import time
from pathlib import Path
from typing import Optional

from .registry import Registry


def generate_manifest(
    registry: Registry,
    output_path: Path,
    types: Optional[list[str]] = None,
    min_archive: Optional[int] = None,
    max_archive: Optional[int] = None,
    require_labels: bool = True,
) -> Path:
    """
    Scan the registry for all READY projects matching the given filters,
    write a frozen manifest JSON, and return its path.

    Args:
        types:          if set, only include these kernel types
        min_archive:    inclusive lower bound on archive number
        max_archive:    inclusive upper bound on archive number
        require_labels: if True, skip projects with no label attached
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    projects = registry.list_projects(status="READY")

    # Apply filters
    if types:
        projects = [p for p in projects if p["type"] in types]
    if min_archive is not None:
        projects = [p for p in projects if p["n"] >= min_archive]
    if max_archive is not None:
        projects = [p for p in projects if p["n"] <= max_archive]
    if require_labels:
        projects = [p for p in projects if p.get("label")]

    # Build sample list
    samples = []
    missing_graphs = 0
    for p in projects:
        gp = p.get("graph_path")
        if not gp or not Path(gp).exists():
            missing_graphs += 1
            continue
        samples.append({
            "graph_path": gp,
            "label": p.get("label"),
        })

    if missing_graphs:
        print(f"  [WARN] Skipped {missing_graphs} projects with missing graph files")

    manifest = {
        "version": 1,
        "created_at": time.time(),
        "filters": {
            "types": types,
            "min_archive": min_archive,
            "max_archive": max_archive,
            "require_labels": require_labels,
        },
        "total_samples": len(samples),
        "samples": samples,
    }

    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Manifest written: {output_path}  ({len(samples)} samples)")
    return output_path


def load_manifest(manifest_path: str) -> list[dict]:
    """
    Load a manifest file and return the list of sample dicts.
    Each sample has keys: graph_path, label.
    """
    with open(manifest_path) as f:
        manifest = json.load(f)
    return manifest["samples"]


def manifest_info(manifest_path: str) -> dict:
    """Return metadata about a manifest without loading all samples."""
    with open(manifest_path) as f:
        manifest = json.load(f)
    return {
        "created_at": manifest["created_at"],
        "filters": manifest["filters"],
        "total_samples": manifest["total_samples"],
    }