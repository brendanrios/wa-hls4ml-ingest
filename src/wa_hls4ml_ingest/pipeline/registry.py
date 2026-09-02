"""
registry.py
-----------
JSON-backed registry: source of truth for what exists locally and in what state.

Two-level hierarchy:
  Archive:  (type, archive_n)  — unit of download/extract
  Project:  (type, archive_n, project_name) — unit of compile/graph/label

Archive lifecycle:  REGISTERED → DOWNLOADED → EXTRACTED → READY | FAILED
Project lifecycle:  PENDING → COMPILED → GRAPHED → READY | FAILED
"""

import json
import time
import threading
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ARCHIVE_STATES = ["REGISTERED", "DOWNLOADED", "EXTRACTED", "READY", "FAILED", "DELETED"]
PROJECT_STATES = ["PENDING", "COMPILED", "GRAPHED", "UNLABELED", "READY", "FAILED", "INVALID"]

KERNEL_TYPES = [
    "2layer", "3layer", "conv1d", "conv2d",
    "dense_latency", "dense_resource", "exemplar", "rule4ml",
]

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class Registry:
    """
    Thread-safe, JSON-backed registry.

    Structure on disk:
        {
          "archives": {
            "2layer__1": { "type": "2layer", "n": 1, "status": "READY", ... },
            ...
          },
          "projects": {
            "2layer__1__myproject": { "type": "2layer", "n": 1, "name": "myproject",
                                      "status": "READY", "graph_path": "...", ... },
            ...
          }
        }
    """

    def __init__(self, registry_path: Path):
        self.path = Path(registry_path)
        self._lock = threading.Lock()
        self._data = self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> dict:
        if not self.path.exists():
            return {"archives": {}, "projects": {}}
        try:
            with open(self.path) as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise RegistryCorruptedError(self.path, e) from e


    def _save(self):
        """Atomic write via temp file."""
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self._data, f, indent=2)
        tmp.replace(self.path)

    def save(self):
        with self._lock:
            self._save()

    # ------------------------------------------------------------------
    # Key helpers
    # ------------------------------------------------------------------

    @staticmethod
    def archive_key(type_: str, n: int) -> str:
        return f"{type_}__{n}"

    @staticmethod
    def project_key(type_: str, n: int, name: str) -> str:
        return f"{type_}__{n}__{name}"

    # ------------------------------------------------------------------
    # Archive CRUD
    # ------------------------------------------------------------------

    def register_archive(self, type_: str, n: int) -> dict:
        """Idempotent: registers if not present, returns record."""
        key = self.archive_key(type_, n)
        with self._lock:
            if key not in self._data["archives"]:
                self._data["archives"][key] = {
                    "type": type_,
                    "n": n,
                    "status": "REGISTERED",
                    "registered_at": time.time(),
                    "tarball_path": None,
                    "extract_dir": None,
                    "error": None,
                }
                self._save()
            return dict(self._data["archives"][key])

    def update_archive(self, type_: str, n: int, **fields):
        key = self.archive_key(type_, n)
        with self._lock:
            if key not in self._data["archives"]:
                raise KeyError(f"Archive {key} not registered")
            self._data["archives"][key].update(fields)
            self._data["archives"][key]["updated_at"] = time.time()
            self._save()

    def get_archive(self, type_: str, n: int) -> Optional[dict]:
        key = self.archive_key(type_, n)
        rec = self._data["archives"].get(key)
        return dict(rec) if rec else None

    def archive_exists(self, type_: str, n: int) -> bool:
        return self.archive_key(type_, n) in self._data["archives"]

    def list_archives(self, status: Optional[str] = None, type_: Optional[str] = None) -> list[dict]:
        records = list(self._data["archives"].values())
        if status:
            records = [r for r in records if r["status"] == status]
        if type_:
            records = [r for r in records if r["type"] == type_]
        return [dict(r) for r in records]

    # ------------------------------------------------------------------
    # Project CRUD
    # ------------------------------------------------------------------

    def register_project(self, type_: str, n: int, name: str) -> dict:
        """Idempotent."""
        key = self.project_key(type_, n, name)
        with self._lock:
            if key not in self._data["projects"]:
                self._data["projects"][key] = {
                    "type": type_,
                    "n": n,
                    "name": name,
                    "status": "PENDING",
                    "registered_at": time.time(),
                    "project_dir": None,
                    "ll_path": None,
                    "graph_path": None,
                    "label": None,
                    "error": None,
                }
                self._save()
            return dict(self._data["projects"][key])

    def update_project(self, type_: str, n: int, name: str, **fields):
        key = self.project_key(type_, n, name)
        with self._lock:
            if key not in self._data["projects"]:
                raise KeyError(f"Project {key} not registered")
            rec = self._data["projects"][key]
            if all(rec.get(field) == value for field, value in fields.items()):
                return
            rec.update(fields)
            rec["updated_at"] = time.time()
            self._save()

    def get_project(self, type_: str, n: int, name: str) -> Optional[dict]:
        key = self.project_key(type_, n, name)
        rec = self._data["projects"].get(key)
        return dict(rec) if rec else None

    def list_projects(
        self,
        status: Optional[str] = None,
        type_: Optional[str] = None,
        n: Optional[int] = None,
    ) -> list[dict]:
        records = list(self._data["projects"].values())
        if status:
            records = [r for r in records if r["status"] == status]
        if type_:
            records = [r for r in records if r["type"] == type_]
        if n is not None:
            records = [r for r in records if r["n"] == n]
        return [dict(r) for r in records]

    def projects_for_archive(self, type_: str, n: int) -> list[dict]:
        return self.list_projects(type_=type_, n=n)

    # ------------------------------------------------------------------
    # Deletion helpers
    # ------------------------------------------------------------------

    def mark_archive_deleted(self, type_: str, n: int):
        """Marks archive as DELETED; keeps the record (never re-download)."""
        self.update_archive(type_, n, status="DELETED", deleted_at=time.time())

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        archives = list(self._data["archives"].values())
        projects = list(self._data["projects"].values())

        def counts(records, key="status"):
            out = {}
            for r in records:
                s = r[key]
                out[s] = out.get(s, 0) + 1
            return out

        return {
            "archives": counts(archives),
            "projects": counts(projects),
            "total_archives": len(archives),
            "total_projects": len(projects),
        }


class RegistryCorruptedError(RuntimeError):
    """Raised when registry.json exists but cannot be parsed."""

    def __init__(self, path: Path, cause: Exception):
        self.path = Path(path)
        self.cause = cause
        super().__init__(
            f"Registry at {path} is corrupted ({cause}). "
            f"Recover with: python -m wa_hls4ml_ingest reconstruct-registry"
        )
