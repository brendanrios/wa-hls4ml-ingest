"""
purge.py
--------
Frees disk space by deleting local files for specified archives.
Registry records are NEVER deleted — only marked DELETED.
This ensures we never accidentally re-download something we've purged.

Compact sources under data/source are deliberately retained by every level.

Purge levels (from cheapest to most aggressive):
  "cache"   — delete tarballs + full extracted source only (graphs preserved)
  "ll"      — additionally delete .ll LLVM IR files (graphs preserved)
  "graphs"  — delete everything including final graph .json files
              (marks projects as PENDING so they can be re-processed)
"""

import shutil
from pathlib import Path
from typing import Literal

from .config import Config
from .registry import Registry


PurgeLevel = Literal["cache", "ll", "graphs"]


def purge_archive(
    type_: str,
    n: int,
    cfg: Config,
    registry: Registry,
    level: PurgeLevel = "cache",
) -> dict:
    """
    Purge local files for (type_, n) at the specified level.

    Returns a summary of what was deleted.
    """
    rec = registry.get_archive(type_, n)
    if rec is None:
        print(f"  [skip] {type_}/archive_{n} not in registry")
        return {"deleted": [], "errors": []}

    deleted = []
    errors = []

    # --- Always: tarball ---
    tarball = cfg.tarball_path_for(type_, n)
    if tarball.exists():
        tarball.unlink()
        deleted.append(str(tarball))

    # --- Always: extracted C++ source ---
    extract_dir = cfg.extract_path_for(type_, n)
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
        deleted.append(str(extract_dir))

    # --- ll level: also delete .ll files ---
    if level in ("ll", "graphs"):
        for proj in registry.projects_for_archive(type_, n):
            ll = proj.get("ll_path")
            if ll and Path(ll).exists():
                try:
                    Path(ll).unlink()
                    deleted.append(ll)
                    registry.update_project(
                        type_, n, proj["name"], ll_path=None
                    )
                except Exception as e:
                    errors.append(f"ll {ll}: {e}")

    # --- graphs level: delete graph .json files, reset project status ---
    if level == "graphs":
        graph_dir = cfg.graphs_path_for(type_, n)
        if graph_dir.exists():
            try:
                shutil.rmtree(graph_dir)
                deleted.append(str(graph_dir))
            except Exception as e:
                errors.append(f"graph_dir {graph_dir}: {e}")

        # Reset projects to PENDING so they can be re-processed
        for proj in registry.projects_for_archive(type_, n):
            registry.update_project(
                type_, n, proj["name"],
                status="PENDING",
                ll_path=None,
                graph_path=None,
                label=None,
            )

        registry.mark_archive_deleted(type_, n)
    else:
        # Partial purge: archive data still valuable, just cache freed
        registry.update_archive(
            type_, n,
            status="READY",   # graphs still intact
            tarball_path=None,
            extract_dir=None,
        )

    for d in deleted:
        print(f"  [deleted] {d}")
    for e in errors:
        print(f"  [error]   {e}")

    return {"deleted": deleted, "errors": errors}


def purge_cache_dir(cfg: Config):
    """
    Nuke the entire cache/ directory (tarballs + full extracted source).
    Compact sources and graph files are not touched.
    """
    cache = cfg.cache_dir
    if cache.exists():
        shutil.rmtree(cache)
        print(f"  [deleted] {cache}")
    else:
        print("  [skip] cache dir does not exist")
