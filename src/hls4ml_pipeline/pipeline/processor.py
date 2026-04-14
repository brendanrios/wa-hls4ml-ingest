"""
processor.py
------------
Orchestrates the full pipeline for one archive:
  download → extract outer → for each inner project:
      extract inner → compile → graph → attach label → mark READY

Designed to be called by the CLI. All side effects go through
Registry so state is always recoverable.
"""

import shutil
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from .config import Config
from .downloader import (
    download_archive,
    extract_outer_archive,
    list_inner_archives,
    extract_inner_archive,
)
from .compiler import compile_project_to_ll
from .grapher import graph_project
from .labels import LabelStore, attach_label_to_graph
from .registry import Registry


# ---------------------------------------------------------------------------
# Single archive pipeline
# ---------------------------------------------------------------------------

def process_archive(
    type_: str,
    n: int,
    cfg: Config,
    registry: Registry,
    label_store: Optional[LabelStore] = None,
    force: bool = False,
) -> dict:
    """
    Run the full pipeline for (type_, n).

    Returns a summary dict:
        { "total": N, "ready": N, "failed": N, "skipped": N }
    """
    print(f"\n{'='*60}")
    print(f"Processing archive: {type_}/archive_{n}")
    print(f"{'='*60}")

    # Ensure registered
    if not registry.archive_exists(type_, n):
        registry.register_archive(type_, n)

    # --- Stage 1: Download ---
    try:
        download_archive(type_, n, cfg, registry, force=force)
    except Exception as e:
        print(f"  [ERROR] Download failed: {e}")
        return {"total": 0, "ready": 0, "failed": 1, "skipped": 0}

    # --- Stage 2: Extract outer archive ---
    try:
        extract_dir = extract_outer_archive(type_, n, cfg, registry, force=force)
    except Exception as e:
        print(f"  [ERROR] Extraction failed: {e}")
        return {"total": 0, "ready": 0, "failed": 1, "skipped": 0}

    # --- Stage 3: Enumerate inner project archives ---
    inner_archives = list_inner_archives(extract_dir)
    print(f"  Found {len(inner_archives)} projects in archive")

    if not inner_archives:
        print("  [WARN] No inner archives found — check extract_dir contents")
        registry.update_archive(type_, n, status="READY")
        return {"total": 0, "ready": 0, "failed": 0, "skipped": 0}

    # --- Stage 4: Process each project (parallel) ---
    output_dir = cfg.graphs_path_for(type_, n)
    results = _process_projects_parallel(
        type_=type_,
        n=n,
        inner_archives=inner_archives,
        extract_dir=extract_dir,
        output_dir=output_dir,
        cfg=cfg,
        registry=registry,
        label_store=label_store,
        force=force,
    )

    # --- Mark archive READY ---
    registry.update_archive(type_, n, status="READY")

    # --- Cleanup intermediate files if configured ---
    if cfg.delete_source_after_compile:
        _rmdir_safe(extract_dir)
        print(f"  [purge] deleted extracted source dir")

    print(f"\n  Summary: {results}")
    return results


# ---------------------------------------------------------------------------
# Parallel project processing
# ---------------------------------------------------------------------------

def _process_projects_parallel(
    type_: str,
    n: int,
    inner_archives: list[Path],
    extract_dir: Path,
    output_dir: Path,
    cfg: Config,
    registry: Registry,
    label_store: Optional[LabelStore],
    force: bool,
) -> dict:
    summary = {"total": len(inner_archives), "ready": 0, "failed": 0, "skipped": 0}

    def process_one(inner_tarball: Path) -> str:
        """Returns 'ready', 'failed', or 'skipped'."""
        project_name = inner_tarball.stem.replace(".tar", "")
        rec = registry.get_project(type_, n, project_name)

        # Skip if already READY and not forcing
        if not force and rec and rec["status"] == "READY":
            return "skipped"

        try:
            # Extract inner project
            project_dir = extract_inner_archive(
                inner_tarball,
                dest_dir=extract_dir / "projects",
            )
            
            # Register project if not already
            if rec is None:
                registry.register_project(type_, n, project_name)

            # Set kernel name
            kernel_name = project_dir.resolve().name  # e.g. "dense_8_80_64_4b_rf4093" 
            registry.update_project(type_, n, project_name, kernel_name=kernel_name)
            
            # Compile → .ll
            ll_path = compile_project_to_ll(
                type_, n, project_name, project_dir, cfg, registry
            )

            # Graph → .json
            graph_path = graph_project(
                type_, n, project_name, ll_path, output_dir, cfg, registry
            )

            # Attach label if available
            if label_store:
                label = label_store.get(project_name)
                if label:
                    print(f"    [label] Attaching label to graph: {label}")
                    attach_label_to_graph(graph_path, label)
                    registry.update_project(
                        type_, n, project_name,
                        status="READY",
                        label=label,
                    )
                else:
                    # Graph saved but no label — still mark READY, label later
                    registry.update_project(type_, n, project_name, status="READY")
            else:
                registry.update_project(type_, n, project_name, status="READY")

            # Optionally clean up .ll
            if cfg.delete_ll_after_graph and ll_path.exists():
                ll_path.unlink()

            return "ready"

        except Exception:
            tb = traceback.format_exc()
            registry.update_project(
                type_, n, project_name,
                status="FAILED",
                error=tb[-400:],
            )
            print(f"    [FAILED] {project_name}")
            return "failed"

    workers = min(cfg.num_workers, len(inner_archives))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_one, ia): ia for ia in inner_archives}
        for future in as_completed(futures):
            result = future.result()
            summary[result] += 1

    return summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rmdir_safe(path: Path):
    try:
        shutil.rmtree(path)
    except Exception as e:
        print(f"  [WARN] Could not remove {path}: {e}")