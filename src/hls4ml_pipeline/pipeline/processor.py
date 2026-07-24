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
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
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
from .force import ForceOptions
from .labels import LabelStore, attach_label_to_graph
from .registry import Registry


class _ArchiveProgress:
    """Thread-safe archive-level progress summary for parallel workers."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.stages: Counter[str] = Counter()
        self.finished: Counter[str] = Counter()
        self.started_at = time.perf_counter()
        self.lock = Lock()
        self.live = sys.stdout.isatty()

    def mark(self, stage: str) -> None:
        with self.lock:
            self.stages[stage] += 1
            self._render()

    def finish(self, outcome: str) -> None:
        with self.lock:
            self.finished[outcome] += 1
            self._render()

    def log(self, message: str) -> None:
        with self.lock:
            if self.live:
                sys.stdout.write("\r\033[2K")
            print(f"    {message}")
            self._render()

    def close(self) -> None:
        with self.lock:
            if self.live:
                sys.stdout.write("\n")
                sys.stdout.flush()

    def _render(self) -> None:
        done = sum(self.finished.values())
        width = 24
        filled = round(width * done / self.total) if self.total else width
        bar = "#" * filled + "-" * (width - filled)
        elapsed = time.perf_counter() - self.started_at
        message = (
            f"  progress [{bar}] {done}/{self.total} | "
            f"IR {self.stages['ir']} | graph {self.stages['graph']} | "
            f"pragmas {self.stages['pragmas']} | labels {self.stages['label']} | "
            f"failed {self.finished['failed']} | {elapsed:.0f}s"
        )
        if self.live:
            sys.stdout.write(f"\r\033[2K{message}")
            sys.stdout.flush()
        else:
            print(message)


# ---------------------------------------------------------------------------
# Single archive pipeline
# ---------------------------------------------------------------------------

def process_archive(
    type_: str,
    n: int,
    cfg: Config,
    registry: Registry,
    label_store: Optional[LabelStore] = None,
    force: ForceOptions = ForceOptions(),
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

    start_stage = force.start_stage
    if start_stage == "label" and label_store is None:
        raise RuntimeError("--force-relabel requires --labels")

    extract_dir = cfg.extract_path_for(type_, n)
    if start_stage == "source":
        try:
            download_archive(type_, n, cfg, registry, force=force.download)
        except Exception as e:
            print(f"  [ERROR] Download failed: {e}")
            return {"total": 0, "ready": 0, "failed": 1, "skipped": 0}

        try:
            extract_dir = extract_outer_archive(
                type_, n, cfg, registry, force=force.download
            )
        except Exception as e:
            print(f"  [ERROR] Extraction failed: {e}")
            return {"total": 0, "ready": 0, "failed": 1, "skipped": 0}

        project_refs = list_inner_archives(extract_dir)
        print(f"  Found {len(project_refs)} projects in archive")
    elif start_stage == "graph":
        project_refs = _existing_ir_work_items(type_, n, cfg)
        print(f"  Regraphing {len(project_refs)} project(s) from retained LLVM")
    else:
        project_refs = sorted(cfg.graphs_path_for(type_, n).glob("*.json"))
        print(f"  Relabelling {len(project_refs)} existing graph(s)")

    if not project_refs:
        expected = {
            "source": extract_dir,
            "graph": cfg.ll_archive_dir_for(type_, n),
            "label": cfg.graphs_path_for(type_, n),
        }[start_stage]
        message = f"No {start_stage} artifacts to process under {expected}"
        print(f"  [ERROR] {message}")
        registry.update_archive(type_, n, error=message)
        return {"total": 0, "ready": 0, "failed": 1, "skipped": 0}

    output_dir = cfg.graphs_path_for(type_, n)
    results = _process_projects_parallel(
        type_=type_,
        n=n,
        project_refs=project_refs,
        start_stage=start_stage,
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
    if start_stage == "source" and cfg.delete_source_after_compile:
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
    project_refs: list[Path],
    start_stage: str,
    extract_dir: Path,
    output_dir: Path,
    cfg: Config,
    registry: Registry,
    label_store: Optional[LabelStore],
    force: ForceOptions,
) -> dict:
    summary = {"total": len(project_refs), "ready": 0, "failed": 0, "skipped": 0}
    progress = _ArchiveProgress(summary["total"])
    progress._render()

    def process_one(project_ref: Path) -> str:
        """Returns 'ready', 'failed', or 'skipped'."""
        project_name = _project_name_from_ref(project_ref)
        project_id = project_name[:8]
        started_at = time.perf_counter()
        rec = registry.get_project(type_, n, project_name)

        if not _should_process_project(rec, force, label_store):
            progress.log(f"{project_id} | skipped | already complete")
            return "skipped"

        try:
            if rec is None:
                registry.register_project(type_, n, project_name)
                rec = registry.get_project(type_, n, project_name)
            
            if label_store:
                label = label_store.get(project_name)
                if not label or label.get("lut") in (None, ""):
                    progress.log(f"{project_id} | skipped | no synthesis label")
                    registry.update_project(type_, n, project_name, status="INVALID")
                    return "skipped"

            if start_stage == "label":
                outcome = _relabel_only(
                    type_, n, project_name, rec, label_store, registry, cfg=cfg
                )
                progress.mark("label")
                progress.log(f"{project_id} | {outcome} | {time.perf_counter() - started_at:.1f}s")
                return outcome

            if start_stage == "graph":
                ll_path = project_ref.resolve()
                if not ll_path.is_file():
                    raise FileNotFoundError(f"LLVM IR not found: {ll_path}")
                dump_path = cfg.pragma_dump_path_for(type_, n, project_name).resolve()
                if not dump_path.is_file():
                    raise FileNotFoundError(
                        f"Vitis pragma dump not found for retained IR: {dump_path}"
                    )
                registry.update_project(
                    type_, n, project_name, ll_path=str(ll_path)
                )
            else:
                project_dir = _resolve_project_dir(
                    rec=rec,
                    inner_tarball=project_ref,
                    extract_dir=extract_dir,
                    force=force,
                )

                kernel_name = project_dir.resolve().name
                registry.update_project(
                    type_, n, project_name, kernel_name=kernel_name
                )

                ll_path = _resolve_ll_path(
                    type_=type_,
                    n=n,
                    project_name=project_name,
                    project_dir=project_dir,
                    cfg=cfg,
                    registry=registry,
                    force=force,
                )
            progress.mark("ir")

            graph_path = _resolve_graph_path(
                type_=type_,
                n=n,
                project_name=project_name,
                ll_path=ll_path,
                output_dir=output_dir,
                rec=rec,
                cfg=cfg,
                registry=registry,
                force=force,
            )
            progress.mark("graph")
            progress.mark("pragmas")

            if label_store:
                label = label_store.get(project_name)
            else:
                label = rec.get("label") if rec else None
            if label:
                # Reattach either the explicitly supplied authoritative label
                # or the retained registry label after recreating graph JSON.
                attach_label_to_graph(graph_path, label)
                progress.mark("label")
                registry.update_project(
                    type_, n, project_name,
                    status="READY",
                    label=label,
                )
            else:
                registry.update_project(type_, n, project_name, status="UNLABELED")

            if cfg.delete_ll_after_graph and ll_path.exists():
                ll_path.unlink()

            progress.mark("ready")
            progress.log(f"{project_id} | ready | {time.perf_counter() - started_at:.1f}s")
            return "ready"

        except Exception as exc:
            error = " ".join(str(exc).split())
            registry.update_project(
                type_, n, project_name,
                status="FAILED",
                error=error[-1000:],
            )
            progress.log(f"{project_id} | failed | {error[:500]}")
            return "failed"

    workers = min(cfg.num_workers, len(project_refs))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_one, ref): ref for ref in project_refs}
        for future in as_completed(futures):
            result = future.result()
            summary[result] += 1
            progress.finish(result)
    progress.close()

    return summary


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def _project_name_from_ref(ref: Path) -> str:
    return ref.name.removesuffix(".tar.gz") if ref.name.endswith(".tar.gz") else ref.stem


def _existing_ir_work_items(
    type_: str,
    n: int,
    cfg: Config,
) -> list[Path]:
    """Canonical retained LLVM paths for a graph-stage run."""

    items = sorted(cfg.ll_archive_dir_for(type_, n).glob("*.ll"))

    missing_dumps = [
        cfg.pragma_dump_path_for(type_, n, item.stem)
        for item in items
        if not cfg.pragma_dump_path_for(type_, n, item.stem).is_file()
    ]
    if missing_dumps:
        preview = ", ".join(str(path) for path in missing_dumps[:3])
        suffix = " ..." if len(missing_dumps) > 3 else ""
        raise FileNotFoundError(
            "Cannot regraph retained LLVM without matching pragma dumps: "
            f"{preview}{suffix}"
        )

    return items


def _should_process_project(
    rec: Optional[dict],
    force: ForceOptions,
    label_store: Optional[LabelStore],
) -> bool:
    if force.any_project or force.label or force.download:
        return True
    if rec is None:
        return True
    if rec["status"] != "READY":
        return True
    if label_store and rec["status"] == "UNLABELED":
        return True
    return False


def _relabel_only(
    type_: str,
    n: int,
    project_name: str,
    rec: Optional[dict],
    label_store: Optional[LabelStore],
    registry: Registry,
    *,
    cfg: Optional[Config] = None,
) -> str:
    if label_store is None:
        raise RuntimeError("label_store required for relabel")

    label = label_store.get(project_name)
    if not label:
        print(f"    [WARN] Project {project_name} has no label, skipping...")
        registry.update_project(type_, n, project_name, status="INVALID")
        return "skipped"

    graphs_dir = cfg.graphs_path_for(type_, n) if cfg else None
    graph_path = _existing_graph_path(rec, project_name, graphs_dir=graphs_dir)
    if graph_path is None:
        raise RuntimeError(
            f"Project {project_name} has no graph to relabel; run graph stage first"
        )

    attach_label_to_graph(graph_path, label)
    registry.update_project(
        type_, n, project_name,
        status="READY",
        label=label,
        graph_path=str(graph_path),
    )
    return "ready"


def _resolve_project_dir(
    rec: Optional[dict],
    inner_tarball: Path,
    extract_dir: Path,
    force: ForceOptions,
) -> Path:
    projects_dir = extract_dir / "projects"

    if force.extract_inner:
        return extract_inner_archive(
            inner_tarball,
            dest_dir=projects_dir,
            force=True,
        )

    if rec and rec.get("project_dir"):
        project_dir = Path(rec["project_dir"])
        if project_dir.exists():
            return project_dir

    return extract_inner_archive(
        inner_tarball,
        dest_dir=projects_dir,
        force=False,
    )


def _resolve_ll_path(
    type_: str,
    n: int,
    project_name: str,
    project_dir: Path,
    cfg: Config,
    registry: Registry,
    force: ForceOptions,
) -> Path:
    if force.any:
        return compile_project_to_ll(
            type_, n, project_name, project_dir, cfg, registry, force=True
        )

    canonical_ll = cfg.ll_path_for(type_, n, project_name)
    if canonical_ll.exists():
        return canonical_ll

    return compile_project_to_ll(
        type_, n, project_name, project_dir, cfg, registry, force=False
    )


def _resolve_graph_path(
    type_: str,
    n: int,
    project_name: str,
    ll_path: Path,
    output_dir: Path,
    rec: Optional[dict],
    cfg: Config,
    registry: Registry,
    force: ForceOptions,
) -> Path:
    if force.any:
        return graph_project(
            type_, n, project_name, ll_path, output_dir, cfg, registry, force=True
        )

    existing = _existing_graph_path(rec, project_name, graphs_dir=output_dir)
    if existing is not None:
        return existing

    return graph_project(
        type_, n, project_name, ll_path, output_dir, cfg, registry, force=False
    )


def _existing_graph_path(
    rec: Optional[dict],
    project_name: str,
    *,
    graphs_dir: Optional[Path] = None,
) -> Optional[Path]:
    if rec and rec.get("graph_path"):
        graph_path = Path(rec["graph_path"])
        if graph_path.exists():
            return graph_path
    if graphs_dir is not None:
        candidate = graphs_dir / f"{project_name}.json"
        if candidate.exists():
            return candidate
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rmdir_safe(path: Path):
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except Exception as e:
        print(f"  [WARN] Could not remove {path}: {e}")
