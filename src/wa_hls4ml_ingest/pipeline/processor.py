"""Archive-level orchestration for the HLS project processing pipeline.

The parent process owns downloads, source retention, progress reporting, and the
production registry. CPU-heavy per-project compilation and graph construction
run in isolated worker processes with private registries. Projects are submitted
as soon as their source is ready so preparation and processing can overlap.
"""

import multiprocessing
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Optional

from .config import Config
from .downloader import (
    download_archive,
    extract_outer_archive,
    list_inner_archives,
    extract_inner_archive,
    extract_inner_source,
)
from .compiler import compile_project_to_ll
from .grapher import graph_project
from .force import ForceOptions
from .labels import LabelStore, attach_label_to_graph
from .registry import Registry


class _ArchiveProgress:
    """Parent-owned archive-level progress summary."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.stages: Counter[str] = Counter()
        self.finished: Counter[str] = Counter()
        self.started_at = time.perf_counter()
        self.live = sys.stdout.isatty()

    def mark(self, stage: str) -> None:
        self.stages[stage] += 1
        self._render()

    def finish(self, outcome: str) -> None:
        self.finished[outcome] += 1
        self._render()

    def log(self, message: str) -> None:
        if self.live:
            sys.stdout.write("\r\033[2K")
        print(f"    {message}")
        self._render()

    def close(self) -> None:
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
        project_refs = _retained_source_work_items(type_, n, cfg)
        inner_archives = list_inner_archives(extract_dir)
        reuse_retained = project_refs and not inner_archives and not (
            force.download or force.extract_inner
        )

        if reuse_retained:
            print(f"  Reusing {len(project_refs)} retained source project(s)")
        else:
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
    results = _process_projects(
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
        if _all_project_sources_retained(type_, n, project_refs, cfg, registry):
            _rmdir_safe(extract_dir)
            registry.update_archive(type_, n, extract_dir=None)
            print("  [purge] deleted full extracted projects; compact sources retained")
        else:
            print("  [WARN] kept extracted source because compact retention is incomplete")

    print(f"\n  Summary: {results}")
    return results


# ---------------------------------------------------------------------------
# Parallel project processing
# ---------------------------------------------------------------------------

def _process_project_artifacts(task: dict) -> dict:
    """Run heavy project stages in an isolated process.

    The worker uses a private registry because the JSON-backed production
    registry is not process-safe. Every artifact path is project-specific; the
    parent applies the returned final state to the real registry.
    """

    started_at = time.perf_counter()
    type_ = task["type"]
    n = task["n"]
    project_name = task["project_name"]
    cfg: Config = task["cfg"]
    force: ForceOptions = task["force"]
    label = task["label"]
    project_dir = Path(task["project_dir"])

    with tempfile.TemporaryDirectory(prefix="hls4ml-worker-registry-") as temp:
        local_registry = Registry(Path(temp) / "registry.json")
        local_registry.register_archive(type_, n)
        local_registry.register_project(type_, n, project_name)
        local_registry.update_project(
            type_,
            n,
            project_name,
            project_dir=str(project_dir),
            kernel_name=task.get("kernel_name"),
            label=label,
        )

        if task["start_stage"] == "graph":
            ll_path = Path(task["ll_path"])
            local_registry.update_project(
                type_, n, project_name, status="COMPILED", ll_path=str(ll_path)
            )
        else:
            ll_path = _resolve_ll_path(
                type_=type_,
                n=n,
                project_name=project_name,
                project_dir=project_dir,
                cfg=cfg,
                registry=local_registry,
                force=force,
            )

        existing_graph = (
            Path(task["existing_graph"])
            if task.get("existing_graph")
            else None
        )
        if force.any or existing_graph is None or not existing_graph.is_file():
            graph_path = graph_project(
                type_,
                n,
                project_name,
                ll_path,
                Path(task["output_dir"]),
                cfg,
                local_registry,
                force=force.any,
                label=label,
            )
            label_embedded = label is not None
        else:
            graph_path = existing_graph
            label_embedded = False

        if label and not label_embedded:
            attach_label_to_graph(graph_path, label)

        if cfg.delete_ll_after_graph and ll_path.exists():
            ll_path.unlink()

        return {
            "project_name": project_name,
            "ll_path": str(ll_path),
            "graph_path": str(graph_path),
            "status": "READY" if label else "UNLABELED",
            "label": label,
            "elapsed_seconds": time.perf_counter() - started_at,
        }


def _process_projects(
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
    """Retain sources in the parent and stream eligible work to worker processes."""

    if cfg.num_workers < 1:
        raise ValueError("num_workers must be at least 1")

    summary = {"total": len(project_refs), "ready": 0, "failed": 0, "skipped": 0}
    progress = _ArchiveProgress(summary["total"])
    progress._render()

    def record_result(
        task: dict,
        result: dict | None,
        exc: Exception | None,
    ) -> None:
        project_name = task["project_name"]
        project_id = project_name[:8]
        if exc is not None:
            error = " ".join(str(exc).split())
            registry.update_project(
                type_, n, project_name, status="FAILED", error=error[-1000:]
            )
            progress.log(f"{project_id} | failed | {error[:500]}")
            summary["failed"] += 1
            progress.finish("failed")
            return

        registry.update_project(
            type_,
            n,
            project_name,
            status=result["status"],
            ll_path=result["ll_path"],
            graph_path=result["graph_path"],
            label=result["label"],
            error=None,
        )
        for stage in ("ir", "graph", "pragmas"):
            progress.mark(stage)
        if result["label"]:
            progress.mark("label")
        progress.mark("ready")
        progress.log(
            f"{project_id} | ready | {result['elapsed_seconds']:.1f}s"
        )
        summary["ready"] += 1
        progress.finish("ready")

    worker_limit = min(cfg.num_workers, len(project_refs))
    pool: Optional[ProcessPoolExecutor] = None
    futures = {}

    def finish_future(future) -> None:
        task = futures.pop(future)
        try:
            result = future.result()
        except Exception as exc:
            record_result(task, None, exc)
        else:
            record_result(task, result, None)

    try:
        for project_ref in project_refs:
            project_name = _project_name_from_ref(project_ref)
            project_id = project_name[:8]
            rec = registry.get_project(type_, n, project_name)
            label = (
                label_store.get(project_name)
                if label_store is not None
                else rec.get("label") if rec else None
            )
            label_is_missing = label_store is not None and (
                not label 
                or label.get("lut") in (None, "")
                or label.get("ff") in (None, "")
                or label.get("dsp") in (None, "")
                or label.get("bram") in (None, "")
                or label.get("cycles_max") in (None, "")
                or label.get("interval_max") in (None, "")
            )

            try:
                if label_is_missing:
                    if start_stage == "source":
                        destination = cfg.source_path_for(
                            type_, n, project_name
                        ).resolve()
                        if not _is_valid_retained_source(destination):
                            if rec is None:
                                registry.register_project(
                                    type_, n, project_name
                                )
                                rec = registry.get_project(
                                    type_, n, project_name
                                )
                            project_dir, kernel_name = _materialize_retained_source(
                                type_=type_,
                                n=n,
                                project_name=project_name,
                                project_ref=project_ref,
                                rec=rec,
                                extract_dir=extract_dir,
                                cfg=cfg,
                                force=force,
                            )
                            registry.update_project(
                                type_,
                                n,
                                project_name,
                                kernel_name=kernel_name,
                                project_dir=str(project_dir),
                                status="INVALID",
                            )
                    progress.log(f"{project_id} | skipped | no synthesis label")
                    summary["skipped"] += 1
                    progress.finish("skipped")
                    continue

                if rec is None:
                    registry.register_project(type_, n, project_name)
                    rec = registry.get_project(type_, n, project_name)

                project_dir: Optional[Path] = None
                kernel_name = rec.get("kernel_name") if rec else None
                if start_stage == "source":
                    # Always retain a compact source snapshot. The setting only
                    # controls whether the full extracted source cache is purged
                    # after processing the archive.
                    project_dir, kernel_name = _materialize_retained_source(
                        type_=type_,
                        n=n,
                        project_name=project_name,
                        project_ref=project_ref,
                        rec=rec,
                        extract_dir=extract_dir,
                        cfg=cfg,
                        force=force,
                    )
                    registry.update_project(
                        type_,
                        n,
                        project_name,
                        kernel_name=kernel_name,
                        project_dir=str(project_dir),
                    )
                elif rec and rec.get("project_dir"):
                    project_dir = Path(rec["project_dir"]).resolve()

                if not _should_process_project(rec, force):
                    progress.log(f"{project_id} | skipped | already complete")
                    summary["skipped"] += 1
                    progress.finish("skipped")
                    continue

                if start_stage == "label":
                    outcome = _relabel_only(
                        type_, n, project_name, rec, label_store, registry, cfg=cfg
                    )
                    progress.mark("label")
                    progress.log(f"{project_id} | {outcome}")
                    summary[outcome] += 1
                    progress.finish(outcome)
                    continue

                if project_dir is None:
                    raise FileNotFoundError(
                        f"Retained project source not found for {project_name}"
                    )

                if start_stage == "graph":
                    ll_path = project_ref.resolve()
                    dump_path = cfg.pragma_dump_path_for(
                        type_, n, project_name
                    ).resolve()
                    if not ll_path.is_file() or not dump_path.is_file():
                        raise FileNotFoundError(
                            f"Retained LLVM or pragma dump missing for {project_name}"
                        )
                else:
                    ll_path = cfg.ll_path_for(type_, n, project_name).resolve()

                existing = _existing_graph_path(
                    rec, project_name, graphs_dir=output_dir
                )
                task = {
                    "type": type_,
                    "n": n,
                    "project_name": project_name,
                    "project_dir": str(project_dir),
                    "kernel_name": kernel_name,
                    "ll_path": str(ll_path),
                    "existing_graph": str(existing) if existing else None,
                    "output_dir": str(output_dir.resolve()),
                    "start_stage": start_stage,
                    "label": label,
                    "cfg": cfg,
                    "force": force,
                }

                if worker_limit == 1:
                    result = _process_project_artifacts(task)
                    record_result(task, result, None)
                    continue

                if pool is None:
                    context = multiprocessing.get_context("fork")
                    pool = ProcessPoolExecutor(
                        max_workers=worker_limit,
                        mp_context=context,
                    )
                futures[pool.submit(_process_project_artifacts, task)] = task

                # Bound retained-but-unfinished work to one project per worker.
                # This overlaps preparation with processing without building a
                # large disk-heavy queue.
                if len(futures) >= worker_limit:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        finish_future(future)
            except Exception as exc:
                error = " ".join(str(exc).split())
                registry.update_project(
                    type_, n, project_name, status="FAILED", error=error[-1000:]
                )
                progress.log(f"{project_id} | failed | {error[:500]}")
                summary["failed"] += 1
                progress.finish("failed")

        for future in as_completed(tuple(futures)):
            finish_future(future)
    finally:
        if pool is not None:
            pool.shutdown()

    progress.close()
    return summary


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def _project_name_from_ref(ref: Path) -> str:
    if ref.is_dir():
        return ref.name
    if ref.name.endswith(".tar.gz"):
        return ref.name.removesuffix(".tar.gz")
    return ref.stem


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


def _retained_source_work_items(
    type_: str,
    n: int,
    cfg: Config,
) -> list[Path]:
    """Canonical compact source roots for compilation-stage retries."""

    archive_dir = cfg.source_archive_dir_for(type_, n)
    if not archive_dir.is_dir():
        return []
    return sorted(path for path in archive_dir.iterdir() if path.is_dir())


def _should_process_project(
    rec: Optional[dict],
    force: ForceOptions,
) -> bool:
    if force.any_project or force.label or force.download:
        return True
    if rec is None:
        return True
    return rec["status"] != "READY"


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
    if inner_tarball.is_dir():
        return inner_tarball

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


def _is_valid_retained_source(project_dir: Path) -> bool:
    try:
        _validate_retained_source(project_dir)
    except FileNotFoundError:
        return False
    return True


def _materialize_retained_source(
    *,
    type_: str,
    n: int,
    project_name: str,
    project_ref: Path,
    rec: Optional[dict],
    extract_dir: Path,
    cfg: Config,
    force: ForceOptions,
) -> tuple[Path, Optional[str]]:
    """Copy or reuse the compact snapshot used for compilation retries."""

    kernel_name = rec.get("kernel_name") if rec else None
    if project_ref.is_file():
        project_dir, archive_kernel = extract_inner_source(
            project_ref,
            cfg.source_path_for(type_, n, project_name),
            force=force.extract_inner,
            retain_model_ir=cfg.retain_model_ir,
        )
        kernel_name = kernel_name or archive_kernel
    else:
        project_dir = _resolve_project_dir(
            rec=rec,
            inner_tarball=project_ref,
            extract_dir=extract_dir,
            force=force,
        )
        kernel_name = kernel_name or project_dir.resolve().name
    if project_dir != cfg.source_path_for(type_, n, project_name).resolve():
        project_dir = _retain_project_source(
            type_, n, project_name, project_dir, cfg
        )
    return project_dir.resolve(), kernel_name


def _retain_project_source(
    type_: str,
    n: int,
    project_name: str,
    project_dir: Path,
    cfg: Config,
) -> Path:
    """Persist the minimal source tree required to compile and enrich graphs."""

    project_dir = project_dir.resolve()
    destination = cfg.source_path_for(type_, n, project_name).resolve()
    if project_dir == destination:
        _validate_retained_source(destination)
        return destination

    _validate_retained_source(project_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{project_name}.", dir=destination.parent)
    )
    try:
        shutil.copytree(
            project_dir / "firmware",
            staging / "firmware",
            symlinks=True,
        )
        shutil.copy2(
            project_dir / "hls4ml_config.yml",
            staging / "hls4ml_config.yml",
        )
        _validate_retained_source(staging)
        if destination.exists():
            shutil.rmtree(destination)
        staging.replace(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def _validate_retained_source(project_dir: Path) -> None:
    firmware = project_dir / "firmware"
    config = project_dir / "hls4ml_config.yml"
    if not firmware.is_dir():
        raise FileNotFoundError(f"Firmware directory not found: {firmware}")
    if not config.is_file():
        raise FileNotFoundError(f"hls4ml config not found: {config}")


def _all_project_sources_retained(
    type_: str,
    n: int,
    project_refs: list[Path],
    cfg: Config,
    registry: Registry,
) -> bool:
    for ref in project_refs:
        project_name = _project_name_from_ref(ref)
        expected = cfg.source_path_for(type_, n, project_name).resolve()
        rec = registry.get_project(type_, n, project_name)
        if rec is None or rec.get("project_dir") != str(expected):
            return False
        try:
            _validate_retained_source(expected)
        except FileNotFoundError:
            return False
    return bool(project_refs)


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
