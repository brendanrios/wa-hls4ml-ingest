"""End-to-end recovery and processing of the parallel Bambu dataset."""

from __future__ import annotations

import os
import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .bambu_synthesis import TIMING_LABEL_SCHEMA, run_bambu_synthesis
from .compiler import compile_project_to_ll
from .config import Config
from .grapher import graph_project
from .labels import attach_label_to_graph
from .registry import Registry


@dataclass(frozen=True)
class BambuForce:
    reconstruct: bool = False
    compile: bool = False
    graph: bool = False
    synthesis: bool = False

    @classmethod
    def all(cls) -> "BambuForce":
        return cls(True, True, True, True)


def validate_bambu_environment(cfg: Config) -> None:
    """Fail once, before scheduling hundreds of expensive project jobs."""

    required_dirs = {
        "bambu_hls4ml_root": cfg.bambu_hls4ml_root,
    }
    for name, value in required_dirs.items():
        if not value or not Path(value).is_dir():
            raise FileNotFoundError(f"{name} is not a directory: {value or '<unset>'}")
    executables = {
        "bambu_binary": cfg.bambu_binary,
        "bambu_python_binary": cfg.resolved_bambu_python(),
        "bambu_clang_binary": cfg.bambu_clang_binary,
    }
    for name, value in executables.items():
        resolved = shutil.which(value) if "/" not in value else value
        if not resolved or not Path(resolved).is_file() or not os.access(resolved, os.X_OK):
            raise FileNotFoundError(f"{name} is not executable: {value}")
    for name, value in (
        ("programl_binary", cfg.programl_binary),
        ("programl_to_json_binary", cfg.programl_to_json_binary),
    ):
        resolved = shutil.which(value) if "/" not in value else value
        if not resolved or not Path(resolved).is_file():
            raise FileNotFoundError(f"{name} not found: {value}")


def discover_vitis_archives(type_: str, cfg: Config) -> list[int]:
    root = cfg.source_dir / type_
    archives = []
    for path in sorted(root.glob("archive_*")):
        if not path.is_dir() or not next(path.iterdir(), None):
            continue
        try:
            archives.append(int(path.name.removeprefix("archive_")))
        except ValueError:
            pass
    return archives


def _valid_generated_project(path: Path) -> bool:
    return (
        (path / "firmware/myproject.cpp").is_file()
        and (path / "firmware/ac_types").is_dir()
        and (path / "recovery.json").is_file()
    )


def _reconstruct_project(
    vitis_project: Path,
    output_project: Path,
    work_dir: Path,
    cfg: Config,
    *,
    force: bool,
) -> Path:
    if _valid_generated_project(output_project) and not force:
        return output_project.resolve()
    hls4ml_root = Path(cfg.bambu_hls4ml_root)
    if not cfg.bambu_hls4ml_root:
        raise RuntimeError("bambu_hls4ml_root must point to the Bambu-enabled hls4ml checkout")

    output_project.parent.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().with_name("bambu_project.py")
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output_project.name}.", dir=output_project.parent))
    staged_project = staging_root / "project"
    log_path = work_dir / "reconstruction.log"
    command = [
        cfg.resolved_bambu_python(), str(script), str(vitis_project.resolve()),
        str(staged_project), "--hls4ml-root", str(hls4ml_root.resolve()),
        "--project-name", "myproject",
    ]
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=cfg.bambu_synthesis_timeout_seconds,
            check=False,
        )
        log_path.write_text("command: " + " ".join(command) + "\n" + result.stdout)
        if result.returncode:
            raise RuntimeError(
                f"Bambu project reconstruction exited with status {result.returncode}; "
                f"see {log_path}"
            )
        if not _valid_generated_project(staged_project):
            raise RuntimeError(f"Reconstruction produced an incomplete project; see {log_path}")
        if output_project.exists():
            shutil.rmtree(output_project)
        staged_project.replace(output_project)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Bambu project reconstruction timed out after "
            f"{cfg.bambu_synthesis_timeout_seconds}s; see {log_path}"
        ) from exc
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
    return output_project.resolve()


def _worker(task: dict) -> dict:
    started = time.perf_counter()
    cfg: Config = task["cfg"]
    force: BambuForce = task["force"]
    type_ = task["type"]
    n = task["n"]
    name = task["name"]
    output_project = cfg.source_path_for(type_, n, name)
    work_dir = cfg.synthesis_dir / type_ / f"archive_{n}" / name

    project_dir = _reconstruct_project(
        Path(task["vitis_project"]), output_project, work_dir, cfg,
        force=force.reconstruct,
    )
    with tempfile.TemporaryDirectory(prefix="bambu-registry-") as temp:
        registry = Registry(Path(temp) / "registry.json")
        registry.register_archive(type_, n)
        registry.register_project(type_, n, name)
        registry.update_project(type_, n, name, project_dir=str(project_dir))
        ll_path = compile_project_to_ll(
            type_, n, name, project_dir, cfg, registry, force=force.compile
        )
        graph_path = cfg.graphs_path_for(type_, n) / f"{name}.json"
        if force.graph or not graph_path.is_file():
            graph_path = graph_project(
                type_, n, name, ll_path, cfg.graphs_path_for(type_, n),
                cfg, registry, force=force.graph,
            )
        report_path, label = run_bambu_synthesis(
            project_dir, work_dir, cfg, force=force.synthesis
        )
        attach_label_to_graph(graph_path, label)
        labels_path = cfg.labels_path_for(type_, n, name)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        labels_path.write_text(json.dumps(label, indent=2) + "\n")
    return {
        "name": name,
        "project_dir": str(project_dir),
        "ll_path": str(ll_path),
        "graph_path": str(graph_path),
        "report_path": str(report_path),
        "labels_path": str(labels_path),
        "label": label,
        "elapsed_seconds": time.perf_counter() - started,
    }


def process_bambu_archive(
    type_: str,
    n: int,
    source_cfg: Config,
    output_cfg: Config,
    registry: Registry,
    force: BambuForce = BambuForce(),
) -> dict:
    """Recover, graph, synthesize, and label every retained Vitis project."""

    vitis_archive = source_cfg.source_archive_dir_for(type_, n)
    if not vitis_archive.is_dir():
        raise FileNotFoundError(f"Retained Vitis source archive not found: {vitis_archive}")
    projects = sorted(path for path in vitis_archive.iterdir() if path.is_dir())
    if not projects:
        raise FileNotFoundError(f"No retained Vitis projects under {vitis_archive}")
    if output_cfg.bambu_num_workers < 1:
        raise ValueError("bambu_num_workers must be at least 1")

    if not registry.archive_exists(type_, n):
        registry.register_archive(type_, n)
    tasks = []
    skipped = 0
    for vitis_project in projects:
        name = vitis_project.name
        if registry.get_project(type_, n, name) is None:
            registry.register_project(type_, n, name)
        rec = registry.get_project(type_, n, name)
        complete = (
            rec and rec.get("status") == "READY"
            and rec.get("graph_path") and Path(rec["graph_path"]).is_file()
            and rec.get("ll_path") and Path(rec["ll_path"]).is_file()
            and isinstance(rec.get("label"), dict)
            and rec["label"].get("timing_label_schema") == TIMING_LABEL_SCHEMA
            and _valid_generated_project(output_cfg.source_path_for(type_, n, name))
        )
        if complete and not any(vars(force).values()):
            skipped += 1
            continue
        tasks.append({
            "type": type_, "n": n, "name": name,
            "vitis_project": str(vitis_project), "cfg": output_cfg, "force": force,
        })

    summary = {"total": len(projects), "ready": 0, "failed": 0, "skipped": skipped}

    def record(task: dict, result: dict | None, exc: Exception | None) -> None:
        name = task["name"]
        if exc is not None:
            error = " ".join(str(exc).split())
            registry.update_project(type_, n, name, status="FAILED", error=error[-1000:])
            summary["failed"] += 1
            print(f"  {name[:8]} | failed | {error[:500]}")
            return
        registry.update_project(
            type_, n, name, status="READY", project_dir=result["project_dir"],
            ll_path=result["ll_path"], graph_path=result["graph_path"],
            label=result["label"], bambu_report=result["report_path"], error=None,
            labels_path=result["labels_path"],
        )
        summary["ready"] += 1
        print(f"  {name[:8]} | ready | {result['elapsed_seconds']:.1f}s")

    if output_cfg.bambu_num_workers == 1:
        for task in tasks:
            try:
                record(task, _worker(task), None)
            except Exception as exc:
                record(task, None, exc)
    else:
        with ProcessPoolExecutor(max_workers=output_cfg.bambu_num_workers) as pool:
            futures = {pool.submit(_worker, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    record(task, future.result(), None)
                except Exception as exc:
                    record(task, None, exc)

    archive_status = "READY" if summary["failed"] == 0 else "FAILED"
    archive_error = (
        None if summary["failed"] == 0
        else f"{summary['failed']} of {summary['total']} Bambu projects failed"
    )
    registry.update_archive(type_, n, status=archive_status, error=archive_error)
    return summary
