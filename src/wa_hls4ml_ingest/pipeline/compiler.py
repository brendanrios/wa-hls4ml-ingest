"""Registry-aware adapter around :mod:`hls_ir_graph` compilation."""

from __future__ import annotations

import subprocess
from pathlib import Path

from hls_ir_graph import compile_project

from .config import Config
from .registry import Registry


def compile_project_to_ll(
    type_: str, n: int, project_name: str, project_dir: Path, cfg: Config,
    registry: Registry, force: bool = False,
) -> Path:
    project_dir = project_dir.resolve()
    source = (project_dir / cfg.hls_source_file).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"HLS source not found: {source}")
    output_ll = cfg.ll_path_for(type_, n, project_name).resolve()
    directives = cfg.pragma_dump_path_for(type_, n, project_name).resolve()
    compiler_log = output_ll.with_suffix(".compiler.log")
    output_ll.parent.mkdir(parents=True, exist_ok=True)
    if not force and output_ll.exists() and directives.exists():
        return output_ll
    try:
        compile_project(
            project_dir, output_ll, directives, compiler_log,
            backend=cfg.backend, config=cfg.preprocessing_config(),
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, RuntimeError) as exc:
        registry.update_project(type_, n, project_name, status="FAILED", error=str(exc)[:500])
        raise RuntimeError(f"compile: {exc}") from exc
    registry.update_project(
        type_, n, project_name, status="COMPILED",
        project_dir=str(project_dir), ll_path=str(output_ll),
    )
    return output_ll
