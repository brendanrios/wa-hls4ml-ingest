"""Registry-aware adapter around :mod:`hls_ir_graph` graph construction."""

from __future__ import annotations

from pathlib import Path

from hls_ir_graph import graph_llvm
from hls_ir_graph.graph.programl import graph_via_binary as _core_graph_via_binary

from .config import Config
from .registry import Registry


def graph_project(
    type_: str, n: int, project_name: str, ll_path: Path, output_dir: Path,
    cfg: Config, registry: Registry, force: bool = False,
    label: dict | None = None,
) -> Path:
    rec = registry.get_project(type_, n, project_name)
    if rec is None:
        raise RuntimeError(f"Project {project_name} not in registry; compile first")
    if not force and rec["status"] in ("GRAPHED", "READY"):
        existing = rec.get("graph_path")
        if existing and Path(existing).exists():
            return Path(existing)
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_path = output_dir / f"{project_name}.json"
    directives = cfg.pragma_dump_path_for(type_, n, project_name)
    if not directives.is_file():
        raise FileNotFoundError(f"Directive artifact not found: {directives}")
    try:
        graph_llvm(
            ll_path, graph_path, directives,
            backend=cfg.backend, project_dir=Path(rec["project_dir"]),
            config=cfg.preprocessing_config(), label=label,
        )
    except Exception as exc:
        registry.update_project(type_, n, project_name, status="FAILED", error=str(exc)[:500])
        raise
    registry.update_project(
        type_, n, project_name, status="GRAPHED", graph_path=str(graph_path)
    )
    return graph_path


def _graph_via_binary(ll_path: Path, graph_path: Path, cfg: Config) -> None:
    """Compatibility hook retained for local benchmark scripts."""

    _core_graph_via_binary(ll_path, graph_path, cfg.preprocessing_config().programl)
