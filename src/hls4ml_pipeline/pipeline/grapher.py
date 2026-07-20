"""
grapher.py
----------
Converts LLVM IR (.ll) to a ProGraML graph JSON.
"""

import subprocess
import time
from pathlib import Path

from .config import Config
from .registry import Registry


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def graph_project(
    type_: str,
    n: int,
    project_name: str,
    ll_path: Path,
    output_dir: Path,
    cfg: Config,
    registry: Registry,
    force: bool = False,
) -> Path:
    """
    Convert a .ll file to a ProGraML graph JSON.

    output_dir: where to save the graph (under graphs/<type>/<archive_n>/)
    Returns: path to saved .json graph file.
    Updates registry on success or failure.
    """
    rec = registry.get_project(type_, n, project_name)
    if rec is None:
        raise RuntimeError(f"Project {project_name} not in registry; compile first")

    # Already graphed?
    if not force and rec["status"] in ("GRAPHED", "READY"):
        gp = rec.get("graph_path")
        if gp and Path(gp).exists():
            return Path(gp)

    output_dir.mkdir(parents=True, exist_ok=True)
    # kernel_name = rec.get("kernel_name")
    graph_path = output_dir / f"{project_name}.json"

    project_id = project_name[:8]
    print(f"    {project_id} | graph")
    t0 = time.perf_counter()

    try:
        _graph_via_binary(ll_path, graph_path, cfg)
    except Exception as e:
        err = str(e)[:500]
        registry.update_project(type_, n, project_name, status="FAILED", error=err)
        raise

    try:
        from ll_hls4ml.pragmas import inject_vitis_pragmas

        dump_path = cfg.pragma_dump_path_for(type_, n, project_name)
        if not dump_path.is_file():
            raise FileNotFoundError(f"Vitis pragma dump not found: {dump_path}")
        stats = inject_vitis_pragmas(graph_path, dump_path)
        print(f"    {project_id} | pragmas | {stats['pragma_nodes_injected']} nodes")
    except Exception as e:
        err = str(e)[:500]
        registry.update_project(type_, n, project_name, status="FAILED", error=err)
        raise

    elapsed = time.perf_counter() - t0
    print(f"    {project_id} | graphed | {elapsed:.1f}s")

    registry.update_project(
        type_, n, project_name,
        status="GRAPHED",
        graph_path=str(graph_path),
    )
    return graph_path


# ---------------------------------------------------------------------------
# Backend: external binary
# ---------------------------------------------------------------------------

def _graph_via_binary(ll_path: Path, graph_path: Path, cfg: Config):
    """
    Call the external ProGraML binary pipeline:
        llvm2graph <file.ll> | graph2json > output.json
    """
    # Two-stage: IR → proto graph → JSON
    ir_result = subprocess.run(
        [cfg.programl_binary, str(ll_path)],
        capture_output=True,
        timeout=300,
    )
    if ir_result.returncode != 0:
        raise RuntimeError(ir_result.stderr.decode()[:400])

    json_result = subprocess.run(
        [cfg.programl_to_json_binary],
        input=ir_result.stdout,
        capture_output=True,
        timeout=300,
    )
    if json_result.returncode != 0:
        raise RuntimeError(json_result.stderr.decode()[:400])

    graph_path.write_bytes(json_result.stdout)
