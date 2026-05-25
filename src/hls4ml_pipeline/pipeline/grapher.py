"""
grapher.py
----------
Converts LLVM IR (.ll) to a ProGraML graph JSON.

Supports two backends, controlled by Config:
  1. External binary  (cfg.programl_binary is set)     ← your custom build
  2. Python library   (cfg.use_programl_python = True)  ← fallback

To swap to your custom binary, set in config.json:
    "programl_binary": "/path/to/llvm2graph",
    "programl_to_json_binary": "/path/to/graph2json",
    "use_programl_python": false
"""

import json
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

    print(f"    [graph] {project_name}")
    t0 = time.time()

    try:
        if cfg.programl_binary and not cfg.use_programl_python:
            _graph_via_binary(ll_path, graph_path, cfg)
        else:
            _graph_via_python(ll_path, graph_path)
    except Exception as e:
        err = str(e)[:500]
        registry.update_project(type_, n, project_name, status="FAILED", error=err)
        raise

    elapsed = time.time() - t0
    print(f"    [graph] done in {elapsed:.1f}s → {graph_path.name}")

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

    Adjust this function if your binary's interface differs.
    For example, some builds take flags like:
        llvm2graph --ir <file.ll> --out <file.json>
    Just change the cmd list accordingly.
    """
    if cfg.programl_to_json_binary:
        # Two-stage: IR → proto graph → JSON
        ir_result = subprocess.run(
            [cfg.programl_binary, str(ll_path)],
            capture_output=True,
            timeout=60,
        )
        if ir_result.returncode != 0:
            raise RuntimeError(ir_result.stderr.decode()[:400])

        json_result = subprocess.run(
            [cfg.programl_to_json_binary],
            input=ir_result.stdout,
            capture_output=True,
            timeout=60,
        )
        if json_result.returncode != 0:
            raise RuntimeError(json_result.stderr.decode()[:400])

        graph_path.write_bytes(json_result.stdout)

    else:
        # Single binary that writes JSON directly
        result = subprocess.run(
            [cfg.programl_binary, str(ll_path), "-o", str(graph_path)],
            capture_output=True,
            timeout=60,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.decode()[:400])


# ---------------------------------------------------------------------------
# Backend: Python library
# ---------------------------------------------------------------------------

def _graph_via_python(ll_path: Path, graph_path: Path):
    """
    Use the `programl` Python library (pip install programl).
    Falls back gracefully with a clear error if not installed.
    """
    try:
        import programl
        import networkx as nx
    except ImportError as e:
        raise ImportError(
            "programl Python library not installed. "
            "Either `pip install programl` or set cfg.programl_binary."
        ) from e

    ir = ll_path.read_text()
    G = programl.from_llvm_ir(ir, version="16")
    G = programl.to_networkx(G)
    data = nx.node_link_data(G)

    with open(graph_path, "w") as f:
        json.dump(data, f)