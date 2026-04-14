"""
compiler.py
-----------
Emits LLVM IR from an HLS4ML project's C++ source using a configurable
clang binary and flags.

The clang binary and all flags are pulled from Config, so swapping between:
  - system clang++-16
  - Bambu's bundled clang
  - Vitis's custom LLVM clang
requires changing only config.clang_binary (and possibly config.clang_flags).
"""

import subprocess
import time
from pathlib import Path

from .config import Config
from .registry import Registry


def compile_project_to_ll(
    type_: str,
    n: int,
    project_name: str,
    project_dir: Path,
    cfg: Config,
    registry: Registry,
) -> Path:
    """
    Compile a single HLS4ML project to LLVM IR (.ll).

    project_dir: path to the extracted project root (contains firmware/)
    Returns: path to the emitted .ll file.
    Updates registry project record on success or failure.
    """
    rec = registry.get_project(type_, n, project_name)

    # Check if already compiled
    rec = registry.get_project(type_, n, project_name)
    if rec["status"] in ("COMPILED", "GRAPHED", "READY"):
        ll = rec.get("ll_path")
        if ll and Path(ll).exists():
            return Path(ll)

    source_file = cfg.hls_source_file
    output_ll = project_dir / cfg.ll_output_filename

    cmd = [
        cfg.clang_binary,
        source_file,
        *cfg.clang_flags,
        f"-I{Path(source_file).parent / 'ap_types'}", # include of ap_types, will need to change for Bambu
        "-o", cfg.ll_output_filename,
    ]

    print(f"    [compile] {project_name}")
    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        err = "Compilation timed out after 120s"
        registry.update_project(type_, n, project_name, status="FAILED", error=err)
        raise RuntimeError(f"[{project_name}] {err}")
    except FileNotFoundError:
        err = f"Compiler binary not found: {cfg.clang_binary!r}"
        registry.update_project(type_, n, project_name, status="FAILED", error=err)
        raise RuntimeError(f"[{project_name}] {err}")

    if result.returncode != 0:
        err = result.stderr.strip()[:500]  # truncate noisy errors
        registry.update_project(type_, n, project_name, status="FAILED", error=err)
        raise RuntimeError(f"[{project_name}] clang failed:\n{err}")

    elapsed = time.time() - t0
    print(f"    [compile] done in {elapsed:.1f}s")

    registry.update_project(
        type_, n, project_name,
        status="COMPILED",
        project_dir=str(project_dir),
        ll_path=str(output_ll),
    )
    return output_ll