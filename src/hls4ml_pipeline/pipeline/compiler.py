"""Emit LLVM IR for extracted hls4ml projects."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .config import Config
from .registry import Registry


def _run(
    cmd: list[str], *, stage: str, cwd: Path, env: dict[str, str], timeout: int,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        detail = " ".join((result.stderr or result.stdout).strip().split())[-1000:]
        raise RuntimeError(f"{stage} failed (exit {result.returncode}): {detail}")
    return result


def _vitis_env(cfg: Config) -> dict[str, str]:
    env = os.environ.copy()
    library_dir = Path(cfg.vitis_root) / "lib/lnx64.o"
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(library_dir), env.get("LD_LIBRARY_PATH", "")) if value
    )
    return env


def _vitis_args(project_dir: Path, cfg: Config) -> list[str]:
    autopilot = Path(cfg.vitis_root) / "common/technology/autopilot"
    return [
        "-fhls", "-fno-exceptions", "-fno-math-errno", "-fno-threadsafe-statics",
        "-fno-use-cxa-atexit", "-target", cfg.vitis_target,
        "-D__VITIS_HLS__", "-DAESL_SYN", "-D__SYNTHESIS__", "-D__HLS_SYN__",
        f"-I{autopilot}", f"-I{autopilot / 'ap_sysc'}",
        f"-I{project_dir / 'firmware/ap_types'}",
        "-include", str(autopilot / "etc/autopilot_ssdm_op.h"),
    ]


def _compile_vitis(project_dir: Path, source: Path, output_ll: Path, dump_path: Path, cfg: Config) -> None:
    for path in (Path(cfg.vitis_clang_binary), Path(cfg.llvm_dis_binary), Path(cfg.llvm_as_binary)):
        if not path.is_file():
            raise FileNotFoundError(f"Required Vitis tool not found: {path}")
    autopilot_header = Path(cfg.vitis_root) / "common/technology/autopilot/etc/autopilot_ssdm_op.h"
    if not autopilot_header.is_file():
        raise FileNotFoundError(f"Required Vitis header not found: {autopilot_header}")

    env = _vitis_env(cfg)
    args = _vitis_args(project_dir, cfg)
    with tempfile.TemporaryDirectory(prefix="vitis-ir-", dir=output_ll.parent) as temp:
        work = Path(temp)
        preprocessed = work / "source.pp.cpp"
        bitcode = work / "source.bc"
        disassembled_ll = work / "source.disassembled.ll"
        clean_ll = work / "source.clean.ll"
        clean_bc = work / "source.clean.bc"

        _run(
            [cfg.vitis_clang_binary, str(source), "-E", "-std=c++0x", *args, "-o", str(preprocessed)],
            stage="Vitis preprocessing", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )
        result = _run(
            [
                cfg.vitis_clang_binary, str(preprocessed), "-c", "-emit-llvm", "-flto",
                "-Wpragmas", "-Wdump-hls-pragmas", "-Wno-error=dump-hls-pragmas",
                *args, "-o", str(bitcode),
            ],
            stage="Vitis LLVM emission", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )
        dump_path.write_text(result.stderr)
        if not bitcode.is_file() or not bitcode.stat().st_size:
            raise RuntimeError("Vitis LLVM emission completed without producing bitcode")
        _run(
            [cfg.llvm_dis_binary, "-opaque-pointers=0", str(bitcode), "-o", str(disassembled_ll)],
            stage="LLVM 16 disassembly", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )
        # Vitis pragma metadata uses an LLVM 7-only shape. Removing only the
        # attachments lets LLVM 16 parse the instruction stream unchanged.
        clean_ll.write_text(re.sub(r" !fpga\.[A-Za-z0-9_.]+ !\d+", "", disassembled_ll.read_text()))
        _run(
            [cfg.llvm_as_binary, "-opaque-pointers=0", str(clean_ll), "-o", str(clean_bc)],
            stage="LLVM 16 assembly", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )
        _run(
            [cfg.llvm_dis_binary, "-opaque-pointers=0", str(clean_bc), "-o", str(output_ll)],
            stage="LLVM 16 final disassembly", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )


def compile_project_to_ll(
    type_: str, n: int, project_name: str, project_dir: Path, cfg: Config,
    registry: Registry, force: bool = False,
) -> Path:
    """Compile one project and record its normalized LLVM IR path."""

    # Projects are often discovered through paths relative to the pipeline
    # working directory.  Clang runs with the project as its cwd, so every
    # path handed to it must be absolute.
    project_dir = project_dir.resolve()
    source = (project_dir / cfg.hls_source_file).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"HLS source not found: {source}")
    # These paths are also passed to subprocesses whose cwd is the HLS
    # project, so config-relative data paths must not leak into commands.
    output_ll = cfg.ll_path_for(type_, n, project_name).resolve()
    dump_path = cfg.pragma_dump_path_for(type_, n, project_name).resolve()
    output_ll.parent.mkdir(parents=True, exist_ok=True)
    if not force and output_ll.exists() and dump_path.exists():
        return output_ll

    project_id = project_name[:8]
    print(f"    {project_id} | compile")
    start = time.perf_counter()
    try:
        _compile_vitis(project_dir, source, output_ll, dump_path, cfg)
    except (FileNotFoundError, subprocess.TimeoutExpired, RuntimeError) as exc:
        registry.update_project(type_, n, project_name, status="FAILED", error=str(exc)[:500])
        raise RuntimeError(f"compile: {exc}") from exc

    print(f"    {project_id} | compiled | {time.perf_counter() - start:.1f}s")
    registry.update_project(
        type_, n, project_name, status="COMPILED", project_dir=str(project_dir),
        ll_path=str(output_ll),
    )
    return output_ll
