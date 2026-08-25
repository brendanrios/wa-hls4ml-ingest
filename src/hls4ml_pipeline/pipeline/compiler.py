"""Emit LLVM IR for extracted hls4ml projects."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path

from .config import Config
from .registry import Registry


# hls4ml's generated Conv1D resource implementation still uses this Vivado
# HLS core name.  Vitis 2025 treats it as a hard frontend error, despite the
# directive not affecting the emitted CDFG.  Remove it only in the disposable
# preprocessed copy; source projects and every other pragma remain untouched.
_UNSUPPORTED_RESOURCE_PRAGMA = re.compile(
    r"^[^\S\r\n]*#pragma\s+HLS\s+RESOURCE\b(?=[^\r\n]*\bcore\s*=\s*ROM_nP_BRAM\b)[^\r\n]*(?:\r?\n|$)",
    re.IGNORECASE | re.MULTILINE,
)
_STATIC_INITIALIZER = re.compile(
    r"^(?P<header>define\s+internal\s+void\s+@__cxx_global_var_init(?:\.\d+)?\(\)[^{]*\{).*?^\}",
    re.MULTILINE | re.DOTALL,
)
_LINE_MARKER = re.compile(
    r'(?m)^#\s+\d+\s+"(?P<path>[^"]+)"[^\n]*\n'
)
_WEIGHT_INITIALIZER = re.compile(
    r"(?m)^(?P<declaration>[^\n;{}]*\[[^\n;{}]+\])"
    r"\s*=\s*\{[^\n;]*\};"
)


def _failure_detail(output: str, limit: int = 1500) -> str:
    """Prefer actual compiler errors over trailing pragma-dump warnings."""

    lines = output.strip().splitlines()
    error_lines = [
        line.strip()
        for line in lines
        if re.search(r"\b(?:fatal )?error:", line, flags=re.IGNORECASE)
    ]
    detail = " | ".join(error_lines) if error_lines else " ".join(lines)
    return " ".join(detail.split())[-limit:]


def _run(
    cmd: list[str], *, stage: str, cwd: Path, env: dict[str, str], timeout: int,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        detail = _failure_detail(result.stderr or result.stdout)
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


def _remove_unsupported_resource_pragmas(preprocessed: Path) -> int:
    text = preprocessed.read_text()
    # Preserve the matched line ending so Vitis diagnostics after this
    # compatibility edit still point to the original source line.
    clean, count = _UNSUPPORTED_RESOURCE_PRAGMA.subn(
        lambda match: (
            "\r\n"
            if match.group(0).endswith("\r\n")
            else "\n"
            if match.group(0).endswith("\n")
            else ""
        ),
        text,
    )
    if count:
        preprocessed.write_text(clean)
    return count


def _remove_generated_weight_initializers(preprocessed: Path) -> int:
    """Keep generated weight declarations but omit their scalar values.

    hls4ml emits each synthesis weight array as one enormous initializer line.
    The graph pipeline already discards the resulting C++ startup functions,
    so compiling every scalar constructor only wastes time and adds template
    functions unrelated to the hardware CDFG. Restrict the rewrite to text
    attributed by preprocessor line markers to ``firmware/weights/*.h``.
    """

    text = preprocessed.read_text()
    markers = list(_LINE_MARKER.finditer(text))
    pieces: list[str] = []
    cursor = 0
    count = 0
    for index, marker in enumerate(markers):
        start = marker.end()
        end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        pieces.append(text[cursor:start])
        segment = text[start:end]
        source = Path(marker.group("path"))
        if source.suffix == ".h" and source.parent.name == "weights":
            segment, removed = _WEIGHT_INITIALIZER.subn(
                lambda match: f"{match.group('declaration').rstrip()};",
                segment,
            )
            count += removed
        pieces.append(segment)
        cursor = end
    if count:
        preprocessed.write_text("".join(pieces))
    return count


def _collapse_static_initializers(ir: str) -> str:
    """Replace C++ global-constructor bodies with no-ops.

    hls4ml weights and biases are represented by typed global arrays.  Vitis
    additionally emits one ``ap_fixed(double)`` constructor sequence per
    scalar to populate them at host startup.  That sequence is not hardware
    CDFG: synthesis consumes the global array as ROM/constant data.  Keeping
    the globals but replacing their startup functions retains array shape and
    element type without thousands of value-specific operations.
    """

    return _STATIC_INITIALIZER.sub(
        lambda match: f"{match.group('header')}\nentry:\n  ret void\n}}",
        ir,
    )


def _strip_nonsemantic_metadata(ir: str) -> str:
    """Remove Vitis DWARF and LLVM metadata unused by the CDFG flow."""

    ir = re.sub(r", ![A-Za-z0-9_.]+ !\d+", "", ir)
    ir = re.sub(r"\s+![A-Za-z0-9_.]+ !\d+", "", ir)
    ir = re.sub(
        r"^\s*(?:tail )?call void @llvm\.(?:dbg\.[^(]+|experimental\.noalias\.scope\.decl)\(.*\)(?: #\d+)?\s*\n",
        "",
        ir,
        flags=re.MULTILINE,
    )
    ir = re.sub(r"^declare void @llvm\.dbg\.[^\n]*\n", "", ir, flags=re.MULTILINE)
    return re.sub(r"^!.*(?:\n|$)", "", ir, flags=re.MULTILINE)


def _restore_target_triple(ir: str, original: str) -> str:
    """Restore the Vitis target after stock opt uses an analysis-only triple."""

    match = _TARGET_TRIPLE.search(original)
    if match is None:
        raise ValueError("Original LLVM IR has no target triple")
    replacement = match.group(0)
    restored, count = _TARGET_TRIPLE.subn(replacement, ir, count=1)
    if count != 1:
        raise ValueError("Canonicalized LLVM IR has no unique target triple")
    return restored


def _hierarchy_signature(ir_path: Path) -> dict[str, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Return the function/block adjacency required by hierarchy enrichment.

    Successor order is deliberately ignored. InstCombine can negate a branch
    condition and swap its true/false labels without changing CFG adjacency;
    canonical graph edges do not retain that branch ordering.
    """

    from .hierarchy import parse_llvm_hierarchy

    return {
        function: tuple(
            (block.name, tuple(sorted(block.successors))) for block in blocks
        )
        for function, blocks in parse_llvm_hierarchy(ir_path).items()
    }


def _validate_canonicalized_ir(original: Path, candidate: Path) -> None:
    """Reject rewrites that invalidate hierarchy or HLS pragma enrichment."""

    original_text = original.read_text()
    candidate_text = candidate.read_text()
    if _hierarchy_signature(candidate) != _hierarchy_signature(original):
        raise RuntimeError(
            "LLVM canonicalization changed the function/block CFG signature"
        )
    for label, pattern in (
        ("Vitis intrinsic", _VITIS_INTRINSIC),
        ("pragma carrier", _PRAGMA_CARRIER),
    ):
        before = len(pattern.findall(original_text))
        after = len(pattern.findall(candidate_text))
        if after != before:
            raise RuntimeError(
                f"LLVM canonicalization changed {label} count: {before} -> {after}"
            )


def _canonicalize_llvm_ir(
    source: Path,
    destination: Path,
    cfg: Config,
    *,
    cwd: Path,
    env: dict[str, str],
) -> None:
    """Run the explicitly configured conservative LLVM pass pipeline."""

    passes = cfg.llvm_canonicalization_passes.strip()
    if not passes:
        destination.write_text(source.read_text())
        return
    opt_binary = Path(cfg.llvm_opt_binary)
    if not opt_binary.is_file():
        raise FileNotFoundError(f"Required LLVM opt tool not found: {opt_binary}")
    optimized = source.with_name("canonicalized.ll")
    _run(
        [
            str(opt_binary),
            "-S",
            "-opaque-pointers=0",
            f"-mtriple={cfg.llvm_analysis_triple}",
            f"-passes={passes}",
            str(source),
            "-o",
            str(optimized),
        ],
        stage="LLVM canonicalization",
        cwd=cwd,
        env=env,
        timeout=cfg.vitis_timeout_seconds,
    )
    restored = _restore_target_triple(optimized.read_text(), source.read_text())
    optimized.write_text(restored)
    _validate_canonicalized_ir(source, optimized)
    destination.write_text(restored)


def _compile_vitis(project_dir: Path, source: Path, output_ll: Path, dump_path: Path, cfg: Config) -> None:
    for path in (Path(cfg.vitis_clang_binary),):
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
        raw_ll = work / "source.ll"

        _run(
            [cfg.vitis_clang_binary, str(source), "-E", "-std=c++0x", *args, "-o", str(preprocessed)],
            stage="Vitis preprocessing", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )
        _remove_unsupported_resource_pragmas(preprocessed)
        _remove_generated_weight_initializers(preprocessed)
        result = _run(
            [
                cfg.vitis_clang_binary, str(preprocessed), "-S", "-emit-llvm",
                "-Wpragmas", "-Wdump-hls-pragmas", "-Wno-error=dump-hls-pragmas",
                *args, "-Xclang", "-no-opaque-pointers", "-o", str(raw_ll),
            ],
            stage="Vitis LLVM emission", cwd=project_dir, env=env, timeout=cfg.vitis_timeout_seconds,
        )
        dump_path.write_text(result.stderr)
        if not raw_ll.is_file() or not raw_ll.stat().st_size:
            raise RuntimeError("Vitis LLVM emission completed without producing textual IR")
        # Vitis-only fpga intrinsics make stock LLVM 16 crash while upgrading
        # them. They remain ordinary external calls, preserving graph
        # connectivity for ProGraML without pretending to know their meaning.
        text = raw_ll.read_text()
        text = text.replace("llvm.fpga.", "vitis.fpga.")
        text = _collapse_static_initializers(text)
        output_ll.write_text(_strip_nonsemantic_metadata(text))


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

    try:
        _compile_vitis(project_dir, source, output_ll, dump_path, cfg)
    except (FileNotFoundError, subprocess.TimeoutExpired, RuntimeError) as exc:
        registry.update_project(type_, n, project_name, status="FAILED", error=str(exc)[:500])
        raise RuntimeError(f"compile: {exc}") from exc

    registry.update_project(
        type_, n, project_name, status="COMPILED", project_dir=str(project_dir),
        ll_path=str(output_ll),
    )
    return output_ll
