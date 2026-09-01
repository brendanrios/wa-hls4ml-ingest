"""Run Bambu HLS and normalize ``bambu_results.xml`` into dataset labels."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import Config


TIMING_LABEL_SCHEMA = "post_logic_targets_v1"

# hls4ml's Vitis part spelling is not identical to Bambu's technology-database
# spelling.  Keep this local because the upstream mapping currently omits the
# Alveo U250 part used by this dataset.
BAMBU_DEVICE_ALIASES = {
    "xcu250-figd2104-2L-e": "xcu250-2Lfigd2104",
}

_ALIASES = {
    "lut": ("SLICE_LUTS", "LUTS", "LUT", "LOGIC_ELEMENTS", "ALMS"),
    "ff": ("REGISTERS", "FLIP_FLOPS", "FFS", "FF"),
    "dsp": ("DSPS", "DSP", "MULTIPLIERS"),
    "bram": ("BRAMS", "BRAM", "BLOCK_RAMS", "BLOCK_RAM"),
    "uram": ("URAMS", "URAM"),
}

_POST_LOGIC_ALIASES = {
    "cycles_max": ("MAX_CYCLES", "CYCLES_MAX", "CYCLES"),
    "cycles_min": ("MIN_CYCLES", "CYCLES_MIN", "CYCLES"),
    "interval_max": ("MAX_II", "INTERVAL_MAX", "II_MAX", "II"),
    "interval_min": ("MIN_II", "INTERVAL_MIN", "II_MIN", "II"),
    "estimated_clock": (
        "ESTIMATED_CLOCK", "CLOCK_PERIOD", "PERIOD", "MIN_PERIOD"
    ),
    "target_clock": ("TARGET_CLOCK", "TARGET_CLOCK_PERIOD", "CLOCK_PERIOD"),
}


def _number(value: str) -> float:
    text = value.strip().lower().replace(",", "")
    for suffix in ("nanoseconds", "nsec", "ns", "cycles", "cycle"):
        if text.endswith(suffix):
            text = text[: -len(suffix)].strip()
            break
    return float(text)


def _reported_values(root: ET.Element) -> dict[str, str]:
    """Flatten attributes/text while preferring evaluation/resource summaries."""

    values: dict[str, str] = {}
    nodes = list(root.iter())
    # Broad metadata first, then the report's canonical summaries overwrite it.
    preferred = [
        node for node in nodes
        if node.tag.rsplit("}", 1)[-1].lower() in {"resources", "evaluation"}
    ]
    for node in [*nodes, *preferred]:
        tag = node.tag.rsplit("}", 1)[-1].upper()
        # Older evaluation reports use ``<LUTS value="..."/>`` rather than
        # attributes on a resources/evaluation summary.
        if "value" in node.attrib:
            values[tag] = node.attrib["value"]
        elif "VALUE" in node.attrib:
            values[tag] = node.attrib["VALUE"]
        if node.text and node.text.strip() and len(node) == 0:
            values[tag] = node.text.strip()
        for key, value in node.attrib.items():
            values[key.upper()] = value
    return values


def _post_logic_values(root: ET.Element) -> dict[str, str]:
    """Extract only metrics produced by post-logic evaluation.

    Current reports store these on ``<evaluation>``. Legacy evaluation reports
    use top-level ``<METRIC value="..."/>`` elements. Simulation runs and HLS
    schedule metadata are intentionally excluded from canonical targets.
    """

    values: dict[str, str] = {}
    if root.tag.rsplit("}", 1)[-1].lower() == "bambu_results":
        for node in root:
            tag = node.tag.rsplit("}", 1)[-1].upper()
            value = node.attrib.get("value") or node.attrib.get("VALUE")
            if value is not None:
                values[tag] = value
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1].lower() != "evaluation":
            continue
        for key, value in node.attrib.items():
            values[key.upper()] = value
        for child in node:
            tag = child.tag.rsplit("}", 1)[-1].upper()
            value = child.attrib.get("value") or child.attrib.get("VALUE")
            if value is not None:
                values[tag] = value
    return values


def parse_bambu_results(report_path: Path) -> dict:
    """Parse the stable report concepts while tolerating Bambu schema variants."""

    try:
        root = ET.parse(report_path).getroot()
    except ET.ParseError as exc:
        raise RuntimeError(f"Malformed Bambu results XML {report_path}: {exc}") from exc
    values = _reported_values(root)
    post_logic = _post_logic_values(root)
    label: dict[str, float | str] = {
        "backend": "bambu",
        "timing_label_schema": TIMING_LABEL_SCHEMA,
    }
    for output_name, aliases in _ALIASES.items():
        for alias in aliases:
            if alias in values and values[alias].strip():
                try:
                    parsed = _number(values[alias])
                except ValueError:
                    continue
                if output_name.startswith("interval_") and parsed <= 0:
                    continue
                label[output_name] = parsed
                break

    for output_name, aliases in _POST_LOGIC_ALIASES.items():
        for alias in aliases:
            if alias not in post_logic or not post_logic[alias].strip():
                continue
            try:
                parsed = _number(post_logic[alias])
            except ValueError:
                continue
            if output_name.startswith("interval_") and parsed <= 0:
                continue
            label[output_name] = parsed
            break

    label.setdefault("uram", 0.0)

    # Retain non-target diagnostics under unambiguous names for future audit.
    # These must never populate canonical cycles_* or interval_* training keys.
    runs = []
    for expression in (".//timing/simulation/run", ".//timing/evaluation/run"):
        for node in root.findall(expression):
            if node.text:
                try:
                    runs.append(_number(node.text))
                except ValueError:
                    pass
    if runs:
        label["rtl_simulation_cycles_min"] = min(runs)
        label["rtl_simulation_cycles_max"] = max(runs)
        label["rtl_simulation_cycles_mean"] = sum(runs) / len(runs)
        label["rtl_simulation_runs"] = len(runs)
        # Bambu's Verilator/XSim backend reports cycle counts under
        # ``timing/simulation``; the post-flow evaluation report does not
        # repeat them.  Promote them only when no post-logic cycle targets
        # exist, and retain the provenance explicitly.
        label.setdefault("cycles_min", min(runs))
        label.setdefault("cycles_max", max(runs))
        label["cycles_label_source"] = "rtl_simulation"

    hls_iis = []
    for node in root.iter():
        value = node.attrib.get("function_ii") or node.attrib.get("FUNCTION_II")
        if not value:
            continue
        try:
            parsed = _number(value)
        except ValueError:
            continue
        if parsed > 0:
            hls_iis.append(parsed)
    if hls_iis:
        label["hls_schedule_ii_min"] = min(hls_iis)
        label["hls_schedule_ii_max"] = max(hls_iis)
    label["timing_target_source"] = "post_logic_evaluation"

    target = root.find(".//target")
    if target is not None:
        if target.get("period"):
            label["target_clock"] = _number(target.get("period"))
        model = target.get("model")
        if model:
            label["target_part"] = model
    version = root.get("version") or root.get("bambu_version")
    if version:
        label["bambu_version"] = version

    required = ("lut", "ff", "dsp", "bram", "cycles_max", "cycles_min")
    missing = [name for name in required if name not in label]
    if missing:
        raise RuntimeError(
            f"Bambu report lacks required label fields {missing}: {report_path}. "
            f"Available post-logic keys: {sorted(post_logic)[:80]}"
        )
    label["bambu_report"] = str(report_path.resolve())
    for key in ("DEVICE", "DEVICE_NAME", "TARGET_DEVICE"):
        if key in values:
            label["target_part"] = values[key]
            break
    return label


def _resolve_bambu(binary: str, cfg: Config) -> Path:
    resolved = shutil.which(binary) if "/" not in binary else binary
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError(f"Bambu executable not found: {binary}")
    appimage = Path(resolved).resolve()
    if not cfg.bambu_use_extracted_binary or not appimage.name.lower().endswith(".appimage"):
        return appimage

    root = (
        Path(cfg.bambu_extracted_root).expanduser().resolve()
        if cfg.bambu_extracted_root
        else cfg.cache_dir / "bambu-appimage" / appimage.stem / "squashfs-root"
    )
    direct = root / "usr" / "bin" / "bambu"
    if not direct.is_file():
        root.parent.mkdir(parents=True, exist_ok=True)
        extracted = root.parent / "squashfs-root"
        if extracted.exists():
            raise RuntimeError(
                f"Incomplete Bambu AppImage extraction at {extracted}; "
                "remove that specific directory and retry"
            )
        result = subprocess.run(
            [str(appimage), "--appimage-extract"],
            cwd=root.parent,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=cfg.bambu_synthesis_timeout_seconds,
            check=False,
        )
        if result.returncode or not direct.is_file():
            detail = result.stderr.strip()[-500:]
            raise RuntimeError(
                f"Could not extract Bambu AppImage to {root.parent}: {detail}"
            )
    return direct.resolve()


def _tool_version(executable: Path, environment: dict[str, str]) -> str | None:
    """Return a bounded version string without making discovery fatal."""
    try:
        result = subprocess.run(
            [str(executable), "--version"],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    output = result.stdout.strip()
    return output[:2000] if output else None


def run_bambu_synthesis(
    project_dir: Path,
    work_dir: Path,
    cfg: Config,
    *,
    force: bool = False,
    top_name: str = "myproject",
) -> tuple[Path, dict]:
    """Run one isolated synthesis, retaining its report and complete log."""

    project_dir = project_dir.resolve()
    work_dir = work_dir.resolve()
    report = work_dir / "bambu_results.xml"
    label_path = work_dir / "labels.json"
    if not force and report.is_file() and label_path.is_file():
        cached = json.loads(label_path.read_text())
        if cached.get("timing_label_schema") == TIMING_LABEL_SCHEMA:
            return report, cached
    if not force and report.is_file():
        label = parse_bambu_results(report)
        label_path.write_text(json.dumps(label, indent=2) + "\n")
        return report, label

    source = project_dir / "firmware" / f"{top_name}.cpp"
    ac_types = project_dir / "firmware" / "ac_types"
    if not source.is_file() or not ac_types.is_dir():
        raise FileNotFoundError(f"Incomplete generated Bambu project: {project_dir}")
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = work_dir / "panda-temp"
    synthesis_dir = work_dir / "synthesis"
    log_path = work_dir / "bambu.log"
    if force:
        report.unlink(missing_ok=True)
        label_path.unlink(missing_ok=True)
        for stale in (temp_dir, synthesis_dir, work_dir / "HLS_output"):
            shutil.rmtree(stale, ignore_errors=True)
    bambu = _resolve_bambu(cfg.bambu_binary, cfg)
    command = [
        str(bambu), str(source), f"--top-fname={top_name}",
        f"-I{ac_types}", *cfg.bambu_synthesis_args,
        f"--output-temporary-directory={temp_dir}",
        f"--output-directory={synthesis_dir}",
    ]
    recovery_path = project_dir / "recovery.json"
    recovery = json.loads(recovery_path.read_text()) if recovery_path.is_file() else {}
    if cfg.bambu_run_rtl_simulation:
        testbench = project_dir / f"{top_name}_test.cpp"
        if not testbench.is_file():
            raise FileNotFoundError(f"Generated Bambu testbench not found: {testbench}")
        command.extend([f"--generate-tb={testbench}", "--simulate", "-DRTL_SIM"])
    if cfg.bambu_run_evaluation:
        device = cfg.bambu_device_name or recovery.get("bambu_device_name") or recovery.get("part")
        device = BAMBU_DEVICE_ALIASES.get(device, device)
        clock = (
            cfg.bambu_clock_period
            if cfg.bambu_clock_period is not None
            else recovery.get("clock_period")
        )
        if not device or clock is None:
            raise RuntimeError(
                "Bambu evaluation requires a device and clock period; set "
                "bambu_device_name/bambu_clock_period or preserve Part/ClockPeriod "
                "in the source hls4ml config"
            )
        command.extend(["--evaluation", f"--device-name={device}", f"--clock-period={clock}"])
    if cfg.bambu_simulator:
        command.append(f"--simulator={cfg.bambu_simulator}")
    environment = os.environ.copy()
    if bambu.parent.parent.name == "usr":
        bambu_root = bambu.parent.parent
        environment["BAMBU_HLS"] = str(bambu_root)
        bundled_compiler = bambu_root / "compilers" / "clang-16" / "bin"
        environment["PATH"] = os.pathsep.join(
            path for path in (
                str(bundled_compiler),
                str(bambu_root / "bin"),
                environment.get("PATH", ""),
            ) if path
        )
        environment.setdefault("TMPDIR", str(work_dir))
        # PandA's generated flow script searches for
        # ``*/Vivado/*/settings64.sh``.  Xilinx's current Linux layout puts
        # that file one level higher (``.../Vivado/settings64.sh``), so expose
        # a non-invasive compatibility link in the per-project work tree.
        backend_roots = []
        for settings in Path("/opt/Xilinx").glob("*/Vivado/settings64.sh"):
            version = settings.parents[1].name
            compat = work_dir / "backend-tools" / "Vivado" / version / "settings64.sh"
            compat.parent.mkdir(parents=True, exist_ok=True)
            if not compat.exists():
                compat.symlink_to(settings)
            backend_roots.append(str(compat.parents[2]))
        environment["BAMBU_HLS_BACKEND_PATH"] = os.pathsep.join((*backend_roots, *(
            path for path in (
            "/opt/mentor",
            "/opt/synopsys/vcs",
            "/opt/altera",
            "/opt/intelFPGA",
            "/opt/diamond",
            "/usr/local/diamond",
            "/opt/NanoXplore",
            "/opt/altera",
            "/opt/intelFPGA",
            "/opt/Xilinx/Vivado",
            "/opt/Xilinx/Vitis",
            environment["PATH"],
            ) if path
        )))

    metadata_path = work_dir / "reproducibility.json"
    recovery = json.loads(recovery_path.read_text()) if recovery_path.is_file() else {}
    metadata = {
        "schema": "bambu_synthesis_reproducibility_v1",
        "created_at_unix": time.time(),
        "project_dir": str(project_dir),
        "source": str(source),
        "command": command,
        "bambu_binary_requested": cfg.bambu_binary,
        "bambu_binary_resolved": str(bambu),
        "bambu_version": _tool_version(bambu, environment),
        "simulator": cfg.bambu_simulator or None,
        "device_name": recovery.get("bambu_device_name") or recovery.get("part"),
        "clock_period": cfg.bambu_clock_period if cfg.bambu_clock_period is not None else recovery.get("clock_period"),
        "synthesis_args": list(cfg.bambu_synthesis_args),
        "environment": {
            key: environment[key]
            for key in ("BAMBU_HLS", "BAMBU_HLS_BACKEND_PATH", "PATH", "LD_LIBRARY_PATH")
            if key in environment
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    with log_path.open("w") as log:
        log.write("command: " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=work_dir,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=cfg.bambu_synthesis_timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(
                f"Bambu synthesis timed out after "
                f"{cfg.bambu_synthesis_timeout_seconds}s; see {log_path}"
            ) from exc
    if return_code:
        raise RuntimeError(
            f"Bambu synthesis exited with status {return_code}; see {log_path}"
        )
    if not report.is_file():
        candidates = list(work_dir.rglob("bambu_results.xml"))
        if len(candidates) == 1:
            shutil.copy2(candidates[0], report)
        else:
            raise RuntimeError(f"Bambu produced no unambiguous results XML under {work_dir}")

    label = parse_bambu_results(report)
    label["bambu_binary"] = str(bambu)
    label["bambu_version"] = label.get("bambu_version") or metadata.get("bambu_version")
    label["bambu_command"] = command
    label["bambu_reproducibility"] = str(metadata_path)
    if recovery.get("part"):
        label["source_part"] = str(recovery["part"])
    label_path.write_text(json.dumps(label, indent=2) + "\n")
    if cfg.bambu_delete_intermediate_synthesis:
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(synthesis_dir, ignore_errors=True)
        shutil.rmtree(work_dir / "HLS_output", ignore_errors=True)
    return report, label
