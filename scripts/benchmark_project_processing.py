#!/usr/bin/env python3
"""Benchmark hls4ml project processing without changing pipeline state.

All compilation, graph, registry, and compact-source outputs are created under
a TemporaryDirectory and removed when the benchmark finishes. Existing retained
sources, LLVM files, graphs, and registry records are read-only inputs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

from wa_hls4ml_ingest.cli.cli import find_label_jsons
from hls_ir_graph.frontends import vitis as vitis_frontend
from hls_ir_graph.graph import pragma_values, pragmas
from wa_hls4ml_ingest.pipeline.compiler import compile_project_to_ll
from wa_hls4ml_ingest.pipeline.config import Config
from wa_hls4ml_ingest.pipeline.downloader import extract_inner_archive
from wa_hls4ml_ingest.pipeline.labels import LabelStore, attach_label_to_graph
from wa_hls4ml_ingest.pipeline.processor import _retain_project_source
from wa_hls4ml_ingest.pipeline.registry import Registry


TOP_LEVEL_STAGES = (
    "inner_extraction_total",
    "source_snapshot",
    "compile_total",
    "programl_llvm2graph",
    "programl_graph2json",
    "pragma_injection_total",
    "total",
)

DETAIL_STAGES = (
    "compile_preprocess",
    "compile_emit_llvm",
    "compile_collapse_initializers",
    "compile_strip_metadata",
    "pragma_read_dump",
    "graph_json_load",
    "pragma_remove_previous",
    "pragma_demangle_functions",
    "pragma_index_objects",
    "pragma_index_globals",
    "pragma_scan_source_loop_labels",
    "block_parse_llvm",
    "block_add_nodes_edges",
    "pragma_scan_carriers",
    "pragma_match_functions",
    "pragma_match_variables",
    "pragma_add_nodes_edges",
    "numeric_probe_compile",
    "numeric_resolution_total",
    "graph_json_dump",
    "label_attachment_total",
    "pragma_injection_unattributed",
)


def _timed(
    name: str,
    function: Callable,
    timings: dict[str, float],
    calls: dict[str, int],
):
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            timings[name] = timings.get(name, 0.0) + time.perf_counter() - started
            calls[name] = calls.get(name, 0) + 1

    return wrapper


def _candidate_projects(cfg: Config, type_: str, archive: int) -> list[Path]:
    source_dir = cfg.source_archive_dir_for(type_, archive)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"No retained source archive found: {source_dir}")
    projects = [
        path
        for path in source_dir.iterdir()
        if path.is_dir()
        and (path / "firmware").is_dir()
        and (path / "hls4ml_config.yml").is_file()
    ]
    if not projects:
        raise FileNotFoundError(f"No valid retained projects found: {source_dir}")
    return projects


def _candidate_inner_archives(cfg: Config, type_: str, archive: int) -> list[Path]:
    extract_dir = cfg.extract_path_for(type_, archive)
    archives = sorted(extract_dir.glob("*.tar.gz"))
    if not archives:
        raise FileNotFoundError(
            f"No inner project archives found in extracted archive: {extract_dir}"
        )
    return archives


def _project_name(path: Path) -> str:
    return path.name.removesuffix(".tar.gz")


def _selection_size(cfg: Config, type_: str, archive: int, project: Path) -> int:
    ll_path = cfg.ll_path_for(type_, archive, _project_name(project))
    if ll_path.is_file():
        return ll_path.stat().st_size
    if project.is_file():
        return project.stat().st_size
    return sum(path.stat().st_size for path in project.rglob("*") if path.is_file())


def _even_sample(projects: list[Path], count: int) -> list[Path]:
    if count >= len(projects):
        return projects
    if count == 1:
        return [projects[len(projects) // 2]]
    indices = {
        round(index * (len(projects) - 1) / (count - 1))
        for index in range(count)
    }
    return [projects[index] for index in sorted(indices)]


def _select_projects(
    cfg: Config,
    type_: str,
    archive: int,
    names: list[str] | None,
    samples: int,
    eligible_names: set[str],
    from_inner_archives: bool = False,
) -> list[Path]:
    all_candidates = (
        _candidate_inner_archives(cfg, type_, archive)
        if from_inner_archives
        else _candidate_projects(cfg, type_, archive)
    )
    all_by_name = {_project_name(path): path for path in all_candidates}
    if names:
        missing = sorted(set(names) - set(all_by_name))
        if missing:
            raise FileNotFoundError(
                "Retained project(s) not found: " + ", ".join(missing)
            )
        unlabelled = sorted(set(names) - eligible_names)
        if unlabelled:
            raise ValueError(
                "Benchmark projects must have valid synthesis labels: "
                + ", ".join(unlabelled)
            )
        return [all_by_name[name] for name in names]

    candidates = [
        path for path in all_candidates if _project_name(path) in eligible_names
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No retained {type_}/archive_{archive} projects have valid labels"
        )

    candidates.sort(
        key=lambda path: _selection_size(cfg, type_, archive, path)
    )
    return _even_sample(candidates, samples)


def _registry_project_records(
    cfg: Config,
    type_: str,
    archive: int,
) -> dict[str, dict]:
    if not cfg.registry_path.is_file():
        return {}
    try:
        registry = json.loads(cfg.registry_path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        record["name"]: record
        for record in registry.get("projects", {}).values()
        if record.get("name")
        and record.get("type") == type_
        and record.get("n") == archive
    }


def _valid_label(label: object) -> bool:
    return isinstance(label, dict) and label.get("lut") not in (None, "")


def _eligible_project_labels(
    cfg: Config,
    type_: str,
    archive: int,
    label_inputs: list[str] | None,
    records: dict[str, dict],
) -> tuple[dict[str, dict], str]:
    using_default_directory = label_inputs is None
    registry_eligible = {
        name: record["label"]
        for name, record in records.items()
        if _valid_label(record.get("label"))
    }
    if label_inputs is None and registry_eligible:
        return registry_eligible, "registry.json"

    if label_inputs is None:
        default_labels = Path(cfg.data_dir) / "labels"
        if not default_labels.is_dir():
            raise FileNotFoundError(
                "No valid labels were retained in registry.json and no "
                f"default label directory exists at {default_labels}; "
                "provide --labels"
            )
        label_inputs = [str(default_labels)]

    if label_inputs:
        label_paths = find_label_jsons(label_inputs, type_)
        if not label_paths:
            raise FileNotFoundError(
                f"No label JSON files found for {type_} under: {label_inputs}"
            )
        store = LabelStore.from_json(label_paths)
        eligible = {
            name: store.get(name)
            for name in records
            if _valid_label(store.get(name))
        }
        # Include labelled retained projects absent from a stale registry.
        eligible.update({
            project.name: store.get(project.name)
            for project in _candidate_projects(cfg, type_, archive)
            if _valid_label(store.get(project.name))
        })
        source = (
            f"default label directory ({len(label_paths)} JSON files)"
            if using_default_directory
            else f"{len(label_paths)} label JSON file(s)"
        )
        return eligible, source

    raise FileNotFoundError("No valid synthesis labels found")


def _instrument(
    timings: dict[str, float],
    calls: dict[str, int],
) -> tuple[list[tuple[object, str, object]], object]:
    replacements: list[tuple[object, str, object]] = []
    targets = (
        (vitis_frontend, "collapse_static_initializers", "compile_collapse_initializers"),
        (vitis_frontend, "strip_nonsemantic_metadata", "compile_strip_metadata"),
        (pragmas, "read_vitis_pragma_dump", "pragma_read_dump"),
        (pragmas, "_load_graph_json", "graph_json_load"),
        (pragmas, "_dump_graph_json", "graph_json_dump"),
        (pragmas, "_remove_previous_injection", "pragma_remove_previous"),
        (pragmas, "_function_demangled", "pragma_demangle_functions"),
        (pragmas, "_object_index", "pragma_index_objects"),
        (pragmas, "_global_symbols", "pragma_index_globals"),
        (pragmas, "_source_loop_labels", "pragma_scan_source_loop_labels"),
        (pragmas, "_llvm_blocks", "block_parse_llvm"),
        (pragmas, "_add_block_nodes", "block_add_nodes_edges"),
        (pragmas, "_carrier", "pragma_scan_carriers"),
        (pragmas, "_function_ids", "pragma_match_functions"),
        (pragmas, "_variable_anchor_groups", "pragma_match_variables"),
        (pragmas, "_add_pragma_node", "pragma_add_nodes_edges"),
        (pragma_values, "_compile_requests", "numeric_probe_compile"),
        (pragma_values, "resolve_numeric_arguments", "numeric_resolution_total"),
    )
    for module, name, timing_name in targets:
        # Internal helpers evolve with the pragma implementation. Missing
        # optional hooks should not prevent the benchmark from running.
        original = getattr(module, name, None)
        if original is None:
            continue
        replacements.append((module, name, original))
        setattr(module, name, _timed(timing_name, original, timings, calls))

    original_run = vitis_frontend.run_command

    def timed_compiler_run(cmd, *, stage, cwd, env=None, timeout):
        started = time.perf_counter()
        try:
            return original_run(
                cmd, stage=stage, cwd=cwd, env=env, timeout=timeout
            )
        finally:
            key = (
                "compile_preprocess"
                if "preprocessing" in stage
                else "compile_emit_llvm"
            )
            timings[key] = timings.get(key, 0.0) + time.perf_counter() - started

    vitis_frontend.run_command = timed_compiler_run
    return replacements, original_run


def _restore_instrumentation(
    replacements: list[tuple[object, str, object]],
    original_run,
) -> None:
    vitis_frontend.run_command = original_run
    for module, name, original in replacements:
        setattr(module, name, original)


def _injection_unattributed(timings: dict[str, float]) -> float:
    # Inclusive totals are represented only by their outermost phase here:
    # block_add includes block_parse; numeric_resolution includes probe compile.
    accounted = (
        "pragma_read_dump",
        "graph_json_load",
        "pragma_remove_previous",
        "pragma_demangle_functions",
        "pragma_index_objects",
        "pragma_index_globals",
        "pragma_scan_source_loop_labels",
        "block_add_nodes_edges",
        "pragma_scan_carriers",
        "pragma_match_functions",
        "pragma_match_variables",
        "pragma_add_nodes_edges",
        "numeric_resolution_total",
        "graph_json_dump",
    )
    return max(
        0.0,
        timings.get("pragma_injection_total", 0.0)
        - sum(timings.get(name, 0.0) for name in accounted),
    )


def benchmark_project(
    source_cfg: Config,
    type_: str,
    archive: int,
    source: Path,
    kernel_name: str,
    label: dict,
    merge_label: bool = True,
) -> dict:
    project_name = _project_name(source)
    timings: dict[str, float] = {}
    calls: dict[str, int] = {}
    replacements, original_run = _instrument(timings, calls)

    try:
        with tempfile.TemporaryDirectory(prefix="wa-hls4ml-ingest-benchmark-") as temp:
            cfg_values = {
                name: getattr(source_cfg, name)
                for name in source_cfg.__dataclass_fields__
            }
            cfg_values["data_dir"] = temp
            cfg_values["delete_source_after_compile"] = False
            cfg = Config(**cfg_values)
            cfg.ensure_dirs()
            registry = Registry(cfg.registry_path)
            registry.register_archive(type_, archive)
            registry.register_project(type_, archive, project_name)

            total_started = time.perf_counter()
            project_input = source
            if source.is_file():
                started = time.perf_counter()
                project_input = extract_inner_archive(
                    source,
                    Path(temp) / "full-extracted" / "projects",
                    force=True,
                )
                timings["inner_extraction_total"] = time.perf_counter() - started

            started = time.perf_counter()
            retained = _retain_project_source(
                type_, archive, project_name, project_input, cfg
            )
            timings["source_snapshot"] = time.perf_counter() - started

            started = time.perf_counter()
            ll_path = compile_project_to_ll(
                type_,
                archive,
                project_name,
                retained,
                cfg,
                registry,
                force=True,
            )
            timings["compile_total"] = time.perf_counter() - started

            graph_path = (
                cfg.graphs_path_for(type_, archive) / f"{project_name}.json"
            )
            graph_path.parent.mkdir(parents=True, exist_ok=True)

            started = time.perf_counter()
            llvm_graph = subprocess.run(
                [cfg.programl_binary, "--stdout_fmt=pb", str(ll_path)],
                capture_output=True,
                timeout=300,
                check=True,
            )
            timings["programl_llvm2graph"] = time.perf_counter() - started

            started = time.perf_counter()
            json_graph = subprocess.run(
                [cfg.programl_to_json_binary, "--stdin_fmt=pb"],
                input=llvm_graph.stdout,
                capture_output=True,
                timeout=300,
                check=True,
            )
            timings["programl_graph2json"] = time.perf_counter() - started
            graph_path.write_bytes(json_graph.stdout)

            started = time.perf_counter()
            pragma_stats = pragmas.inject_vitis_pragmas(
                graph_path,
                cfg.pragma_dump_path_for(type_, archive, project_name),
                llvm_path=ll_path,
                project_dir=retained,
                cfg=cfg.preprocessing_config(),
                label=label if merge_label else None,
            )
            timings["pragma_injection_total"] = time.perf_counter() - started
            if not merge_label:
                started = time.perf_counter()
                attach_label_to_graph(graph_path, label)
                timings["label_attachment_total"] = (
                    time.perf_counter() - started
                )
            timings["total"] = time.perf_counter() - total_started
            timings["pragma_injection_unattributed"] = _injection_unattributed(
                timings
            )

            final_graph = json.loads(graph_path.read_text())
            return {
                "project": project_name,
                "kernel": kernel_name,
                "ll_bytes": ll_path.stat().st_size,
                "raw_graph_bytes": len(json_graph.stdout),
                "final_graph_bytes": graph_path.stat().st_size,
                "nodes": len(final_graph.get("nodes", [])),
                "links": len(final_graph.get("links", [])),
                "pragma_stats": pragma_stats,
                "timings": {
                    key: round(value, 6) for key, value in timings.items()
                },
                "calls": calls,
            }
    finally:
        _restore_instrumentation(replacements, original_run)


def _mean(results: list[dict], stage: str) -> float:
    return statistics.mean(
        result["timings"].get(stage, 0.0) for result in results
    )


def _print_report(results: list[dict]) -> None:
    print("\nPer-project top-level timing (seconds)")
    print(
        f"{'project':8} {'nodes':>9} {'copy':>7} {'compile':>8} "
        f"{'llvm2g':>8} {'g2json':>8} {'pragmas':>8} {'total':>8}"
    )
    for result in sorted(results, key=lambda r: r['timings'].get('total', 0)):
        timing = result["timings"]
        print(
            f"{result['project'][:8]:8} {result['nodes']:9d} "
            f"{timing.get('source_snapshot', 0):7.2f} "
            f"{timing.get('compile_total', 0):8.2f} "
            f"{timing.get('programl_llvm2graph', 0):8.2f} "
            f"{timing.get('programl_graph2json', 0):8.2f} "
            f"{timing.get('pragma_injection_total', 0):8.2f} "
            f"{timing.get('total', 0):8.2f}"
        )

    def _stage_stats(stages):
        stats = []
        for stage in stages:
            values = [result["timings"].get(stage, 0.0) for result in results]
            stats.append((stage, statistics.mean(values), min(values), max(values)))
        return sorted(stats, key=lambda s: s[1], reverse=True)

    print("\nAggregate timing")
    print(f"{'stage':36} {'mean':>9} {'min':>9} {'max':>9}")
    for stage, mean_val, min_val, max_val in _stage_stats(TOP_LEVEL_STAGES):
        print(f"{stage:36} {mean_val:9.3f} {min_val:9.3f} {max_val:9.3f}")

    print()
    for stage, mean_val, min_val, max_val in _stage_stats(DETAIL_STAGES):
        print(f"{stage:36} {mean_val:9.3f} {min_val:9.3f} {max_val:9.3f}")

    print(
        "\nblock_parse_llvm is included in block_add_nodes_edges; "
        "numeric_probe_compile is included in numeric_resolution_total."
    )


def _run_benchmarks(
    cfg: Config,
    type_: str,
    archive: int,
    selected: list[Path],
    kernels: dict[str, str],
    labels: dict[str, dict],
    workers: int,
) -> tuple[list[dict], list[dict], float]:
    results: list[dict] = []
    failures: list[dict] = []
    batch_started = time.perf_counter()

    if workers == 1:
        work = [(None, source) for source in selected]
        for index, (_, source) in enumerate(work, 1):
            project_name = _project_name(source)
            print(
                f"[{index}/{len(selected)}] {project_name[:8]} "
                f"{kernels.get(project_name, '')}",
                flush=True,
            )
            started = time.perf_counter()
            try:
                result = benchmark_project(
                    cfg,
                    type_,
                    archive,
                    source,
                    kernels.get(project_name, ""),
                    labels[project_name],
                )
            except Exception as exc:
                failure = {
                    "project": project_name,
                    "kernel": kernels.get(project_name, ""),
                    "elapsed": round(time.perf_counter() - started, 6),
                    "error": " ".join(str(exc).split()),
                }
                failures.append(failure)
                print(
                    f"  FAILED after {failure['elapsed']:.2f}s: "
                    f"{failure['error']}"
                )
                continue
            results.append(result)
            print(
                f"  completed in {result['timings']['total']:.2f}s",
                flush=True,
            )
    else:
        completed = 0
        # Python 3.14 defaults to forkserver on POSIX, which adds an unnecessary
        # local control socket and can fail in restricted/containerized runs.
        # This benchmark starts from a single-threaded parent, so direct fork is
        # both safe here and closer to the lightweight worker launch we want.
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
        ) as pool:
            futures = {
                pool.submit(
                    benchmark_project,
                    cfg,
                    type_,
                    archive,
                    source,
                    kernels.get(_project_name(source), ""),
                    labels[_project_name(source)],
                ): source
                for source in selected
            }
            for future in as_completed(futures):
                source = futures[future]
                project_name = _project_name(source)
                completed += 1
                try:
                    result = future.result()
                except Exception as exc:
                    failure = {
                        "project": project_name,
                        "kernel": kernels.get(project_name, ""),
                        "elapsed": None,
                        "error": " ".join(str(exc).split()),
                    }
                    failures.append(failure)
                    print(
                        f"[{completed}/{len(selected)}] {project_name[:8]} "
                        f"FAILED: {failure['error']}",
                        flush=True,
                    )
                    continue
                results.append(result)
                print(
                    f"[{completed}/{len(selected)}] {project_name[:8]} "
                    f"completed in {result['timings']['total']:.2f}s",
                    flush=True,
                )

    return results, failures, time.perf_counter() - batch_started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument(
        "--data-dir",
        help="Override config data_dir (useful when running outside its usual cwd)",
    )
    parser.add_argument("--type", required=True)
    parser.add_argument("--archive", required=True, type=int)
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="Evenly sample this many projects after sorting by existing LLVM size",
    )
    parser.add_argument(
        "--projects",
        nargs="+",
        help="Exact project UUIDs/names to benchmark instead of sampling",
    )
    parser.add_argument(
        "--from-inner-archives",
        action="store_true",
        help=(
            "Benchmark from inner .tar.gz files already revealed by outer "
            "extraction; includes full inner extraction and compact retention"
        ),
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        help=(
            "Label JSON file(s) or directories, using the same discovery as fetch. "
            "Defaults to valid labels retained in registry.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON report path; no persistent output is written by default",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help=(
            "Parallel benchmark processes. Defaults to num_workers from config; "
            "use 1 for a sequential baseline"
        ),
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")

    cfg = Config.from_file(args.config)
    if args.data_dir:
        cfg.data_dir = args.data_dir
    workers = args.workers if args.workers is not None else cfg.num_workers
    if workers < 1:
        parser.error("--workers must be at least 1")
    records = _registry_project_records(cfg, args.type, args.archive)
    labels, label_source = _eligible_project_labels(
        cfg, args.type, args.archive, args.labels, records
    )
    selected = _select_projects(
        cfg,
        args.type,
        args.archive,
        args.projects,
        args.samples,
        set(labels),
        from_inner_archives=args.from_inner_archives,
    )
    kernels = {
        name: str(record.get("kernel_name") or "")
        for name, record in records.items()
    }
    print(
        f"Benchmarking {len(selected)} project(s) with {workers} worker(s); "
        f"input={'inner archives' if args.from_inner_archives else 'retained sources'}; "
        f"eligibility from {label_source}; all generated artifacts are temporary."
    )

    results, failures, batch_wall = _run_benchmarks(
        cfg,
        args.type,
        args.archive,
        selected,
        kernels,
        labels,
        workers,
    )

    if results:
        _print_report(results)
        throughput = len(results) * 60 / batch_wall
        effective_parallelism = (
            sum(result["timings"]["total"] for result in results) / batch_wall
        )
        print(
            f"\nBatch wall time: {batch_wall:.2f}s"
            f"\nThroughput: {throughput:.2f} successful projects/minute"
            f"\nEffective concurrency: {effective_parallelism:.2f}x"
        )
    else:
        print("\nNo project completed successfully.")
    if failures:
        print(f"\nFailures: {len(failures)}/{len(selected)}")
    if args.output:
        report = {
            "type": args.type,
            "archive": args.archive,
            "generated_at_unix": time.time(),
            "workers": workers,
            "batch_wall_seconds": batch_wall,
            "projects": results,
            "failures": failures,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
