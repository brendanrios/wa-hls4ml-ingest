#!/usr/bin/env python3
"""
cli.py
------
Command-line interface for wa-hls4ml dataset ingestion.

Commands:
  fetch     — download, compile, and graph one or more archives
  bambu-fetch — recover Bambu projects, graph, synthesize, and label them
  purge     — delete local files to free space
  manifest  — generate a frozen training manifest from READY projects
  status    — print registry summary
  retry     — reprocess FAILED projects

Usage examples:
  python -m wa_hls4ml_ingest fetch --type 2layer --archives 1-5
  python -m wa_hls4ml_ingest fetch --type conv1d --archives 1,3,7
  python -m wa_hls4ml_ingest purge --type 2layer --archives 1-5 --level cache
  python -m wa_hls4ml_ingest manifest --output data/manifests/v1.json
  python -m wa_hls4ml_ingest status
  python -m wa_hls4ml_ingest retry --type 2layer
"""

import argparse
import json
import sys
from pathlib import Path

from ..pipeline.config import Config
from ..pipeline.registry import Registry, KERNEL_TYPES, RegistryCorruptedError
from ..pipeline.processor import process_archive
from ..pipeline.purge import purge_archive, purge_cache_dir
from ..pipeline.manifest import generate_manifest, manifest_info, load_manifest
from ..pipeline.labels import LabelStore
from ..pipeline.force import ForceOptions
from ..pipeline.reconstruct import reconstruct_registry
from ..pipeline.bambu_processor import (
    BambuForce,
    discover_vitis_archives,
    process_bambu_archive,
    process_bambu_source_archive,
    validate_bambu_environment,
)


# ---------------------------------------------------------------------------
# Argument parsing helpers
# ---------------------------------------------------------------------------

def parse_archives(s: str) -> list[int]:
    """
    Parse archive spec into a list of ints.
    Supports:
        "1"        → [1]
        "1,3,7"    → [1, 3, 7]
        "1-10"     → [1, 2, ..., 10]
        "1-5,8,10" → [1, 2, 3, 4, 5, 8, 10]
    """
    result = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            result.extend(range(int(lo), int(hi) + 1))
        else:
            result.append(int(part))
    return sorted(set(result))


def parse_types(values: str | list[str]) -> list[str]:
    """Normalize one or more kernel type values; ``all`` selects every type."""
    raw_values = [values] if isinstance(values, str) else values
    types = [
        part.strip()
        for value in raw_values
        for part in value.split(",")
        if part.strip()
    ]
    if "all" in types:
        return list(KERNEL_TYPES)
    unknown = sorted(set(types) - set(KERNEL_TYPES))
    if unknown:
        raise ValueError(f"Unknown kernel type(s): {', '.join(unknown)}")
    return list(dict.fromkeys(types))


def discover_archives(type_: str, cfg: Config, registry: Registry, stage: str) -> list[int]:
    """Discover archive numbers from the artifact consumed by ``stage``."""
    if stage == "graph":
        root = cfg.ll_dir / type_
        pattern = "*.ll"
    elif stage == "label":
        root = cfg.graphs_dir / type_
        pattern = "*.json"
    else:
        return sorted({rec["n"] for rec in registry.list_archives(type_=type_)})

    archives = []
    for path in sorted(root.glob("archive_*")):
        if path.is_dir() and next(path.glob(pattern), None) is not None:
            try:
                archives.append(int(path.name.removeprefix("archive_")))
            except ValueError:
                continue
    return archives


def resolve_archives(
    spec: str,
    type_: str,
    cfg: Config,
    registry: Registry,
    stage: str,
) -> list[int]:
    if spec.lower() != "all":
        return parse_archives(spec)
    archives = discover_archives(type_, cfg, registry, stage)
    if not archives:
        raise FileNotFoundError(
            f"No {stage} artifacts found for kernel type {type_}"
        )
    return archives


LABEL_PATH_KEYWORDS = {
    "2layer": ("2layer",),
    "3layer": ("3layer",),
    "conv1d": ("conv1d",),
    "conv2d": ("conv2d",),
    "dense_latency": ("dense_latency", "latency"),
    "dense_resource": ("dense_resource", "resource"),
    "exemplar": ("exemplar",),
    "rule4ml": ("rule4ml", "2_20"),
}


def find_label_jsons(inputs: list[str], type_: str) -> list[str]:
    """Find only one kernel type's label JSONs under files/directories."""
    paths: set[Path] = set()
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            keywords = LABEL_PATH_KEYWORDS[type_]
            paths.update(
                candidate
                for candidate in path.rglob("*.json")
                if any(
                    keyword in candidate.relative_to(path).as_posix().lower()
                    for keyword in keywords
                )
            )
        elif path.is_file() and path.suffix.lower() == ".json":
            paths.add(path)
        else:
            raise FileNotFoundError(
                f"Label path is not a JSON file or directory: {path}"
            )
    return [str(path) for path in sorted(paths)]


# ---------------------------------------------------------------------------
# Command implementations
# ---------------------------------------------------------------------------

def cmd_fetch(args, cfg: Config, registry: Registry):
    types = parse_types(args.type)

    force = ForceOptions.from_cli(
        force_all=args.force,
        force_download=args.force_download,
        force_extract_inner=args.force_extract_inner,
        force_recompile=args.force_recompile,
        force_regraph=args.force_regraph,
        force_relabel=args.force_relabel,
    )
    archives_by_type = {
        type_: resolve_archives(
            args.archives, type_, cfg, registry, force.start_stage
        )
        for type_ in types
    }
    print(
        "Selected archives: "
        + "; ".join(
            f"{type_}={','.join(map(str, archives_by_type[type_]))}"
            for type_ in types
        )
    )

    total_summary = {"total": 0, "ready": 0, "failed": 0, "skipped": 0}

    for type_ in types:
        label_store = None
        if args.labels:
            label_paths = find_label_jsons(args.labels, type_)
            if not label_paths:
                raise FileNotFoundError(
                    f"No label JSON files found for {type_} under: {args.labels}"
                )
            print(
                f"Loading {type_} labels from {len(label_paths)} JSON file(s)..."
            )
            label_store = LabelStore.from_json(label_paths)
            print(f"  Loaded {len(label_store)} {type_} label entries")

        for n in archives_by_type[type_]:
            summary = process_archive(
                type_=type_,
                n=n,
                cfg=cfg,
                registry=registry,
                label_store=label_store,
                force=force,
            )
            for k in total_summary:
                total_summary[k] += summary.get(k, 0)
        del label_store

    print(f"\n{'='*60}")
    print(f"FETCH COMPLETE: {total_summary}")
    print(f"{'='*60}")


def cmd_bambu_fetch(args, source_cfg: Config, output_cfg: Config, registry: Registry):
    """Build the independent Bambu dataset from retained Vitis snapshots."""

    validate_bambu_environment(output_cfg)
    types = parse_types(args.type)
    if args.force:
        force = BambuForce.all()
    elif args.force_reconstruct:
        force = BambuForce.all()
    elif args.force_recompile:
        force = BambuForce(compile=True, graph=True, synthesis=True)
    else:
        force = BambuForce(
            graph=args.force_regraph,
            synthesis=args.force_resynthesis,
        )

    totals = {"total": 0, "ready": 0, "failed": 0, "skipped": 0}
    for type_ in types:
        archives = (
            discover_vitis_archives(type_, source_cfg)
            if args.archives.lower() == "all"
            else parse_archives(args.archives)
        )
        if not archives:
            raise FileNotFoundError(
                f"No retained Vitis source archives found for {type_}"
            )
        print(f"Selected Bambu source archives: {type_}={','.join(map(str, archives))}")
        for n in archives:
            print(f"\nProcessing Bambu archive: {type_}/archive_{n}")
            summary = process_bambu_archive(
                type_, n, source_cfg, output_cfg, registry, force
            )
            for key in totals:
                totals[key] += summary[key]
    print(f"\nBAMBU FETCH COMPLETE: {totals}")


def cmd_bambu_regenerate(args, source_cfg: Config, output_cfg: Config):
    """Download retained sources, regenerate Bambu projects, and synthesize."""
    validate_bambu_environment(output_cfg, require_programl=False)
    types = parse_types(args.type)
    totals = {"total": 0, "ready": 0, "failed": 0, "skipped": 0}
    for type_ in types:
        archives = parse_archives(args.archives)
        for n in archives:
            print(f"\nRegenerating Bambu dataset: {type_}/archive_{n}")
            summary = process_bambu_source_archive(
                type_, n, source_cfg, output_cfg, Registry(output_cfg.registry_path),
                force_reconstruct=args.force_reconstruct,
                force_synthesis=args.force_resynthesis,
            )
            for key in totals:
                totals[key] += summary[key]
    print(f"\nBAMBU REGENERATION COMPLETE: {totals}")


def cmd_purge(args, cfg: Config, registry: Registry):
    types = parse_types(args.type)

    if args.all_cache:
        purge_cache_dir(cfg)
        return

    archives = parse_archives(args.archives)
    for type_ in types:
        for n in archives:
            print(f"\nPurging {type_}/archive_{n} (level={args.level})")
            purge_archive(type_, n, cfg, registry, level=args.level)


def cmd_manifest(args, cfg: Config, registry: Registry):
    types = parse_types(args.types) if args.types else None
    min_arc = args.min_archive
    max_arc = args.max_archive

    output = Path(args.output)
    generate_manifest(
        registry=registry,
        output_path=output,
        types=types,
        min_archive=min_arc,
        max_archive=max_arc,
        require_labels=not args.no_labels,
    )


def cmd_status(args, cfg: Config, registry: Registry):
    summary = registry.summary()
    print("\n=== Registry Summary ===")
    print(f"Total archives : {summary['total_archives']}")
    print(f"Total projects : {summary['total_projects']}")
    print("\nArchive statuses:")
    for status, count in sorted(summary["archives"].items()):
        print(f"  {status:<15} {count}")
    print("\nProject statuses:")
    for status, count in sorted(summary["projects"].items()):
        print(f"  {status:<15} {count}")

    if args.list_manifests:
        manifests_dir = cfg.manifests_dir
        if manifests_dir.exists():
            print("\nManifests:")
            for mf in sorted(manifests_dir.glob("*.json")):
                info = manifest_info(str(mf))
                print(f"  {mf.name}  ({info['total_samples']} samples, "
                      f"filters={info['filters']})")


def cmd_reconstruct(args, cfg: Config):
    """Rebuild registry.json by scanning the data directory.

    Does not require an existing (or readable) registry.
    """
    output = Path(args.output) if args.output else cfg.registry_path
    reconstruct_registry(
        cfg=cfg,
        output_path=output,
        backup=not args.no_backup,
        dry_run=args.dry_run,
        probe_tarballs=args.probe_tarballs,
        extract_labels=not args.fast_labels,
        workers=args.workers,
        verbose=True,
    )


def cmd_retry(args, cfg: Config, registry: Registry):
    """Re-process all FAILED projects (optionally filtered by type)."""
    types = set(parse_types(args.type))
    failed = [
        project
        for project in registry.list_projects(status="FAILED")
        if project["type"] in types
    ]

    if not failed:
        print("No FAILED projects found.")
        return

    print(f"Found {len(failed)} FAILED projects. Retrying...")

    # Group by archive
    by_archive: dict[tuple, list] = {}
    for p in failed:
        key = (p["type"], p["n"])
        by_archive.setdefault(key, []).append(p)

    for (type_, n), projects in by_archive.items():
        print(f"\nRetrying {len(projects)} projects in {type_}/archive_{n}")
        # Reset status to PENDING so processor will retry
        for p in projects:
            registry.update_project(type_, n, p["name"], status="PENDING", error=None)
        process_archive(type_=type_, n=n, cfg=cfg, registry=registry)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        prog="wa-hls4ml-ingest",
        description="wa-hls4ml dataset ingestion and registry manager",
    )
    parser.add_argument(
        "--config", default="config.json",
        help="Path to config.json (default: config.json)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # --- fetch ---
    p_fetch = subparsers.add_parser("fetch", help="Download and process archives")
    p_fetch.add_argument(
        "--type",
        required=True,
        nargs="+",
        choices=[*KERNEL_TYPES, "all"],
        help="One or more kernel types, or 'all'",
    )
    p_fetch.add_argument("--archives", required=True,
                         help="Archive numbers: '1', '1-10', '1,3,5', or 'all'")
    p_fetch.add_argument("--labels",
                         nargs="+",          # one or more values
                         default=None,
                         help="Label JSON file(s) or directories to scan recursively")
    p_fetch.add_argument("--label-name-col", default="project_name",
                         help="Column in CSV that holds the project name")
    force_group = p_fetch.add_argument_group(
        "force options",
        "Start at the selected forced stage and rebuild every downstream stage.",
    )
    force_group.add_argument(
        "--force",
        action="store_true",
        help="Force all stages (equivalent to all --force-* flags below)",
    )
    force_group.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download the outer archive tarball",
    )
    force_group.add_argument(
        "--force-extract-inner",
        action="store_true",
        help="Re-extract inner project archives",
    )
    force_group.add_argument(
        "--force-recompile",
        action="store_true",
        help="Re-compile projects to LLVM IR",
    )
    force_group.add_argument(
        "--force-regraph",
        action="store_true",
        help="Re-build graphs from retained .ll and .pragmas.log files",
    )
    force_group.add_argument(
        "--force-relabel",
        action="store_true",
        help="Re-attach synthesis labels to existing graphs",
    )

    # --- bambu-fetch ---
    p_bambu = subparsers.add_parser(
        "bambu-fetch",
        help="Recover Bambu projects from retained Vitis projects and process them",
        description=(
            "Write recovered Bambu hls4ml projects under bambu_data_dir, emit "
            "LLVM/graphs with the Bambu frontend, run full Bambu synthesis, "
            "and attach report-derived labels. The Vitis data root is read-only."
        ),
    )
    p_bambu.add_argument(
        "--type", required=True, nargs="+", choices=[*KERNEL_TYPES, "all"]
    )
    p_bambu.add_argument(
        "--archives", required=True,
        help="Archive numbers: '1', '1-10', '1,3,5', or 'all' retained sources",
    )
    p_bambu.add_argument("--force", action="store_true", help="Rebuild every stage")
    p_bambu.add_argument(
        "--force-reconstruct", action="store_true",
        help="Rewrite projects and rebuild all downstream artifacts",
    )
    p_bambu.add_argument(
        "--force-recompile", action="store_true",
        help="Recompile LLVM and rebuild graphs and synthesis labels",
    )
    p_bambu.add_argument(
        "--force-regraph", action="store_true", help="Rebuild graph JSON"
    )
    p_bambu.add_argument(
        "--force-resynthesis", action="store_true",
        help="Rerun Bambu synthesis and replace labels",
    )

    p_regen = subparsers.add_parser(
        "bambu-regenerate",
        help="Download sources, regenerate Bambu projects, and synthesize (no LLVM/graphs)",
        description=(
            "Download and retain the compact wa-hls4ml project sources, translate "
            "them into Bambu projects, and run Bambu synthesis. This shortcut "
            "does not invoke Vitis LLVM, ProGraML, or graph generation."
        ),
    )
    p_regen.add_argument("--type", required=True, nargs="+", choices=[*KERNEL_TYPES, "all"])
    p_regen.add_argument("--archives", required=True, help="Archive numbers, e.g. 1 or 1-5")
    p_regen.add_argument("--force-reconstruct", action="store_true")
    p_regen.add_argument("--force-resynthesis", action="store_true")

    # --- purge ---
    p_purge = subparsers.add_parser("purge", help="Delete local files to free space")
    p_purge.add_argument(
        "--type",
        nargs="+",
        choices=[*KERNEL_TYPES, "all"],
        default=["all"],
        help="One or more kernel types, or 'all'",
    )
    p_purge.add_argument("--archives", default=None,
                         help="Archive numbers (required unless --all-cache)")
    p_purge.add_argument("--level", default="cache",
                         choices=["cache", "ll", "graphs"],
                         help="Purge level (default: cache)")
    p_purge.add_argument("--all-cache", action="store_true",
                         help="Wipe entire cache/ directory (graphs preserved)")

    # --- manifest ---
    p_manifest = subparsers.add_parser("manifest", help="Generate a training manifest")
    p_manifest.add_argument("--output", required=True,
                             help="Output path for the manifest JSON")
    p_manifest.add_argument("--types", default=None,
                             help="Comma-separated kernel types to include (default: all)")
    p_manifest.add_argument("--min-archive", type=int, default=None)
    p_manifest.add_argument("--max-archive", type=int, default=None)
    p_manifest.add_argument("--no-labels", action="store_true",
                             help="Include projects without labels")

    # --- status ---
    p_status = subparsers.add_parser("status", help="Show registry summary")
    p_status.add_argument("--list-manifests", action="store_true",
                           help="Also list available manifests")

    # --- retry ---
    p_retry = subparsers.add_parser("retry", help="Retry failed projects")
    p_retry.add_argument(
        "--type",
        nargs="+",
        choices=[*KERNEL_TYPES, "all"],
        default=["all"],
        help="One or more kernel types, or 'all'",
    )

    # --- init-config ---
    p_init = subparsers.add_parser("init-config",
                                    help="Write a default config.json to disk")
    p_init.add_argument("--output", default="config.json")

    # --- reconstruct-registry ---
    p_recon = subparsers.add_parser(
        "reconstruct-registry",
        help="Rebuild registry.json from the contents of the data directory",
        description=(
            "Walk the data directory and rebuild registry.json from scratch. "
            "Use this if the registry was corrupted by a crash or lost. "
            "The existing file (if any) is backed up before being overwritten."
        ),
    )
    p_recon.add_argument(
        "--output", default=None,
        help="Where to write the new registry (default: <data_dir>/registry.json)",
    )
    p_recon.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be reconstructed without writing anything",
    )
    p_recon.add_argument(
        "--no-backup", action="store_true",
        help="Skip backing up the existing registry.json before overwriting",
    )
    p_recon.add_argument(
        "--probe-tarballs", action="store_true",
        help=(
            "Open each inner .tar.gz to map kernel-named project directories "
            "back to UUID project names. Slow on large archives; disabled by "
            "default."
        ),
    )
    p_recon.add_argument(
        "--fast-labels", action="store_true",
        help=(
            "Skip parsing each graph JSON; only detect label presence via a "
            "tail scan. Much faster but the registry's 'label' field stays "
            "None for recovered projects (graphs themselves still carry the "
            "labels)."
        ),
    )
    p_recon.add_argument(
        "--workers", type=int, default=8,
        help="Number of threads for graph JSON scanning (default: 8)",
    )

    # -----------------------------------------------------------------------
    args = parser.parse_args()

    # Special case: init-config doesn't need a config to exist yet
    if args.command == "init-config":
        cfg = Config()
        cfg.to_file(args.output)
        print(f"Default config written to {args.output}")
        print("Edit it to set Vitis, ProGraML, and data paths.")
        return

    # Load config
    cfg_path = Path(args.config)
    if cfg_path.exists():
        cfg = Config.from_file(str(cfg_path))
    else:
        print(f"[INFO] No config.json found at {cfg_path}, using defaults.")
        cfg = Config()

    cfg.ensure_dirs()

    if args.command == "bambu-fetch":
        try:
            output_cfg = cfg.for_bambu()
            output_cfg.ensure_dirs()
            registry = Registry(output_cfg.registry_path)
        except (ValueError, RegistryCorruptedError) as exc:
            print(f"[ERROR] {exc}")
            sys.exit(1)
        cmd_bambu_fetch(args, cfg, output_cfg, registry)
        return

    if args.command == "bambu-regenerate":
        try:
            output_cfg = cfg.for_bambu()
            output_cfg.ensure_dirs()
        except ValueError as exc:
            print(f"[ERROR] {exc}")
            sys.exit(1)
        cmd_bambu_regenerate(args, cfg, output_cfg)
        return

    # reconstruct-registry runs without loading the existing (possibly
    # corrupted) registry.
    if args.command == "reconstruct-registry":
        cmd_reconstruct(args, cfg)
        return

    try:
        registry = Registry(cfg.registry_path)
    except RegistryCorruptedError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    dispatch = {
        "fetch": cmd_fetch,
        "purge": cmd_purge,
        "manifest": cmd_manifest,
        "status": cmd_status,
        "retry": cmd_retry,
    }
    dispatch[args.command](args, cfg, registry)


if __name__ == "__main__":
    main()
