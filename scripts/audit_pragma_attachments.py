#!/usr/bin/env python3
"""Audit Vitis pragma attachment quality without modifying graph artifacts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hls4ml_pipeline.pipeline.pragmas import read_vitis_pragma_dump  # noqa: E402


NODE_INSTRUCTION = 0
NODE_VARIABLE = 1
NODE_CONSTANT = 2
NODE_PRAGMA = 3

_CARRIER_DIRECTIVE_RE = re.compile(r'\[\s*"xlx_([A-Za-z0-9_]+)"')
_SSA_NAME_RE = re.compile(r"%([A-Za-z_$.-][\w$.-]*)")
_GLOBAL_NAME_RE = re.compile(r"@([A-Za-z_$.-][\w$.-]*)")
_VARIABLE_REASONS = {"named_target", "variable_identity"}
_CARRIER_REASONS = {
    "llvm.sideeffect",
    "llvm.sideeffect_fallback",
    "carrier_exact",
    "carrier_only",
}


def _full_text(node: dict) -> str:
    value = node.get("features", {}).get("full_text", [])
    return "\n".join(value) if isinstance(value, list) else str(value)


def _is_pragma_edge(link: dict) -> bool:
    """Accept both the current relation schema and legacy numeric flow JSON."""

    if link.get("relation") == "applies_to":
        return True
    return link.get("flow") == 3


def _demangle(names: list[str]) -> list[str]:
    binary = shutil.which("c++filt")
    if binary is None:
        raise FileNotFoundError("c++filt is required for exact function-name auditing")
    result = subprocess.run(
        [binary],
        input="\n".join(names),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.splitlines()


def _function_basename(demangled: str) -> str:
    """Return the declared function identifier from a demangled signature."""

    head = demangled.split("(", 1)[0].strip()
    head = head.split("<", 1)[0].strip()
    if not head:
        return ""
    return head.rsplit("::", 1)[-1].split()[-1]


def _record_key(
    path: str,
    line: int | str,
    directive: str,
    options: str,
) -> tuple[str, int, str, str]:
    return (path, int(line), directive, options)


def _source_line_matches(path: str, line: int, directive: str) -> bool:
    source = Path(path)
    if not source.is_file() or line < 1:
        return False
    lines = source.read_text(errors="replace").splitlines()
    if line > len(lines):
        return False
    text = lines[line - 1].lower()
    normalized_text = re.sub(r"[^a-z0-9]+", "", text)
    normalized_directive = re.sub(r"[^a-z0-9]+", "", directive)
    return "#pragma" in text and normalized_directive in normalized_text


def audit(ll_dir: Path, graph_dir: Path, example_limit: int = 12) -> dict:
    ll_paths = {path.stem: path for path in ll_dir.glob("*.ll")}
    dump_paths = {
        path.name.removesuffix(".pragmas.log"): path
        for path in ll_dir.glob("*.pragmas.log")
    }
    graph_paths = {path.stem: path for path in graph_dir.glob("*.json")}
    complete = sorted(set(ll_paths) & set(dump_paths) & set(graph_paths))

    carrier_directives: Counter[str] = Counter()
    for path in ll_paths.values():
        carrier_directives.update(
            directive.lower()
            for directive in _CARRIER_DIRECTIVE_RE.findall(
                path.read_text(errors="replace")
            )
        )

    dump_directives: Counter[str] = Counter()
    unmatched_directives: Counter[str] = Counter()
    injection_reasons: Counter[str] = Counter()
    injection_by_directive_reason: Counter[tuple[str, str]] = Counter()
    pragma_edges_by_reason: Counter[str] = Counter()
    anchor_types_by_reason: Counter[tuple[str, int]] = Counter()

    source_nodes = 0
    source_line_failures = 0
    record_lookup_failures = 0
    exact_function_matches = 0
    function_mismatch_nodes = 0
    substring_only_function_nodes = 0
    exact_function_matches_by_reason: Counter[str] = Counter()
    function_mismatches_by_reason: Counter[str] = Counter()
    substring_only_functions_by_reason: Counter[str] = Counter()
    suspicious_function_examples: list[dict] = []

    named_fanouts: list[int] = []
    named_without_variable_anchor = 0
    named_exact_variable_edges = 0
    named_alias_variable_edges = 0
    named_instruction_edges = 0
    named_constant_edges = 0
    suspicious_variable_examples: list[dict] = []

    carrier_nodes = 0
    carrier_directive_failures = 0
    carrier_without_exact_target_variable = 0
    carrier_target_examples: list[dict] = []

    total_dump_records = 0
    total_unmatched = 0
    total_pragma_nodes = 0

    for stem in complete:
        records = read_vitis_pragma_dump(dump_paths[stem])
        ir_text = ll_paths[stem].read_text(errors="replace")
        total_dump_records += len(records)
        dump_directives.update(record.directive for record in records)
        records_by_key: dict[tuple[str, int, str, str], list] = defaultdict(list)
        for record in records:
            records_by_key[
                _record_key(
                    record.path,
                    record.line,
                    record.directive,
                    record.options,
                )
            ].append(record)

        with graph_paths[stem].open() as handle:
            graph = json.load(handle)
        nodes = {int(node["id"]): node for node in graph.get("nodes", [])}
        functions = graph.get("graph", {}).get("function", [])
        function_names = [str(item.get("name", "")) for item in functions]
        demangled = _demangle(function_names)
        basenames = [_function_basename(name) for name in demangled]

        outgoing: dict[int, list[dict]] = defaultdict(list)
        for link in graph.get("links", []):
            if not _is_pragma_edge(link):
                continue
            source = int(link["source"])
            target = nodes.get(int(link["target"]))
            if target is not None:
                outgoing[source].append(target)

        variable_consumers: dict[int, list[dict]] = defaultdict(list)
        for link in graph.get("links", []):
            if link.get("relation") != "operand":
                continue
            source = nodes.get(int(link["source"]))
            target = nodes.get(int(link["target"]))
            if (
                source is not None
                and target is not None
                and int(source.get("type", -1)) == NODE_VARIABLE
                and int(target.get("type", -1)) == NODE_INSTRUCTION
            ):
                variable_consumers[int(source["id"])].append(target)

        unmatched = graph.get("pragma_injection", {}).get("unmatched_records", [])
        total_unmatched += len(unmatched)
        unmatched_directives.update(str(item.get("directive", "")) for item in unmatched)

        for node_id, node in nodes.items():
            if int(node.get("type", -1)) != NODE_PRAGMA:
                continue
            total_pragma_nodes += 1
            features = node.get("features", {})
            reason = str(features.get("anchor_reason", ["unknown"])[0])
            directive = str(features.get("directive", ["unknown"])[0])
            source_file = str(features.get("source_file", [""])[0])
            source_line = int(features.get("source_line", ["0"])[0])
            raw_options = str(features.get("raw_options", [""])[0])
            targets = tuple(
                item
                for item in str(features.get("target_names", [""])[0]).split(",")
                if item
            )
            anchors = outgoing.get(node_id, [])

            injection_reasons[reason] += 1
            injection_by_directive_reason[(directive, reason)] += 1
            pragma_edges_by_reason[reason] += len(anchors)
            for anchor in anchors:
                anchor_types_by_reason[(reason, int(anchor.get("type", -1)))] += 1

            record = None
            if source_file:
                source_nodes += 1
                if not _source_line_matches(source_file, source_line, directive):
                    source_line_failures += 1
                key = _record_key(source_file, source_line, directive, raw_options)
                candidates = records_by_key.get(key, [])
                if candidates:
                    record = candidates[0]
                else:
                    record_lookup_failures += 1

            anchor_function_ids = {
                int(anchor.get("function", -1))
                for anchor in anchors
                if int(anchor.get("function", -1)) >= 0
                # One LLVM global may occur in several functions. Its exact
                # @symbol identity, not an occurrence's function field, owns
                # that part of the attachment.
                and int(anchor.get("type", -1)) != NODE_CONSTANT
            }
            if record is not None:
                exact_ids = {
                    index
                    for index, basename in enumerate(basenames)
                    if basename == record.function
                }
                if anchor_function_ids and anchor_function_ids <= exact_ids:
                    exact_function_matches += 1
                    exact_function_matches_by_reason[reason] += 1
                elif anchor_function_ids:
                    function_mismatch_nodes += 1
                    function_mismatches_by_reason[reason] += 1
                    if not exact_ids:
                        substring_only_function_nodes += 1
                        substring_only_functions_by_reason[reason] += 1
                    if len(suspicious_function_examples) < example_limit:
                        suspicious_function_examples.append(
                            {
                                "graph": stem,
                                "source": f"{source_file}:{source_line}",
                                "reported_function": record.function,
                                "directive": directive,
                                "exact_candidates": [
                                    demangled[index] for index in sorted(exact_ids)
                                ],
                                "attached_functions": [
                                    demangled[index]
                                    for index in sorted(anchor_function_ids)
                                    if 0 <= index < len(demangled)
                                ],
                            }
                        )

            if reason in _VARIABLE_REASONS:
                named_fanouts.append(len(anchors))
                variable_anchors = [
                    anchor
                    for anchor in anchors
                    if int(anchor.get("type", -1)) == NODE_VARIABLE
                ]
                instruction_anchors = [
                    anchor
                    for anchor in anchors
                    if int(anchor.get("type", -1)) == NODE_INSTRUCTION
                ]
                constant_anchors = [
                    anchor
                    for anchor in anchors
                    if int(anchor.get("type", -1)) == NODE_CONSTANT
                ]
                named_instruction_edges += len(instruction_anchors)
                named_constant_edges += len(constant_anchors)
                if not variable_anchors and not constant_anchors:
                    named_without_variable_anchor += 1
                exact_edges = 0
                alias_edges = 0
                for anchor in variable_anchors:
                    names = _SSA_NAME_RE.findall(_full_text(anchor))
                    if any(target in names for target in targets):
                        exact_edges += 1
                    elif any(
                        name.startswith(f"{target}.")
                        for target in targets
                        for name in names
                    ):
                        alias_edges += 1
                named_exact_variable_edges += exact_edges
                named_alias_variable_edges += alias_edges
                if (
                    len(anchors) > 20 or not variable_anchors
                ) and len(suspicious_variable_examples) < example_limit:
                    suspicious_variable_examples.append(
                        {
                            "graph": stem,
                            "source": f"{source_file}:{source_line}",
                            "directive": directive,
                            "targets": list(targets),
                            "total_anchors": len(anchors),
                            "variable_anchors": len(variable_anchors),
                            "instruction_anchors": len(instruction_anchors),
                            "constant_anchors": len(constant_anchors),
                            "exact_name_variable_anchors": exact_edges,
                            "alias_variable_anchors": alias_edges,
                        }
                    )

            if reason in _CARRIER_REASONS:
                carrier_nodes += 1
                carrier_instructions = [
                    anchor
                    for anchor in anchors
                    if int(anchor.get("type", -1)) == NODE_INSTRUCTION
                    and "llvm.sideeffect" in _full_text(anchor)
                ]
                # Carrier pragmas are attached to the semantic variable, not
                # necessarily to the sideeffect instruction that mentions it.
                # Validate the carrier by following the variable's real
                # operand edges to its consuming instruction(s).
                carrier_instructions.extend(
                    consumer
                    for anchor in anchors
                    if int(anchor.get("type", -1)) == NODE_VARIABLE
                    for consumer in variable_consumers[int(anchor["id"])]
                )
                expected_directives = {directive}
                if directive == "stream":
                    expected_directives.add("reqd_pipe_depth")
                if not any(
                    any(
                        f'"xlx_{expected}"' in _full_text(anchor)
                        for expected in expected_directives
                    )
                    for anchor in carrier_instructions
                ):
                    # ProGraML intentionally prunes llvm.sideeffect marker
                    # calls. In that schema the surviving proof is the exact
                    # target variable anchor plus the carrier directive in the
                    # paired IR, not a graph instruction node.
                    ir_target_names = [
                        f"%{target}" for target in targets
                    ] + [f"@{target}" for target in targets]
                    carrier_lines = ir_text.splitlines()
                    if not any(
                        any(
                            f'"xlx_{expected}"' in line
                            and any(name in line for name in ir_target_names)
                            for line in carrier_lines
                        )
                        for expected in expected_directives
                    ):
                        carrier_directive_failures += 1
                if targets:
                    exact_target_anchors = [
                        anchor
                        for anchor in anchors
                        if (
                            int(anchor.get("type", -1)) == NODE_VARIABLE
                            and any(
                                target in _SSA_NAME_RE.findall(_full_text(anchor))
                                for target in targets
                            )
                        )
                        or (
                            int(anchor.get("type", -1)) == NODE_CONSTANT
                            and bool(_GLOBAL_NAME_RE.findall(_full_text(anchor)))
                        )
                    ]
                    if not exact_target_anchors:
                        carrier_without_exact_target_variable += 1
                        if len(carrier_target_examples) < example_limit:
                            carrier_target_examples.append(
                                {
                                    "graph": stem,
                                    "source": f"{source_file}:{source_line}",
                                    "directive": directive,
                                    "targets": list(targets),
                                    "anchors": [
                                        {
                                            "type": int(anchor.get("type", -1)),
                                            "full_text": _full_text(anchor)[:300],
                                        }
                                        for anchor in anchors
                                    ],
                                }
                            )

    sorted_fanouts = sorted(named_fanouts)
    fanout_summary = {
        "count": len(sorted_fanouts),
        "minimum": min(sorted_fanouts, default=0),
        "median": statistics.median(sorted_fanouts) if sorted_fanouts else 0,
        "p90": (
            sorted_fanouts[min(int(0.9 * len(sorted_fanouts)), len(sorted_fanouts) - 1)]
            if sorted_fanouts
            else 0
        ),
        "maximum": max(sorted_fanouts, default=0),
        "total_edges": sum(sorted_fanouts),
    }

    return {
        "artifacts": {
            "llvm_files": len(ll_paths),
            "pragma_dumps": len(dump_paths),
            "graph_files": len(graph_paths),
            "complete_triplets_audited": len(complete),
        },
        "llvm_carriers_by_directive": dict(carrier_directives.most_common()),
        "dump": {
            "records": total_dump_records,
            "records_by_directive": dict(dump_directives.most_common()),
            "unmatched_records": total_unmatched,
            "unmatched_by_directive": dict(unmatched_directives.most_common()),
        },
        "injection": {
            "pragma_nodes": total_pragma_nodes,
            "nodes_by_reason": dict(injection_reasons.most_common()),
            "edges_by_reason": dict(pragma_edges_by_reason.most_common()),
            "nodes_by_directive_and_reason": {
                f"{directive}:{reason}": count
                for (directive, reason), count in sorted(
                    injection_by_directive_reason.items()
                )
            },
            "anchor_types_by_reason": {
                f"{reason}:node_type_{node_type}": count
                for (reason, node_type), count in sorted(anchor_types_by_reason.items())
            },
        },
        "source_provenance": {
            "dump_derived_nodes": source_nodes,
            "source_line_failures": source_line_failures,
            "record_lookup_failures": record_lookup_failures,
        },
        "function_attachment": {
            "nodes_whose_anchor_functions_are_all_exact_demangled_matches": (
                exact_function_matches
            ),
            "nodes_with_non_exact_anchor_functions": function_mismatch_nodes,
            "nodes_with_only_substring_function_candidates": (
                substring_only_function_nodes
            ),
            "exact_matches_by_reason": dict(
                exact_function_matches_by_reason.most_common()
            ),
            "mismatches_by_reason": dict(function_mismatches_by_reason.most_common()),
            "substring_only_by_reason": dict(
                substring_only_functions_by_reason.most_common()
            ),
            "suspicious_examples": suspicious_function_examples,
        },
        "named_target_attachment": {
            "fanout": fanout_summary,
            "nodes_without_variable_anchor": named_without_variable_anchor,
            "exact_name_variable_edges": named_exact_variable_edges,
            "alias_variable_edges": named_alias_variable_edges,
            "instruction_edges": named_instruction_edges,
            "constant_edges": named_constant_edges,
            "suspicious_examples": suspicious_variable_examples,
        },
        "carrier_attachment": {
            "nodes": carrier_nodes,
            "directive_mismatch_nodes": carrier_directive_failures,
            "nodes_without_exact_target_variable": (
                carrier_without_exact_target_variable
            ),
            "suspicious_examples": carrier_target_examples,
        },
    }


def _print_report(result: dict) -> None:
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only audit of Vitis pragma-to-ProGraML attachments."
    )
    parser.add_argument("--ll-dir", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--example-limit", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path; the same report is always printed.",
    )
    args = parser.parse_args()

    result = audit(
        args.ll_dir.resolve(),
        args.graph_dir.resolve(),
        example_limit=args.example_limit,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    _print_report(result)


if __name__ == "__main__":
    main()
