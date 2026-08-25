#!/usr/bin/env python3
"""Audit a saved LLVM IR / ProGraML JSON pair.

This is deliberately dependency-free.  It checks graph invariants and reports
where LLVM syntax and ProGraML's node/edge representation differ.  It does not
claim that every LLVM token should become a graph node: attributes such as
``align`` are intentionally not data operands.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path


TYPE_NAMES = {0: "instruction", 1: "variable", 2: "constant", 3: "pragma", 4: "block", 5: "function"}
PRUNED = re.compile(r"@llvm\.(?:lifetime\.|dbg\.|assume|experimental\.noalias\.scope\.decl|sideeffect)")
INSTRUCTION = re.compile(r"^\s*(?:[%@][^=]+\s*=\s*)?(?P<op>[A-Za-z][A-Za-z0-9_.-]*)\b")
SSA_ASSIGN = re.compile(r"^\s*(?:%[^=]+)\s*=\s*")
SCALAR = re.compile(r"\b(?:i\d+|half|float|double)\s+(?:[-+]?\d+(?:\.\d*)?|[-+]?\.\d+)(?:[eE][-+]?\d+)?\b")
BOOL = re.compile(r"\bi1\s+(?:true|false)\b")
ALIGN = re.compile(r"\balign\s+\d+")
PRAGMA_DIAGNOSTIC = re.compile(
    r"^(?P<path>.*?):(?P<line>\d+):(?P<column>\d+): warning:"
)
PORT_OPTION = re.compile(r"(?:^|\s)port=([^\s]+)")
VALUE_NAME = re.compile(r"%\"?([A-Za-z_$.-][\w$.-]*)\"?")


def full_text(node: dict) -> str:
    values = node.get("features", {}).get("full_text", [])
    return "\n".join(map(str, values)) if isinstance(values, list) else str(values)


def has_literal_operand(text: str) -> bool:
    """Approximate whether an instruction contains a typed literal operand.

    LLVM widths (the ``32`` in ``i32``), alignments, and metadata are not
    operands.  This intentionally errs toward reporting a candidate for human
    inspection; the graph-side edge check decides whether it was materialized.
    """
    body = ALIGN.sub("", text)
    body = re.sub(r"\s+#\d+\s*$", "", body)
    return bool(SCALAR.search(body) or BOOL.search(body) or re.search(r"\b(?:i\d+)\s+(?:null|undef|poison|zeroinitializer)\b", body))


def source_instruction_rows(path: Path) -> list[tuple[int, str, str]]:
    rows = []
    for lineno, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith((";", "define ", "declare ", "target ", "source_", "module ", "attributes ", "!")):
            continue
        if line.endswith(":") or " = type " in line or line.startswith(("@", "%")) and " = " not in line:
            continue
        match = INSTRUCTION.match(line)
        if match and (" = " in line or match.group("op") in {"store", "load", "call", "invoke", "br", "switch", "ret", "unreachable", "fence", "atomicrmw", "cmpxchg"}):
            rows.append((lineno, match.group("op"), line))
    return rows


def node_index(graph: dict) -> dict[int, dict]:
    return {int(node["id"]): node for node in graph.get("nodes", [])}


def normalized_text(text: str) -> str:
    """Normalize harmless whitespace differences in LLVM full_text fields."""
    text = re.sub(r"\s+#\d+\s*$", "", text)
    return " ".join(text.split())


def interface_port_records(path: Path) -> list[dict]:
    """Read interface pragma targets from the compiler pragma dump."""
    if not path.is_file():
        return []
    records = []
    for raw in path.read_text(errors="replace").splitlines():
        if "PragmaType=interface" not in raw:
            continue
        diagnostic = PRAGMA_DIAGNOSTIC.match(raw)
        options = raw.split("PragmaOptions=", 1)[-1].split("_XLX_SEP_", 1)[0]
        match = PORT_OPTION.search(options)
        if diagnostic is None or match is None:
            continue
        records.append({
            "path": diagnostic.group("path"),
            "line": int(diagnostic.group("line")),
            "targets": tuple(dict.fromkeys(match.group(1).split(","))),
            "options": options,
        })
    return records


def variable_mentions_target(node: dict, target: str) -> bool:
    """Match a port name against LLVM argument and .addr variable spellings."""
    names = VALUE_NAME.findall(full_text(node))
    return any(name == target or name.startswith(target + ".") for name in names)


def instruction_opcode(node: dict) -> str:
    match = INSTRUCTION.match(normalized_text(full_text(node)))
    return match.group("op") if match else ""


def report_pair(ll_path: Path, graph_path: Path, focus: str | None = None) -> int:
    graph = json.loads(graph_path.read_text())
    nodes = graph.get("nodes", [])
    node_by_id = node_index(graph)
    links = graph.get("links", [])
    outgoing = collections.defaultdict(list)
    incoming = collections.defaultdict(list)
    for edge in links:
        outgoing[int(edge["source"])].append(edge)
        incoming[int(edge["target"])].append(edge)

    print(f"IR:    {ll_path}")
    print(f"Graph: {graph_path}")
    print(f"Nodes: {len(nodes)}  Links: {len(links)}")
    print("Node types:", dict(collections.Counter(TYPE_NAMES.get(int(n.get("type", -1)), "unknown") for n in nodes)))

    # Instruction inventory: compare opcodes, while allowing the pipeline's
    # documented removal of non-semantic marker intrinsics.
    source_rows = source_instruction_rows(ll_path)
    graph_instr = [n for n in nodes if int(n.get("type", -1)) == 0]
    source_ops = collections.Counter(op for _, op, _ in source_rows)
    graph_ops = collections.Counter()
    source_texts = collections.Counter(normalized_text(row[2]) for row in source_rows)
    graph_texts = collections.Counter()
    for n in graph_instr:
        text = normalized_text(full_text(n))
        graph_texts[text] += 1
        match = INSTRUCTION.match(text)
        if match:
            graph_ops[match.group("op")] += 1
    print("Source instruction rows:", len(source_rows), "Graph instruction nodes:", len(graph_instr))
    print("Source opcodes:", source_ops.most_common(12))
    print("Graph opcodes: ", graph_ops.most_common(12))
    pruned_source = [row for row in source_rows if PRUNED.search(row[2])]
    print("Source rows matching documented pruned intrinsics:", len(pruned_source))
    graph_only_text = graph_texts - source_texts
    source_only_text = source_texts - graph_texts
    print("Graph instruction texts absent from source:", sum(graph_only_text.values()))
    print("Source instruction texts absent from graph:", sum(source_only_text.values()),
          "(includes documented pruning and compiler-init removal)")
    for text, count in graph_only_text.most_common(5):
        print("  graph-only instruction:", count, text[:180])

    # Graph invariants.
    instruction_membership = collections.Counter()
    variable_defines = collections.Counter()
    invalid_edges = []
    relation_counts = collections.Counter()
    for edge in links:
        s, t = node_by_id[int(edge["source"])], node_by_id[int(edge["target"])]
        relation = edge.get("relation", edge.get("flow", "?"))
        relation_counts[str(relation)] += 1
        if relation == "contains" and int(t.get("type", -1)) == 0:
            instruction_membership[int(t["id"])] += 1
        if relation == "defines" and int(t.get("type", -1)) == 1:
            variable_defines[int(t["id"])] += 1
        if relation == "defines" and (int(s.get("type", -1)), int(t.get("type", -1))) != (0, 1):
            invalid_edges.append(edge)
        if relation == "operand" and (int(s.get("type", -1)), int(t.get("type", -1))) not in ((1, 0), (2, 0)):
            invalid_edges.append(edge)
    print("Relations:", dict(relation_counts))
    bad_membership = [
        n for n in graph_instr if instruction_membership[int(n["id"])] != 1
    ]
    print("Instructions with !=1 contains edge:", len(bad_membership),
          "of", len(graph_instr))
    undefined_vars = [n for n in nodes if int(n.get("type", -1)) == 1 and variable_defines[int(n["id"])] == 0]
    multiply_defined_vars = [n for n in nodes if int(n.get("type", -1)) == 1 and variable_defines[int(n["id"])] != 1]
    print("Variable occurrences without a defines edge:", len(undefined_vars))
    print("Variable occurrences with defines count !=1:", len(multiply_defined_vars))
    print("Invalid canonical data-edge endpoints:", len(invalid_edges))

    cross_function_edges = []
    cross_function_control = []
    bad_call_edges = []
    operand_position_errors = []
    positions_by_instruction = collections.defaultdict(list)
    for edge in links:
        relation = edge.get("relation")
        source = node_by_id[int(edge["source"])]
        target = node_by_id[int(edge["target"])]
        if relation == "operand":
            if int(target.get("type", -1)) == 0:
                positions_by_instruction[int(target["id"])].append(int(edge.get("position", 0)))
        if relation == "calls":
            if (int(source.get("type", -1)), int(target.get("type", -1))) != (0, 5):
                bad_call_edges.append(edge)
        if relation == "control":
            source_function = int(source.get("function", -1))
            target_function = int(target.get("function", -1))
            if source_function >= 0 and target_function >= 0 and source_function != target_function:
                cross_function_control.append(edge)
        if relation not in {"defines", "operand"}:
            continue
        if int(source.get("type", -1)) == 2 or int(target.get("type", -1)) == 2:
            continue
        source_function = int(source.get("function", -1))
        target_function = int(target.get("function", -1))
        if source_function >= 0 and target_function >= 0 and source_function != target_function:
            cross_function_edges.append(edge)
    for instruction_id, positions in positions_by_instruction.items():
        if len(positions) != len(set(positions)) or any(position < 0 for position in positions):
            operand_position_errors.append((instruction_id, positions))
    print("Cross-function variable data edges:", len(cross_function_edges))
    print("Cross-function control edges:", len(cross_function_control))
    print("Invalid call edge endpoints:", len(bad_call_edges))
    print("Duplicate/negative operand positions:", len(operand_position_errors))

    call_sites = [
        n for n in graph_instr
        if INSTRUCTION.match(normalized_text(full_text(n)))
        and INSTRUCTION.match(normalized_text(full_text(n))).group("op") in {"call", "invoke", "callbr"}
    ]
    call_sites_with_pointer_operands = 0
    explicit_argument_bindings = 0
    call_sites_with_inline_gep = 0
    call_sites_with_inline_gep_constant_edge = 0
    for call in call_sites:
        operands = [
            node_by_id[int(edge["source"])]
            for edge in incoming[int(call["id"])]
            if edge.get("relation") == "operand"
        ]
        call_has_gep = "getelementptr" in full_text(call)
        call_has_constant = any(int(operand.get("type", -1)) == 2 for operand in operands)
        if call_has_gep:
            call_sites_with_inline_gep += 1
            if call_has_constant:
                call_sites_with_inline_gep_constant_edge += 1
        if any("*" in str(operand.get("text", "")) or "stream" in str(operand.get("text", "")) for operand in operands):
            call_sites_with_pointer_operands += 1
        explicit_argument_bindings += sum(
            edge.get("relation") in {"passes", "binds", "argument"}
            for edge in outgoing[int(call["id"])]
        )
    print("Call sites with pointer/stream operands:", call_sites_with_pointer_operands)
    print("Call sites containing inline GEP expressions:", call_sites_with_inline_gep)
    print("Inline-GEP call sites with a constant operand edge:", call_sites_with_inline_gep_constant_edge)
    print("Explicit actual/formal argument-binding edges:", explicit_argument_bindings,
          "(current canonical schema does not define this relation)")

    # Interface/PORT pragma audit. This checks the compiler's source-level
    # record, the injected pragma node, its variable anchors, and the dataflow
    # that remains visible in the graph. It deliberately does not claim to
    # prove memory dependence or interprocedural argument passing.
    pragma_log = ll_path.with_suffix(".pragmas.log")
    port_records = interface_port_records(pragma_log)
    pragma_nodes = [
        n for n in nodes
        if int(n.get("type", -1)) == 3
        and str(n.get("text", "")) == "pragma.interface"
    ]
    pragma_nodes_by_line = collections.defaultdict(list)
    for pragma in pragma_nodes:
        features = pragma.get("features", {})
        try:
            line = int(str(features.get("source_line", ["0"])[0]))
        except (ValueError, IndexError):
            line = 0
        pragma_nodes_by_line[line].append(pragma)

    missing_pragma_nodes = []
    missing_port_targets = []
    bad_port_anchor_types = []
    port_anchor_counts = collections.Counter()
    port_use_counts = collections.Counter()
    port_terminal_counts = collections.Counter()
    port_reachable_instruction_counts = {}
    port_reachable_call_counts = {}
    port_reachable_store_counts = {}
    port_dead = []
    port_anchor_ids_by_target = collections.defaultdict(set)

    data_adjacency = collections.defaultdict(set)
    for edge in links:
        source = node_by_id[int(edge["source"])]
        target = node_by_id[int(edge["target"])]
        relation = edge.get("relation")
        if relation == "operand" and int(source.get("type", -1)) == 1 and int(target.get("type", -1)) == 0:
            data_adjacency[int(source["id"])].add(int(target["id"]))
        elif relation == "defines" and int(source.get("type", -1)) == 0 and int(target.get("type", -1)) == 1:
            data_adjacency[int(source["id"])].add(int(target["id"]))

    def reachable_from(starts: set[int]) -> set[int]:
        reached = set(starts)
        pending = list(starts)
        while pending:
            current = pending.pop()
            for target in data_adjacency[current]:
                if target not in reached:
                    reached.add(target)
                    pending.append(target)
        return reached

    graph_port_targets = set()
    for record in port_records:
        graph_candidates = pragma_nodes_by_line.get(record["line"], [])
        matching = []
        for pragma in graph_candidates:
            feature_targets = str(
                pragma.get("features", {}).get("target_names", [""])[0]
            )
            if set(record["targets"]) <= set(filter(None, feature_targets.split(","))):
                matching.append(pragma)
        if not matching:
            missing_pragma_nodes.append(record)
            continue

        pragma = matching[0]
        graph_targets = str(
            pragma.get("features", {}).get("target_names", [""])[0]
        )
        graph_port_targets.update(record["targets"])
        attached = [
            node_by_id[int(edge["target"])]
            for edge in outgoing[int(pragma["id"])]
            if edge.get("relation") == "applies_to"
        ]
        for target_name in record["targets"]:
            anchors = [
                node for node in attached
                if int(node.get("type", -1)) == 1
                and variable_mentions_target(node, target_name)
            ]
            wrong_types = [
                node for node in attached
                if variable_mentions_target(node, target_name)
                and int(node.get("type", -1)) != 1
            ]
            port_anchor_counts[target_name] += len(anchors)
            bad_port_anchor_types.extend(
                (target_name, int(node.get("type", -1)), int(node["id"]))
                for node in wrong_types
            )
            if not anchors:
                missing_port_targets.append(
                    {"line": record["line"], "target": target_name, "graph_targets": graph_targets}
                )
                continue

            anchor_ids = {int(node["id"]) for node in anchors}
            port_anchor_ids_by_target[target_name].update(anchor_ids)
            reached = reachable_from(anchor_ids)
            reached_instructions = {
                node_id for node_id in reached
                if int(node_by_id[node_id].get("type", -1)) == 0
            }
            uses = {
                node_id for node_id in reached_instructions
                if any(
                    edge.get("relation") == "operand"
                    and int(edge["source"]) in reached
                    and int(edge["target"]) == node_id
                    for edge in incoming[node_id]
                )
            }
            terminal = collections.Counter(
                instruction_opcode(node_by_id[node_id])
                for node_id in reached_instructions
                if instruction_opcode(node_by_id[node_id]) in {"load", "store", "call", "invoke", "ret", "return"}
            )
            port_use_counts[target_name] += len(uses)
            port_terminal_counts[target_name] += sum(terminal.values())
            port_reachable_instruction_counts[target_name] = max(
                port_reachable_instruction_counts.get(target_name, 0),
                len(reached_instructions),
            )
            port_reachable_call_counts[target_name] = max(
                port_reachable_call_counts.get(target_name, 0),
                terminal["call"] + terminal["invoke"],
            )
            port_reachable_store_counts[target_name] = max(
                port_reachable_store_counts.get(target_name, 0),
                terminal["store"],
            )
            if not uses:
                port_dead.append(target_name)

    print("Pragma dump found:", pragma_log.is_file())
    print("Interface pragmas with port targets:", len(port_records))
    print("Interface pragma nodes missing from graph:", len(missing_pragma_nodes))
    print("Port targets missing variable anchors:", len(missing_port_targets))
    print("Port anchors with non-variable type:", len(bad_port_anchor_types))
    print("Port variable anchor counts:", dict(port_anchor_counts))
    print("Port graph-visible use counts:", dict(port_use_counts))
    print("Port reachable instruction counts:", dict(port_reachable_instruction_counts))
    print("Port reachable call counts:", dict(port_reachable_call_counts))
    print("Port reachable store counts:", dict(port_reachable_store_counts))
    print("Port targets with no graph-visible uses:", sorted(set(port_dead)))

    port_pairs_with_data_path = []
    port_pairs_with_shared_instructions = []
    target_names = sorted(port_anchor_ids_by_target)
    for source_name in target_names:
        reached = reachable_from(port_anchor_ids_by_target[source_name])
        reached_instructions = {
            node_id for node_id in reached
            if int(node_by_id[node_id].get("type", -1)) == 0
        }
        for target_name in target_names:
            if source_name == target_name:
                continue
            if port_anchor_ids_by_target[target_name] & reached:
                port_pairs_with_data_path.append((source_name, target_name))
            target_reached = reachable_from(port_anchor_ids_by_target[target_name])
            if reached_instructions & {
                node_id for node_id in target_reached
                if int(node_by_id[node_id].get("type", -1)) == 0
            }:
                port_pairs_with_shared_instructions.append((source_name, target_name))
    print("Port pairs with directed graph data path:", len(port_pairs_with_data_path))
    print("Port pairs with shared reachable instructions:", len(port_pairs_with_shared_instructions))
    print("Port-chain caveat: this follows variable/operand/defines edges only; it cannot prove memory flow or actual-to-formal call binding.")

    literal_without_constant_edge = []
    inline_gep_without_constant_edge = []
    non_gep_literal_without_constant_edge = []
    for instruction in graph_instr:
        if not has_literal_operand(full_text(instruction)):
            continue
        operands = [edge for edge in incoming[int(instruction["id"])] if edge.get("relation") == "operand"]
        if not any(int(node_by_id[int(edge["source"])].get("type", -1)) == 2 for edge in operands):
            literal_without_constant_edge.append(instruction)
            if "getelementptr" in full_text(instruction):
                inline_gep_without_constant_edge.append(instruction)
            else:
                non_gep_literal_without_constant_edge.append(instruction)
    print("Literal-bearing instruction nodes without a constant operand edge (candidate):", len(literal_without_constant_edge))
    print("  inline-GEP candidates (opaque ConstantExpr may be expected):", len(inline_gep_without_constant_edge))
    print("  non-GEP candidates:", len(non_gep_literal_without_constant_edge))
    for instruction in non_gep_literal_without_constant_edge[:8]:
        print("  missing constant edge:", full_text(instruction)[:220])

    # Explain what constants actually exist in this graph.
    constants = [n for n in nodes if int(n.get("type", -1)) == 2]
    print("Constant function/block metadata:", collections.Counter(
        (int(n.get("function", -1)), int(n.get("block", -1))) for n in constants
    ))
    owned_constants = [
        n for n in constants
        if int(n.get("function", -1)) >= 0 or int(n.get("block", -1)) >= 0
    ]
    print("Constants with non-module ownership metadata:", len(owned_constants))
    constant_owner_sets = []
    for constant in constants:
        owners = {
            int(node_by_id[int(edge["target"])].get("function", -1))
            for edge in outgoing[int(constant["id"])]
            if edge.get("relation") == "operand"
            and int(node_by_id[int(edge["target"])].get("type", -1)) == 0
        }
        constant_owner_sets.append(owners)
    print("Shared constants used by >1 function:", sum(len(owners) > 1 for owners in constant_owner_sets))
    orphan_constants = [
        n for n in constants
        if not any(edge.get("relation") == "operand" for edge in outgoing[int(n["id"])])
    ]
    print("Orphan constant nodes:", len(orphan_constants))
    boolean_constants = [n for n in constants if BOOL.search(full_text(n))]
    gep_shape_constants = [
        n for n in constants
        if "getelementptr" in full_text(n)
        and "[" in full_text(n)
        and "[" not in str(n.get("text", ""))
    ]
    print("Boolean constants whose tensorizer literal regex currently masks value:", len(boolean_constants))
    print("GEP constants whose array shape is only in full_text, not node text:", len(gep_shape_constants))
    type_suspects = sorted({
        str(n.get("text", ""))
        for n in nodes
        if int(n.get("type", -1)) in {1, 2}
        and ("af_range_ref" in str(n.get("text", ""))
             or "ac_" in str(n.get("text", ""))
             or str(n.get("text", "")).startswith("<"))
    })
    print("Potential typed-node forms needing tensorizer review:", len(type_suspects))
    for suspect in type_suspects[:6]:
        print("  type suspect:", suspect[:180])
    constant_categories = collections.Counter()
    constant_examples = {}
    for n in constants:
        text = full_text(n)
        if BOOL.search(text): category = "boolean literal"
        elif SCALAR.search(text): category = "numeric scalar literal"
        elif "getelementptr" in text or " @" in text: category = "address/GEP operand"
        elif " c\"" in text or text.startswith("["): category = "aggregate/string literal"
        else: category = "other constant operand"
        constant_categories[category] += 1
        constant_examples.setdefault(category, text)
    print("Graph constants:", len(constants), dict(constant_categories))
    for category, example in constant_examples.items():
        print(f"  {category}: {example[:180]}")

    # Raw literal counts intentionally exclude alignment attributes.  This is
    # diagnostic, not a one-to-one expected count: repeated literals can be
    # interned/duplicated by the graph builder and metadata may be pruned.
    raw = ll_path.read_text(errors="replace")
    print("Raw numeric literal tokens (rough):", len(SCALAR.findall(raw)))
    print("Raw boolean literal tokens:", len(BOOL.findall(raw)))
    print("Raw align attributes:", len(ALIGN.findall(raw)), "(not expected to become constants)")

    if focus:
        print(f"\nFocus search: {focus!r}")
        focus_nodes = [n for n in nodes if focus in full_text(n)]
        for n in focus_nodes[:40]:
            nid = int(n["id"])
            print(f"  node {nid} type={TYPE_NAMES.get(int(n.get('type', -1)))} text={full_text(n)}")
            for edge in incoming[nid] + outgoing[nid]:
                other = int(edge["source"] if int(edge["target"]) == nid else edge["target"])
                print("    ", edge.get("relation", edge.get("flow")), "node", other, full_text(node_by_id[other])[:160])
        if len(focus_nodes) > 40:
            print("  ...", len(focus_nodes) - 40, "more focus nodes")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ll", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--focus", help="substring to trace through graph nodes")
    args = parser.parse_args()
    return report_pair(args.ll, args.graph, args.focus)


if __name__ == "__main__":
    raise SystemExit(main())
