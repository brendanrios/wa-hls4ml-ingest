"""Inject structured Vitis HLS pragma nodes into a ProGraML JSON graph.

Vitis exposes pragmas in two complementary compiler outputs:

* ``-Wdump-hls-pragmas`` reports every recognized source pragma with its
  directive, function, and options.
* the synthesis LLVM IR materializes some variable directives as
  ``llvm.sideeffect`` calls carrying an ``xlx_*`` bundle.

The compiler dump is authoritative for pragma semantics. LLVM carriers are
used only to find precise CDFG anchors. This module deliberately does not read
source files or DWARF metadata, which are not reliable after the Vitis LLVM 7
-> LLVM 16 compatibility conversion.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shlex

# ProGraML graph contract. Graph production owns these values; ll-hls4ml
# mirrors them when tensorizing the resulting JSON.
NODE_INSTRUCTION = 0
NODE_VARIABLE = 1
NODE_PRAGMA = 3
FLOW_DATA = 1
FLOW_PRAGMA = 3
PRAGMA_SCHEMA_VERSION = 2

_DUMP_RE = re.compile(
    r"^(?P<path>.+?):(?P<line>\d+):(?P<column>\d+): warning: "
    r"HLS pragma dump (?P<fields>.+?) \[-Wdump-hls-pragmas\]$"
)
_FIELD_RE = re.compile(r"(?P<key>Pragma\w+)=(?P<value>.*)")
_CARRIER_RE = re.compile(
    r'@llvm\.sideeffect\(\).*?\[\s*"xlx_(?P<directive>[A-Za-z0-9_]+)"'
    r"\((?P<arguments>.*?)\)\s*\]",
    re.DOTALL,
)
_SSA_NAME_RE = re.compile(r"%([A-Za-z_$.-][\w$.-]*)")
_ARGUMENT_KEY_RE = re.compile(r"[^a-z0-9_]+")
_TARGET_KEYS = ("variable", "port")


@dataclass(frozen=True)
class VitisPragma:
    """A pragma record emitted by ``-Wdump-hls-pragmas``."""

    path: str
    line: int
    column: int
    directive: str
    function: str
    options: str
    arguments: dict[str, tuple[str, ...]]
    raw_fields: str
    targets: tuple[str, ...]

    @property
    def text(self) -> str:
        return f"pragma.{self.directive}"


def _normalise_directive(value: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_") or "unknown"


def _normalise_argument_key(value: str) -> str:
    return _ARGUMENT_KEY_RE.sub("_", value.lower()).strip("_") or "unknown"


def parse_pragma_options(options: str) -> dict[str, tuple[str, ...]]:
    """Parse Vitis' ``key=value`` options and bare flags without losing tokens."""

    try:
        tokens = shlex.split(options, posix=True)
    except ValueError:
        tokens = options.split()

    parsed: dict[str, list[str]] = defaultdict(list)
    positional = 0
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if "=" in token and token != "=":
            key, value = token.split("=", 1)
            if not value and index + 1 < len(tokens):
                index += 1
                value = tokens[index]
            parsed[_normalise_argument_key(key)].append(value)
        elif index + 2 < len(tokens) and tokens[index + 1] == "=":
            parsed[_normalise_argument_key(token)].append(tokens[index + 2])
            index += 2
        elif token == "=":
            parsed["_unparsed"].append(token)
        else:
            # Bare alphabetic tokens are HLS flags (for example ``rewind``).
            # Other positional values receive stable keys and remain lossless.
            key = _normalise_argument_key(token)
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", token):
                parsed[key].append("true")
            else:
                parsed[f"_positional_{positional}"].append(token)
                positional += 1
        index += 1
    return {key: tuple(values) for key, values in parsed.items()}


def _targets(arguments: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    names: list[str] = []
    for key in _TARGET_KEYS:
        for value in arguments.get(key, ()):
            names.extend(item.strip() for item in value.split(",") if item.strip())
    return tuple(dict.fromkeys(names))


def read_vitis_pragma_dump(path: str | Path) -> list[VitisPragma]:
    """Parse Vitis ``-Wdump-hls-pragmas`` diagnostics from ``path``.

    Unknown directives are retained. They become ``pragma.<directive>`` graph
    nodes and therefore remain available to later vocabulary/feature work.
    """

    records: list[VitisPragma] = []
    for line in Path(path).read_text(errors="replace").splitlines():
        match = _DUMP_RE.match(line)
        if not match:
            continue
        fields: dict[str, str] = {}
        for piece in match.group("fields").split("_XLX_SEP_"):
            field = _FIELD_RE.fullmatch(piece.strip())
            if field:
                fields[field.group("key")] = field.group("value").strip()
        directive = _normalise_directive(fields.get("PragmaType", "unknown"))
        options = fields.get("PragmaOptions", "")
        arguments = parse_pragma_options(options)
        records.append(
            VitisPragma(
                path=match.group("path"),
                line=int(match.group("line")),
                column=int(match.group("column")),
                directive=directive,
                function=fields.get("PragmaFunction", ""),
                options=options,
                arguments=arguments,
                raw_fields=match.group("fields"),
                targets=_targets(arguments),
            )
        )
    return records


def _full_text(node: dict) -> str:
    value = node.get("features", {}).get("full_text", [])
    return "\n".join(value) if isinstance(value, list) else str(value)


def _remove_previous_injection(graph: dict) -> None:
    injectors = {
        "ll_hls4ml.vitis_pragmas",
        "hls4ml_pipeline.vitis_pragmas",
    }
    removed = {
        int(node["id"])
        for node in graph.get("nodes", [])
        if set(node.get("features", {}).get("injector", ())) & injectors
    }
    if not removed:
        return

    nodes = [node for node in graph["nodes"] if int(node["id"]) not in removed]
    id_map = {int(node["id"]): index for index, node in enumerate(nodes)}
    for index, node in enumerate(nodes):
        node["id"] = index
    graph["nodes"] = nodes
    graph["links"] = [
        {**link, "source": id_map[int(link["source"])], "target": id_map[int(link["target"])]}
        for link in graph.get("links", [])
        if int(link["source"]) not in removed and int(link["target"]) not in removed
    ]


@dataclass(frozen=True)
class PragmaCarrier:
    directive: str
    targets: tuple[str, ...]
    raw_arguments: str
    scalar_arguments: dict[str, tuple[str, ...]]
    node: dict
    anchors: tuple[dict, ...]


def _split_carrier_arguments(arguments: str) -> list[str]:
    """Split LLVM bundle operands while respecting nested type delimiters."""

    operands: list[str] = []
    start = 0
    depth = 0
    quoted = False
    escaped = False
    pairs = {"(": ")", "[": "]", "{": "}", "<": ">"}
    closing = set(pairs.values())
    for index, character in enumerate(arguments):
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
            continue
        if character == '"':
            quoted = True
        elif character in pairs:
            depth += 1
        elif character in closing:
            depth = max(depth - 1, 0)
        elif character == "," and depth == 0:
            operands.append(arguments[start:index].strip())
            start = index + 1
    tail = arguments[start:].strip()
    if tail:
        operands.append(tail)
    return operands


def _carrier_scalar_arguments(arguments: str) -> dict[str, tuple[str, ...]]:
    parsed: dict[str, tuple[str, ...]] = {}
    for index, operand in enumerate(_split_carrier_arguments(arguments)):
        # SSA operands are represented by graph edges. Retain scalar constants
        # from the compiler carrier as generic positional semantic arguments.
        if _SSA_NAME_RE.search(operand):
            continue
        match = re.search(
            r"(?:^|\s)(?:i\d+|half|float|double)\s+"
            r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|true|false)\s*$",
            operand,
        )
        if match:
            parsed[f"_carrier_arg_{index}"] = (match.group(1),)
    return parsed


def _carrier(node: dict, data_inputs: dict[int, list[dict]]) -> PragmaCarrier | None:
    if int(node.get("type", -1)) != NODE_INSTRUCTION:
        return None
    match = _CARRIER_RE.search(_full_text(node))
    if not match:
        return None
    targets = tuple(
        dict.fromkeys(_SSA_NAME_RE.findall(match.group("arguments")))
    )
    return PragmaCarrier(
        directive=_normalise_directive(match.group("directive")),
        targets=targets,
        raw_arguments=match.group("arguments"),
        scalar_arguments=_carrier_scalar_arguments(match.group("arguments")),
        node=node,
        anchors=(node, *data_inputs.get(int(node["id"]), [])),
    )


def _function_ids(graph: dict, function: str) -> list[int]:
    if not function:
        return []
    functions = graph.get("graph", {}).get("function", [])
    exact = [
        index
        for index, item in enumerate(functions)
        if function == str(item.get("name", ""))
        or function == str(item.get("name", "")).lstrip("@")
    ]
    if exact:
        return exact
    # Template functions are generally mangled in LLVM while Vitis reports
    # their source-level name. Preserve every plausible instantiation.
    return [
        index
        for index, item in enumerate(functions)
        if function in str(item.get("name", ""))
    ]


def _entry(nodes: list[dict], function: int) -> dict | None:
    candidates = [
        node
        for node in nodes
        if int(node.get("type", -1)) == NODE_INSTRUCTION
        and int(node.get("function", -1)) == function
        and node.get("text") != "[external]"
    ]
    return min(candidates, key=lambda node: int(node["id"]), default=None)


def _named_nodes(nodes: list[dict], function: int, name: str, node_type: int) -> list[dict]:
    pattern = re.compile(rf"%{re.escape(name)}\b")
    return [
        node
        for node in nodes
        if int(node.get("type", -1)) == node_type
        and int(node.get("function", -1)) == function
        and pattern.search(_full_text(node))
    ]


def _add_pragma_node(
    nodes: list[dict],
    links: list[dict],
    pragma: VitisPragma,
    anchors: list[dict],
    anchor_reason: str,
    carrier: PragmaCarrier | None = None,
) -> bool:
    node_id = len(nodes)
    first = anchors[0] if anchors else {}
    arguments = dict(pragma.arguments)
    if carrier is not None:
        for key, values in carrier.scalar_arguments.items():
            arguments.setdefault(key, values)
    arguments_json = json.dumps(
        {key: list(values) for key, values in sorted(arguments.items())},
        sort_keys=True,
        separators=(",", ":"),
    )
    nodes.append(
        {
            "block": int(first.get("block", 0)),
            "features": {
                "schema_version": [str(PRAGMA_SCHEMA_VERSION)],
                "directive": [pragma.directive],
                "full_text": [pragma.raw_fields],
                "injector": ["hls4ml_pipeline.vitis_pragmas"],
                "origin": ["vitis_pragma_dump" if pragma.path else "llvm.sideeffect"],
                "raw_options": [pragma.options],
                "carrier_arguments": [carrier.raw_arguments if carrier else ""],
                "arguments_json": [arguments_json],
                "source_file": [pragma.path],
                "source_line": [str(pragma.line)],
                "target_names": [",".join(pragma.targets)],
                "anchor_reason": [anchor_reason],
            },
            "function": int(first.get("function", 0)),
            "id": node_id,
            "text": pragma.text,
            "type": NODE_PRAGMA,
        }
    )
    for anchor in {int(node["id"]): node for node in anchors}.values():
        links.append(
            {
                "flow": FLOW_PRAGMA,
                "key": 0,
                "position": 0,
                "source": node_id,
                "target": int(anchor["id"]),
            }
        )
    return True


def _pragma_record_json(pragma: VitisPragma) -> dict:
    return {
        "path": pragma.path,
        "line": pragma.line,
        "column": pragma.column,
        "directive": pragma.directive,
        "function": pragma.function,
        "raw_options": pragma.options,
        "arguments": {
            key: list(values) for key, values in sorted(pragma.arguments.items())
        },
        "targets": list(pragma.targets),
    }


def _carrier_score(
    pragma: VitisPragma,
    carrier: PragmaCarrier,
    function_ids: set[int],
) -> int:
    if pragma.directive != carrier.directive:
        return -1
    score = 1
    carrier_function = int(carrier.node.get("function", -1))
    if function_ids and carrier_function in function_ids:
        score += 4
    overlap = set(pragma.targets) & set(carrier.targets)
    if pragma.targets and carrier.targets:
        if not overlap:
            return -1
        score += 8 + len(overlap)
    elif pragma.targets or carrier.targets:
        score -= 1
    return score


def _named_or_entry_anchors(
    graph: dict,
    nodes: list[dict],
    pragma: VitisPragma,
) -> tuple[list[dict], str]:
    functions = _function_ids(graph, pragma.function)
    anchors: list[dict] = []
    reason = "unmatched"
    for function in functions:
        if pragma.targets:
            for target in pragma.targets:
                anchors.extend(_named_nodes(nodes, function, target, NODE_VARIABLE))
                anchors.extend(_named_nodes(nodes, function, target, NODE_INSTRUCTION))
            if anchors:
                reason = "named_target"
        if not anchors:
            entry = _entry(nodes, function)
            if entry is not None:
                anchors.append(entry)
                reason = "function_entry"
    return anchors, reason


def inject_vitis_pragmas(
    graph_path: str | Path,
    pragma_dump_path: str | Path,
) -> dict[str, int]:
    """Inject compiler-reported Vitis pragma nodes into ``graph_path`` in place.

    Carrier calls receive a pragma node plus links to both the carrier
    instruction and any graph variables feeding it. Other dump records attach
    to named variables/instructions in their reported function, or to that
    function's entry instruction when no more precise IR anchor exists.
    """

    graph_path = Path(graph_path)
    records = read_vitis_pragma_dump(pragma_dump_path)
    with graph_path.open() as handle:
        graph = json.load(handle)
    _remove_previous_injection(graph)
    nodes = graph.setdefault("nodes", [])
    links = graph.setdefault("links", [])

    node_by_id = {int(node["id"]): node for node in nodes}
    data_inputs: dict[int, list[dict]] = defaultdict(list)
    for link in links:
        if int(link.get("flow", -1)) != FLOW_DATA:
            continue
        source = int(link["source"])
        target = int(link["target"])
        source_node = node_by_id.get(source)
        if source_node is not None and int(source_node.get("type", -1)) == NODE_VARIABLE:
            data_inputs[target].append(source_node)

    carriers: list[PragmaCarrier] = []
    for node in list(nodes):
        carrier = _carrier(node, data_inputs)
        if carrier is not None:
            carriers.append(carrier)

    injected = 0
    dump_injected = 0
    matched_carriers: set[int] = set()
    unmatched = 0
    unmatched_records: list[dict] = []
    for pragma in records:
        function_ids = set(_function_ids(graph, pragma.function))
        candidates = [
            (score, index, carrier)
            for index, carrier in enumerate(carriers)
            if index not in matched_carriers
            and (score := _carrier_score(pragma, carrier, function_ids)) >= 0
        ]
        if candidates:
            _, carrier_index, carrier = max(candidates, key=lambda item: item[0])
            matched_carriers.add(carrier_index)
            anchors = list(carrier.anchors)
            reason = "llvm.sideeffect"
        else:
            anchors, reason = _named_or_entry_anchors(graph, nodes, pragma)
        if not anchors:
            unmatched += 1
            unmatched_records.append(_pragma_record_json(pragma))
            continue
        _add_pragma_node(
            nodes,
            links,
            pragma,
            anchors,
            reason,
            carrier if candidates else None,
        )
        injected += 1
        dump_injected += 1

    carrier_injected = 0
    for index, carrier in enumerate(carriers):
        if index in matched_carriers:
            continue
        pragma = VitisPragma(
            path="",
            line=0,
            column=0,
            directive=carrier.directive,
            function="",
            options="",
            arguments=carrier.scalar_arguments,
            raw_fields=(
                f"PragmaType={carrier.directive}_XLX_SEP_ "
                "PragmaOptions=ir-carrier"
            ),
            targets=carrier.targets,
        )
        _add_pragma_node(
            nodes,
            links,
            pragma,
            list(carrier.anchors),
            "llvm.sideeffect_fallback",
            carrier,
        )
        injected += 1
        carrier_injected += 1

    graph["pragma_injection"] = {
        "schema_version": PRAGMA_SCHEMA_VERSION,
        "pragma_dump_records": len(records),
        "unmatched_records": unmatched_records,
    }
    with graph_path.open("w") as handle:
        json.dump(graph, handle, separators=(",", ":"))
    return {
        "pragma_dump_records": len(records),
        "carrier_pragmas_injected": carrier_injected,
        "carrier_pragmas_matched": len(matched_carriers),
        "dump_pragmas_injected": dump_injected,
        "pragma_nodes_injected": injected,
        "pragmas_unmatched": unmatched,
    }
