import json
import tempfile
import unittest
from pathlib import Path

from hls4ml_pipeline.pipeline.pragmas import (
    inject_vitis_pragmas,
    parse_pragma_options,
)


class PragmaOptionTests(unittest.TestCase):
    def test_parses_assignments_flags_targets_and_quoted_values(self):
        parsed = parse_pragma_options(
            'variable = weights type=cyclic factor=4 dim=1 rewind bundle="memory bus"'
        )

        self.assertEqual(parsed["variable"], ("weights",))
        self.assertEqual(parsed["type"], ("cyclic",))
        self.assertEqual(parsed["factor"], ("4",))
        self.assertEqual(parsed["dim"], ("1",))
        self.assertEqual(parsed["rewind"], ("true",))
        self.assertEqual(parsed["bundle"], ("memory bus",))


class PragmaInjectionTests(unittest.TestCase):
    def test_dump_semantics_are_merged_with_carrier_anchors(self):
        graph = {
            "graph": {"function": [{"name": "kernel"}]},
            "nodes": [
                {
                    "id": 0,
                    "type": 0,
                    "text": "call",
                    "function": 0,
                    "block": 0,
                    "features": {
                        "full_text": [
                            'call void @llvm.sideeffect() [ "xlx_array_partition"(%weights, i32 2) ]'
                        ]
                    },
                },
                {
                    "id": 1,
                    "type": 1,
                    "text": "i32*",
                    "function": 0,
                    "block": 0,
                    "features": {"full_text": ["%weights = alloca i32*"]},
                },
            ],
            "links": [
                {"source": 1, "target": 0, "flow": 1, "position": 0}
            ],
        }
        dump = (
            "/tmp/source.cpp:12:3: warning: HLS pragma dump "
            "PragmaType=ARRAY_PARTITION_XLX_SEP_ "
            "PragmaFunction=kernel_XLX_SEP_ "
            "PragmaOptions=variable=weights type=cyclic factor=4 dim=1 "
            "[-Wdump-hls-pragmas]\n"
        )

        with tempfile.TemporaryDirectory() as temp:
            graph_path = Path(temp) / "graph.json"
            dump_path = Path(temp) / "pragmas.log"
            graph_path.write_text(json.dumps(graph))
            dump_path.write_text(dump)

            stats = inject_vitis_pragmas(graph_path, dump_path)
            injected = json.loads(graph_path.read_text())
            pragma_nodes = [
                node for node in injected["nodes"] if node["type"] == 3
            ]

            self.assertEqual(len(pragma_nodes), 1)
            self.assertEqual(stats["carrier_pragmas_matched"], 1)
            self.assertEqual(stats["carrier_pragmas_injected"], 0)
            features = pragma_nodes[0]["features"]
            self.assertEqual(features["schema_version"], ["2"])
            self.assertEqual(
                json.loads(features["arguments_json"][0]),
                {
                    "_carrier_arg_1": ["2"],
                    "dim": ["1"],
                    "factor": ["4"],
                    "type": ["cyclic"],
                    "variable": ["weights"],
                },
            )
            self.assertEqual(features["anchor_reason"], ["llvm.sideeffect"])
            pragma_id = pragma_nodes[0]["id"]
            pragma_targets = {
                link["target"]
                for link in injected["links"]
                if link["flow"] == 3 and link["source"] == pragma_id
            }
            self.assertEqual(pragma_targets, {0, 1})

            # Reinjection replaces, rather than duplicates, generated nodes.
            inject_vitis_pragmas(graph_path, dump_path)
            reinjected = json.loads(graph_path.read_text())
            self.assertEqual(
                sum(node["type"] == 3 for node in reinjected["nodes"]), 1
            )

    def test_unmatched_dump_record_is_retained_as_audit_metadata(self):
        graph = {"nodes": [], "links": []}
        dump = (
            "/tmp/source.cpp:1:1: warning: HLS pragma dump "
            "PragmaType=DATAFLOW_XLX_SEP_ PragmaFunction=missing_XLX_SEP_ "
            "PragmaOptions=disable_start_propagation [-Wdump-hls-pragmas]\n"
        )

        with tempfile.TemporaryDirectory() as temp:
            graph_path = Path(temp) / "graph.json"
            dump_path = Path(temp) / "pragmas.log"
            graph_path.write_text(json.dumps(graph))
            dump_path.write_text(dump)

            stats = inject_vitis_pragmas(graph_path, dump_path)
            injected = json.loads(graph_path.read_text())

            self.assertEqual(stats["pragmas_unmatched"], 1)
            self.assertEqual(injected["nodes"], [])
            self.assertEqual(injected["links"], [])
            unmatched = injected["pragma_injection"]["unmatched_records"]
            self.assertEqual(len(unmatched), 1)
            self.assertEqual(unmatched[0]["directive"], "dataflow")
            self.assertEqual(
                unmatched[0]["arguments"],
                {"disable_start_propagation": ["true"]},
            )


if __name__ == "__main__":
    unittest.main()
