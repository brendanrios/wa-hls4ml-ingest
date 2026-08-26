import tempfile
import unittest
from pathlib import Path

from wa_hls4ml_ingest.cli.cli import (
    find_label_jsons,
    parse_types,
    resolve_archives,
)
from wa_hls4ml_ingest.pipeline.config import Config
from wa_hls4ml_ingest.pipeline.force import ForceOptions
from wa_hls4ml_ingest.pipeline.registry import KERNEL_TYPES, Registry


class CliSelectionTests(unittest.TestCase):
    def test_label_directory_is_scanned_recursively(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            nested = root / "nested"
            nested.mkdir()
            first = root / "2layer_labels.json"
            second = nested / "wa_2layer_archive.json"
            other_type = nested / "conv1d_labels.json"
            ignored = nested / "notes.txt"
            first.write_text("{}")
            second.write_text("{}")
            other_type.write_text("{}")
            ignored.write_text("not labels")

            self.assertEqual(
                find_label_jsons([str(root)], "2layer"),
                [str(first), str(second)],
            )

    def test_force_options_select_the_earliest_required_artifact(self):
        self.assertEqual(ForceOptions().start_stage, "source")
        self.assertEqual(ForceOptions(compile=True).start_stage, "source")
        self.assertEqual(ForceOptions(graph=True).start_stage, "graph")
        self.assertEqual(
            ForceOptions(graph=True, label=True).start_stage, "graph"
        )
        self.assertEqual(ForceOptions(label=True).start_stage, "label")

    def test_accepts_multiple_kernel_types(self):
        self.assertEqual(
            parse_types(["2layer", "conv1d", "dense_resource"]),
            ["2layer", "conv1d", "dense_resource"],
        )

    def test_all_includes_every_dataset_kernel(self):
        self.assertEqual(parse_types(["all"]), KERNEL_TYPES)
        self.assertIn("rule4ml", KERNEL_TYPES)

    def test_all_archives_for_regraph_comes_from_retained_llvm(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(data_dir=temp)
            registry = Registry(Path(temp) / "registry.json")
            for archive in (1, 4):
                ll_dir = cfg.ll_archive_dir_for("2layer", archive)
                ll_dir.mkdir(parents=True)
                (ll_dir / f"project-{archive}.ll").write_text("; LLVM\n")

            self.assertEqual(
                resolve_archives("all", "2layer", cfg, registry, "graph"),
                [1, 4],
            )


if __name__ == "__main__":
    unittest.main()
