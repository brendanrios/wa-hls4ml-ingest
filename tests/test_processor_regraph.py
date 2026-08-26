import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wa_hls4ml_ingest.pipeline.config import Config
from wa_hls4ml_ingest.pipeline.force import ForceOptions
from wa_hls4ml_ingest.pipeline.processor import process_archive
from wa_hls4ml_ingest.pipeline.registry import Registry


class ProcessorRegraphTests(unittest.TestCase):
    def test_force_regraph_uses_retained_ir_without_download_or_source_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(data_dir=temp, num_workers=1)
            registry = Registry(Path(temp) / "registry.json")
            registry.register_archive("2layer", 1)
            registry.update_archive(
                "2layer", 1, status="READY", tarball_path=None, extract_dir=None
            )

            project_name = "project-a"
            project_dir = cfg.source_path_for("2layer", 1, project_name)
            (project_dir / "firmware").mkdir(parents=True)
            (project_dir / "firmware/myproject.cpp").write_text(
                "void myproject() {}\n"
            )
            (project_dir / "hls4ml_config.yml").write_text(
                "ProjectName: myproject\n"
            )
            ll_path = cfg.ll_path_for("2layer", 1, project_name)
            dump_path = cfg.pragma_dump_path_for("2layer", 1, project_name)
            ll_path.parent.mkdir(parents=True)
            ll_path.write_text("; retained LLVM\n")
            dump_path.write_text("retained pragma dump\n")
            unrelated_graph = (
                cfg.graphs_path_for("2layer", 1) / "unrelated.json"
            )
            unrelated_graph.parent.mkdir(parents=True)
            unrelated_graph.write_text("{}")
            retained_label = {"lut": 10.0, "ff": 20.0}
            registry.register_project("2layer", 1, project_name)
            registry.update_project(
                "2layer",
                1,
                project_name,
                status="READY",
                project_dir=str(project_dir),
                ll_path=str(ll_path),
                label=retained_label,
            )

            def fake_graph(
                type_,
                n,
                name,
                retained_ll,
                output_dir,
                cfg_,
                registry_,
                force=False,
                label=None,
            ):
                self.assertEqual((type_, n, name), ("2layer", 1, project_name))
                self.assertEqual(retained_ll, ll_path.resolve())
                self.assertTrue(force)
                output_dir.mkdir(parents=True, exist_ok=True)
                graph_path = output_dir / f"{name}.json"
                graph = {"nodes": [], "links": []}
                if label is not None:
                    graph["labels"] = label
                graph_path.write_text(json.dumps(graph))
                return graph_path

            with (
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.download_archive",
                    side_effect=AssertionError("download must not run"),
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.extract_outer_archive",
                    side_effect=AssertionError("outer extraction must not run"),
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.extract_inner_archive",
                    side_effect=AssertionError("inner extraction must not run"),
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.compile_project_to_ll",
                    side_effect=AssertionError("compilation must not run"),
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.graph_project",
                    side_effect=fake_graph,
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.attach_label_to_graph",
                    side_effect=AssertionError(
                        "new graph must not be rewritten to attach its label"
                    ),
                ),
            ):
                summary = process_archive(
                    "2layer",
                    1,
                    cfg,
                    registry,
                    force=ForceOptions(graph=True),
                )

            self.assertEqual(summary, {
                "total": 1,
                "ready": 1,
                "failed": 0,
                "skipped": 0,
            })
            project = registry.get_project("2layer", 1, project_name)
            self.assertEqual(project["ll_path"], str(ll_path.resolve()))
            self.assertEqual(project["status"], "READY")
            graph_path = (
                cfg.graphs_path_for("2layer", 1) / f"{project_name}.json"
            )
            self.assertTrue(graph_path.is_file())
            self.assertEqual(
                json.loads(graph_path.read_text())["labels"], retained_label
            )
            self.assertTrue(unrelated_graph.is_file())


if __name__ == "__main__":
    unittest.main()
