import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from wa_hls4ml_ingest.pipeline.config import Config
from wa_hls4ml_ingest.pipeline.downloader import extract_inner_source
from wa_hls4ml_ingest.pipeline.processor import (
    _process_projects,
    _retain_project_source,
    process_archive,
)
from wa_hls4ml_ingest.pipeline.force import ForceOptions
from wa_hls4ml_ingest.pipeline.labels import LabelStore
from wa_hls4ml_ingest.pipeline.reconstruct import reconstruct_registry
from wa_hls4ml_ingest.pipeline.registry import Registry


def _make_project(root: Path, name: str = "kernel") -> Path:
    project = root / name
    firmware = project / "firmware"
    (firmware / "weights").mkdir(parents=True)
    (firmware / "myproject.cpp").write_text('#include "parameters.h"\n')
    (firmware / "parameters.h").write_text("#pragma once\n")
    (firmware / "weights" / "w.h").write_text("int w[1] = {1};\n")
    (firmware / "weights" / "w.txt").write_text("1\n")
    (project / "hls4ml_config.yml").write_text("ProjectName: kernel\n")
    (project / "vitis_hls.log").write_text("large disposable output\n")
    return project


def _complete_label() -> dict[str, float]:
    return {
        "lut": 1.0,
        "ff": 2.0,
        "dsp": 3.0,
        "bram": 4.0,
        "cycles_max": 5.0,
        "interval_max": 6.0,
    }


class SourceRetentionTests(unittest.TestCase):
    def test_inner_archive_extracts_only_compact_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = _make_project(root / "archive")
            ignored = project / "hls4ml_prj/solution1/syn/report"
            ignored.mkdir(parents=True)
            (ignored / "large-output.bin").write_bytes(b"x" * 1024 * 1024)
            archive = root / "project.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(project, arcname=project.name)

            destination, kernel_name = extract_inner_source(
                archive,
                root / "retained/project-id",
            )

            self.assertEqual(kernel_name, "kernel")
            self.assertTrue((destination / "firmware/myproject.cpp").is_file())
            self.assertTrue((destination / "hls4ml_config.yml").is_file())
            self.assertFalse((destination / "hls4ml_prj").exists())
            self.assertFalse((destination / "vitis_hls.log").exists())

    def test_snapshot_keeps_complete_firmware_and_config_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(data_dir=str(root / "data"))
            project = _make_project(root / "extracted")

            retained = _retain_project_source(
                "conv1d", 1, "project-a", project, cfg
            )

            self.assertEqual(
                retained, cfg.source_path_for("conv1d", 1, "project-a").resolve()
            )
            self.assertTrue((retained / "hls4ml_config.yml").is_file())
            self.assertTrue((retained / "firmware/weights/w.h").is_file())
            self.assertTrue((retained / "firmware/weights/w.txt").is_file())
            self.assertFalse((retained / "vitis_hls.log").exists())

    def test_compile_retry_uses_retained_source_without_download(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data_dir=str(root / "data"),
                num_workers=1,
                delete_source_after_compile=True,
            )
            cfg.ensure_dirs()
            registry = Registry(cfg.registry_path)
            registry.register_archive("conv1d", 1)
            retained = _retain_project_source(
                "conv1d",
                1,
                "project-a",
                _make_project(root / "original"),
                cfg,
            )
            registry.register_project("conv1d", 1, "project-a")
            registry.update_project(
                "conv1d", 1, "project-a", project_dir=str(retained)
            )

            def fake_compile(type_, n, name, project_dir, cfg_, registry_, force=False):
                self.assertEqual(project_dir, retained)
                ll = cfg_.ll_path_for(type_, n, name)
                ll.parent.mkdir(parents=True, exist_ok=True)
                ll.write_text("; LLVM\n")
                cfg_.pragma_dump_path_for(type_, n, name).write_text("dump\n")
                registry_.update_project(
                    type_, n, name, status="COMPILED", ll_path=str(ll)
                )
                return ll

            def fake_graph(
                type_, n, name, ll, output, cfg_, registry_, force=False,
                label=None,
            ):
                graph = output / f"{name}.json"
                graph.parent.mkdir(parents=True, exist_ok=True)
                data = {"nodes": [], "links": []}
                if label is not None:
                    data["labels"] = label
                graph.write_text(json.dumps(data))
                registry_.update_project(
                    type_, n, name, status="GRAPHED", graph_path=str(graph)
                )
                return graph

            with (
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.download_archive",
                    side_effect=AssertionError("download must not run"),
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.compile_project_to_ll",
                    side_effect=fake_compile,
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor.graph_project",
                    side_effect=fake_graph,
                ),
            ):
                result = process_archive("conv1d", 1, cfg, registry)

            self.assertEqual(result["ready"], 1)
            self.assertEqual(
                registry.get_project("conv1d", 1, "project-a")["project_dir"],
                str(retained),
            )

    def test_registry_reconstruction_prefers_compact_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(data_dir=str(root / "data"))
            extracted = _make_project(
                cfg.extract_path_for("conv1d", 1) / "projects"
            )
            retained = _retain_project_source(
                "conv1d", 1, "kernel", extracted, cfg
            )

            rebuilt = reconstruct_registry(cfg, dry_run=True, verbose=False)

            project = rebuilt["projects"]["conv1d__1__kernel"]
            self.assertEqual(project["project_dir"], str(retained))

    def test_unlabeled_project_is_retained_without_processing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data_dir=str(root / "data"),
                num_workers=1,
                delete_source_after_compile=True,
            )
            cfg.ensure_dirs()
            registry = Registry(cfg.registry_path)
            registry.register_archive("conv2d", 1)
            project = _make_project(root / "extracted")

            with patch(
                "wa_hls4ml_ingest.pipeline.processor._process_project_artifacts",
                side_effect=AssertionError("unlabeled project must not be processed"),
            ):
                result = _process_projects(
                    type_="conv2d",
                    n=1,
                    project_refs=[project],
                    start_stage="source",
                    extract_dir=root / "extracted",
                    output_dir=cfg.graphs_path_for("conv2d", 1),
                    cfg=cfg,
                    registry=registry,
                    label_store=LabelStore.from_dict({}),
                    force=ForceOptions(),
                )

            retained = cfg.source_path_for("conv2d", 1, "kernel")
            self.assertTrue((retained / "firmware/myproject.cpp").is_file())
            self.assertEqual(result["skipped"], 1)
            self.assertEqual(
                registry.get_project("conv2d", 1, "kernel")["status"],
                "INVALID",
            )

    def test_already_retained_unlabeled_skip_does_not_rewrite_registry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data_dir=str(root / "data"),
                num_workers=1,
                delete_source_after_compile=True,
            )
            cfg.ensure_dirs()
            registry = Registry(cfg.registry_path)
            registry.register_archive("conv2d", 1)
            retained = _retain_project_source(
                "conv2d",
                1,
                "kernel",
                _make_project(root / "extracted"),
                cfg,
            )
            registry.register_project("conv2d", 1, "kernel")
            registry.update_project(
                "conv2d",
                1,
                "kernel",
                project_dir=str(retained),
                status="INVALID",
            )
            save_count = 0
            real_save = registry._save

            def counting_save():
                nonlocal save_count
                save_count += 1
                return real_save()

            with (
                patch.object(registry, "_save", side_effect=counting_save),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor._process_project_artifacts",
                    side_effect=AssertionError(
                        "unlabeled project must not be processed"
                    ),
                ),
            ):
                result = _process_projects(
                    type_="conv2d",
                    n=1,
                    project_refs=[retained],
                    start_stage="source",
                    extract_dir=root / "extracted",
                    output_dir=cfg.graphs_path_for("conv2d", 1),
                    cfg=cfg,
                    registry=registry,
                    label_store=LabelStore.from_dict({}),
                    force=ForceOptions(),
                )

            self.assertEqual(result["skipped"], 1)
            self.assertEqual(save_count, 0)
            self.assertTrue((retained / "firmware/myproject.cpp").is_file())

    def test_single_worker_processes_each_project_before_preparing_next(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data_dir=str(root / "data"),
                num_workers=1,
                delete_source_after_compile=False,
            )
            cfg.ensure_dirs()
            registry = Registry(cfg.registry_path)
            registry.register_archive("3layer", 1)
            projects = [
                _make_project(root, "project-a"),
                _make_project(root, "project-b"),
            ]

            events = []

            def fake_resolve(*, rec, inner_tarball, extract_dir, force):
                events.append(f"prepare:{inner_tarball.name}")
                return inner_tarball

            def fake_process(task):
                events.append(f"process:{task['project_name']}")
                return {
                    "project_name": task["project_name"],
                    "ll_path": task["ll_path"],
                    "graph_path": str(
                        cfg.graphs_path_for("3layer", 1)
                        / f"{task['project_name']}.json"
                    ),
                    "status": "READY",
                    "label": task["label"],
                    "elapsed_seconds": 0.0,
                }

            labels = LabelStore.from_dict(
                {project.name: _complete_label() for project in projects}
            )
            with (
                patch(
                    "wa_hls4ml_ingest.pipeline.processor._resolve_project_dir",
                    side_effect=fake_resolve,
                ),
                patch(
                    "wa_hls4ml_ingest.pipeline.processor._process_project_artifacts",
                    side_effect=fake_process,
                ),
            ):
                result = _process_projects(
                    type_="3layer",
                    n=1,
                    project_refs=projects,
                    start_stage="source",
                    extract_dir=root / "extracted",
                    output_dir=cfg.graphs_path_for("3layer", 1),
                    cfg=cfg,
                    registry=registry,
                    label_store=labels,
                    force=ForceOptions(),
                )

            self.assertEqual(result["ready"], 2)
            self.assertEqual(
                events,
                [
                    "prepare:project-a",
                    "process:project-a",
                    "prepare:project-b",
                    "process:project-b",
                ],
            )
            for project in projects:
                retained = cfg.source_path_for("3layer", 1, project.name)
                self.assertTrue((retained / "firmware").is_dir())
                self.assertTrue((retained / "hls4ml_config.yml").is_file())
                self.assertFalse((retained / "vitis_hls.log").exists())

    def test_process_workers_return_results_to_parent_registry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data_dir=str(root / "data"),
                num_workers=2,
                delete_source_after_compile=False,
            )
            cfg.ensure_dirs()
            registry = Registry(cfg.registry_path)
            registry.register_archive("3layer", 1)
            projects = [root / "project-a", root / "project-b"]
            labels = {}

            for project in projects:
                _make_project(project.parent, project.name)
                labels[project.name] = _complete_label()
                ll_path = cfg.ll_path_for("3layer", 1, project.name)
                ll_path.parent.mkdir(parents=True, exist_ok=True)
                ll_path.write_text("; retained LLVM\n")
                graph_path = (
                    cfg.graphs_path_for("3layer", 1) / f"{project.name}.json"
                )
                graph_path.parent.mkdir(parents=True, exist_ok=True)
                graph_path.write_text(json.dumps({"nodes": [], "links": []}))

            result = _process_projects(
                type_="3layer",
                n=1,
                project_refs=projects,
                start_stage="source",
                extract_dir=root / "extracted",
                output_dir=cfg.graphs_path_for("3layer", 1),
                cfg=cfg,
                registry=registry,
                label_store=LabelStore.from_dict(labels),
                force=ForceOptions(),
            )

            self.assertEqual(result["ready"], 2)
            for project in projects:
                record = registry.get_project("3layer", 1, project.name)
                self.assertEqual(record["status"], "READY")
                graph = json.loads(Path(record["graph_path"]).read_text())
                self.assertEqual(graph["labels"], _complete_label())


if __name__ == "__main__":
    unittest.main()
