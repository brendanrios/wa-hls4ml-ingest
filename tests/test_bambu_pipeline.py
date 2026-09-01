import tempfile
import unittest
from pathlib import Path

from wa_hls4ml_ingest.pipeline.bambu_processor import discover_vitis_archives
from wa_hls4ml_ingest.pipeline.bambu_project import find_model
from wa_hls4ml_ingest.pipeline.bambu_synthesis import parse_bambu_results
from wa_hls4ml_ingest.pipeline.config import Config


class BambuConfigTests(unittest.TestCase):
    def test_backend_view_has_a_separate_matching_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = Config(
                data_dir=str(root / "vitis"),
                bambu_data_dir=str(root / "bambu"),
            )
            bambu = cfg.for_bambu()
            self.assertEqual(bambu.backend, "bambu")
            self.assertEqual(bambu.graphs_dir, root / "bambu" / "graphs")
            self.assertEqual(bambu.ll_dir, root / "bambu" / "ll")
            self.assertEqual(bambu.source_dir, root / "bambu" / "source")
            self.assertEqual(cfg.source_dir, root / "vitis" / "source")

    def test_rejects_equal_or_nested_data_roots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                Config(data_dir=str(root), bambu_data_dir=str(root)).for_bambu()
            with self.assertRaises(ValueError):
                Config(
                    data_dir=str(root), bambu_data_dir=str(root / "bambu")
                ).for_bambu()

    def test_discovers_only_retained_source_archives(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(data_dir=temp, bambu_data_dir=str(Path(temp).parent / "other"))
            for number in (1, 7):
                project = cfg.source_archive_dir_for("2layer", number) / "uuid"
                project.mkdir(parents=True)
            (cfg.source_dir / "2layer" / "archive_bad").mkdir(parents=True)
            self.assertEqual(discover_vitis_archives("2layer", cfg), [1, 7])


class BambuRecoveryTests(unittest.TestCase):
    def test_finds_compressed_retained_model(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            model = project / "model_ir/keras_model.keras.gz"
            model.parent.mkdir()
            model.write_bytes(b"model")
            self.assertEqual(find_model(project), model)

    def test_legacy_snapshot_error_explains_required_bundle(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(FileNotFoundError, "Legacy retained snapshots"):
                find_model(Path(temp))


class BambuReportTests(unittest.TestCase):
    def test_normalizes_resource_and_timing_labels(self):
        xml = """\
<application version="ginevra2">
  <resources SLICE_LUTS="123" REGISTERS="456" DSPS="7" BRAMS="8" />
  <evaluation MIN_CYCLES="10" MAX_CYCLES="12" CLOCK_PERIOD="5.0" />
</application>
"""
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "bambu_results.xml"
            report.write_text(xml)
            label = parse_bambu_results(report)
        self.assertEqual(label["backend"], "bambu")
        self.assertEqual(label["timing_label_schema"], "post_logic_targets_v1")
        self.assertEqual(label["lut"], 123.0)
        self.assertEqual(label["ff"], 456.0)
        self.assertEqual(label["dsp"], 7.0)
        self.assertEqual(label["bram"], 8.0)
        self.assertEqual(label["cycles_min"], 10.0)
        self.assertEqual(label["cycles_max"], 12.0)
        self.assertNotIn("interval_max", label)

    def test_keeps_simulation_and_hls_timing_out_of_target_keys(self):
        xml = """\
<application>
  <resources SLICE_LUTS="1" REGISTERS="2" DSPS="0" BRAMS="0" />
  <evaluation CYCLES="20" />
  <timing><simulation><run>999</run><run>1001</run></simulation></timing>
  <hls_results><function name="myproject" function_ii="3" /></hls_results>
</application>
"""
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "bambu_results.xml"
            report.write_text(xml)
            label = parse_bambu_results(report)
        self.assertEqual(label["cycles_min"], 20.0)
        self.assertEqual(label["cycles_max"], 20.0)
        self.assertNotIn("interval_min", label)
        self.assertNotIn("interval_max", label)
        self.assertEqual(label["rtl_simulation_cycles_min"], 999.0)
        self.assertEqual(label["rtl_simulation_cycles_max"], 1001.0)
        self.assertEqual(label["hls_schedule_ii_min"], 3.0)
        self.assertEqual(label["timing_target_source"], "post_logic_evaluation")

    def test_accepts_ii_only_from_post_logic_evaluation(self):
        xml = """\
<application>
  <resources SLICE_LUTS="1" REGISTERS="2" DSPS="0" BRAMS="0" />
  <evaluation CYCLES="20" MIN_II="2" MAX_II="4" />
</application>
"""
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "bambu_results.xml"
            report.write_text(xml)
            label = parse_bambu_results(report)
        self.assertEqual(label["interval_min"], 2.0)
        self.assertEqual(label["interval_max"], 4.0)

    def test_uses_simulation_cycles_when_flow_report_has_no_cycle_targets(self):
        xml = """\
<application>
  <resources LUTS="11" REGISTERS="2" DSPS="0" BRAMS="1" />
  <timing><simulation><run>11139</run><run>11139</run></simulation></timing>
</application>
"""
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "bambu_results.xml"
            report.write_text(xml)
            label = parse_bambu_results(report)
        self.assertEqual(label["cycles_min"], 11139.0)
        self.assertEqual(label["cycles_max"], 11139.0)
        self.assertEqual(label["cycles_label_source"], "rtl_simulation")

    def test_parses_flat_evaluation_report_schema(self):
        xml = """\
<bambu_results bambu_version="PandA 2024.10">
  <SLICE_LUTS value="67"/><REGISTERS value="3"/>
  <DSPS value="0"/><BRAMS value="0"/><CYCLES value="2"/>
  <PERIOD value="2.192"/>
</bambu_results>
"""
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "bambu_results.xml"
            report.write_text(xml)
            label = parse_bambu_results(report)
        self.assertEqual(label["lut"], 67.0)
        self.assertEqual(label["cycles_min"], 2.0)
        self.assertEqual(label["estimated_clock"], 2.192)
        self.assertEqual(label["bambu_version"], "PandA 2024.10")

    def test_fails_loudly_instead_of_inventing_missing_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "bambu_results.xml"
            report.write_text("<application><resources REGISTERS='2'/></application>")
            with self.assertRaisesRegex(RuntimeError, "required label fields"):
                parse_bambu_results(report)


if __name__ == "__main__":
    unittest.main()
