import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from wa_hls4ml_ingest.pipeline.downloader import extract_inner_source
from wa_hls4ml_ingest.pipeline.model_ir import materialize_model_ir


class ModelIrRetentionTests(unittest.TestCase):
    def test_future_extraction_retains_minimal_self_contained_model_ir(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = root / "archive/kernel"
            (project / "firmware/weights").mkdir(parents=True)
            (project / "firmware/myproject.cpp").write_text("int myproject() { return 0; }\n")
            (project / "firmware/weights/w.h").write_text("int w[1] = {1};\n")
            (project / "firmware/weights/w.txt").write_text("1\n")
            (project / "hls4ml_config.yml").write_text(
                "ProjectName: myproject\n"
                "KerasModel: !keras_model '/missing/original/keras_model.h5'\n"
            )
            model_bytes = b"synthetic-hdf5-model" * 100
            (project / "keras_model.h5").write_bytes(model_bytes)
            generated = project / "hls4ml_prj/solution1/syn/report"
            generated.mkdir(parents=True)
            (generated / "large.bin").write_bytes(b"x" * 4096)
            archive = root / "kernel.tar.gz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(project, arcname="kernel")

            retained, _ = extract_inner_source(
                archive, root / "retained", retain_model_ir=True
            )

            self.assertTrue((retained / "firmware/weights/w.h").is_file())
            self.assertFalse((retained / "firmware/weights/w.txt").exists())
            self.assertFalse((retained / "hls4ml_prj").exists())
            manifest = json.loads((retained / "model_ir/manifest.json").read_text())
            self.assertEqual(manifest["original_name"], "keras_model.h5")
            self.assertEqual(manifest["original_bytes"], len(model_bytes))

            materialized = materialize_model_ir(retained, root / "materialized")
            self.assertEqual((materialized / "keras_model.h5").read_bytes(), model_bytes)
            config = (materialized / "hls4ml_config.yml").read_text()
            self.assertIn(str(materialized / "keras_model.h5"), config)


if __name__ == "__main__":
    unittest.main()
