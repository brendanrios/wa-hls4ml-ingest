import json
import tempfile
import unittest
from pathlib import Path

from wa_hls4ml_ingest.pipeline.config import Config


class ConfigTests(unittest.TestCase):
    def test_vitis_canonicalization_is_forwarded_to_core(self):
        config = Config(
            llvm_canonicalization_passes="sroa,mem2reg",
            llvm_opt_binary="/tools/opt-16",
            llvm_analysis_triple="x86_64-unknown-linux-gnu",
        ).preprocessing_config()
        self.assertEqual(
            config.ir_transforms,
            [{
                "name": "llvm_opt",
                "options": {
                    "passes": "sroa,mem2reg",
                    "binary": "/tools/opt-16",
                    "analysis_triple": "x86_64-unknown-linux-gnu",
                    "timeout_seconds": 360,
                },
            }],
        )

    def test_bambu_does_not_receive_vitis_canonicalization(self):
        config = Config(backend="bambu").preprocessing_config()
        self.assertEqual(config.ir_transforms, [])

    def test_natural_loop_enrichment_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            Config(enrich_natural_loops=True).preprocessing_config()

    def test_unknown_configuration_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            path.write_text(json.dumps({"not_a_setting": True}))
            with self.assertRaisesRegex(ValueError, "not_a_setting"):
                Config.from_file(path)


if __name__ == "__main__":
    unittest.main()
