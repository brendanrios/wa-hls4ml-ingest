import json
import tempfile
import unittest
from pathlib import Path

from wa_hls4ml_ingest.pipeline.labels import LabelStore


class LabelStoreTests(unittest.TestCase):
    def test_retains_causal_synthesis_context(self):
        with tempfile.TemporaryDirectory() as temp:
            split_dir = Path(temp) / "train"
            split_dir.mkdir()
            path = split_dir / "labels.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "meta_data": {"artifacts_file": "sample.tar.gz"},
                            "resource_report": {
                                "lut": "10",
                                "ff": "20",
                                "dsp": "1",
                                "bram": "2",
                            },
                            "latency_report": {
                                "cycles_max": "100",
                                "interval_max": "10",
                                "target_clock": "5.0",
                            },
                            "target_part": "xcu250-figd2104-2L-e",
                            "vivado_version": "2023.2",
                            "hls4ml_version": "0.8.1",
                        }
                    ]
                )
            )

            label = LabelStore.from_json(str(path)).get("sample")

        self.assertEqual(label["target_part"], "xcu250-figd2104-2L-e")
        self.assertEqual(label["vivado_version"], "2023.2")
        self.assertEqual(label["hls4ml_version"], "0.8.1")
        self.assertEqual(label["backend"], "vitis")
        self.assertEqual(label["dataset_split"], "train")
        self.assertEqual(label["target_clock"], 5.0)


if __name__ == "__main__":
    unittest.main()
