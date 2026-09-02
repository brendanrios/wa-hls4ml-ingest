import tempfile
import unittest
from pathlib import Path

from wa_hls4ml_ingest.pipeline.config import Config
from wa_hls4ml_ingest.pipeline.downloader import download_archive
from wa_hls4ml_ingest.pipeline.registry import Registry


class DownloaderStateTests(unittest.TestCase):
    def test_ready_registry_with_missing_cache_requires_explicit_download(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(data_dir=temp)
            registry = Registry(Path(temp) / "registry.json")
            registry.register_archive("2layer", 1)
            registry.update_archive(
                "2layer",
                1,
                status="READY",
                tarball_path=None,
            )

            with self.assertRaisesRegex(FileNotFoundError, "--force-download"):
                download_archive("2layer", 1, cfg, registry)

    def test_downloads_can_be_disabled_by_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = Config(data_dir=temp, allow_downloads=False)
            registry = Registry(Path(temp) / "registry.json")
            registry.register_archive("2layer", 1)

            with self.assertRaisesRegex(FileNotFoundError, "disabled"):
                download_archive("2layer", 1, cfg, registry, force=True)


if __name__ == "__main__":
    unittest.main()
