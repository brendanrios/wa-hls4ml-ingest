"""
config.py
---------
Central configuration: all filesystem paths and external tool commands live here.
Change tool paths/flags in ONE place without touching pipeline logic.

Load with:
    cfg = Config.from_file("config.json")
or use defaults:
    cfg = Config()
"""

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    # -----------------------------------------------------------------------
    # Root data directory
    # -----------------------------------------------------------------------
    data_dir: str = "./data"

    # -----------------------------------------------------------------------
    # External tool paths  ← change these to point at your actual binaries
    # -----------------------------------------------------------------------

    # Clang used for LLVM IR emission.
    # Swap to Vitis's clang or Bambu's clang by changing this one field.
    clang_binary: str = "clang++-16"

    # ProGraML IR-to-graph binary (your custom build).
    # If using the Python library instead, set to None and flip use_programl_python=True.
    programl_binary: Optional[str] = "/home/brend/projects/ir_parsing/ProGraML/bazel-bin/programl/bin/llvm2graph-16"          # e.g. "/usr/local/bin/llvm2graph"
    programl_to_json_binary: Optional[str] = "/home/brend/projects/ir_parsing/ProGraML/bazel-bin/programl/bin/graph2json"  # e.g. "/usr/local/bin/graph2json"
    use_programl_python: bool = False               # fallback: use `import programl`

    # -----------------------------------------------------------------------
    # Clang flags  ← add/remove include paths, optimization flags, etc.
    # -----------------------------------------------------------------------
    clang_flags: list = field(default_factory=lambda: [
        "-S",
        "-emit-llvm",
    ])

    # Source file inside each extracted project to compile.
    # Most HLS4ML projects use this path; override if needed.
    hls_source_file: str = "firmware/myproject.cpp"

    # Output filename for the emitted LLVM IR (placed inside project dir).
    ll_output_filename: str = "myproject.ll"

    # -----------------------------------------------------------------------
    # HuggingFace dataset
    # -----------------------------------------------------------------------
    hf_base_url: str = (
        "https://huggingface.co/datasets/fastmachinelearning/"
        "wa-hls4ml-projects/resolve/main"
    )

    # -----------------------------------------------------------------------
    # Processing options
    # -----------------------------------------------------------------------

    # How many projects to process in parallel within one archive.
    num_workers: int = 4

    # Whether to delete tarballs after extraction.
    delete_tarballs_after_extract: bool = False

    # Whether to delete extracted C++ source after compilation.
    delete_source_after_compile: bool = False

    # Whether to delete .ll files after graphing.
    delete_ll_after_graph: bool = False

    # -----------------------------------------------------------------------
    # Derived path properties (computed, not stored)
    # -----------------------------------------------------------------------

    @property
    def registry_path(self) -> Path:
        return Path(self.data_dir) / "registry.json"

    @property
    def manifests_dir(self) -> Path:
        return Path(self.data_dir) / "manifests"

    @property
    def graphs_dir(self) -> Path:
        return Path(self.data_dir) / "graphs"

    @property
    def cache_dir(self) -> Path:
        return Path(self.data_dir) / "cache"

    @property
    def tarballs_dir(self) -> Path:
        return self.cache_dir / "tarballs"

    @property
    def extracted_dir(self) -> Path:
        return self.cache_dir / "extracted"

    def graphs_path_for(self, type_: str, n: int) -> Path:
        return self.graphs_dir / type_ / f"archive_{n}"

    def tarball_path_for(self, type_: str, n: int) -> Path:
        return self.tarballs_dir / type_ / f"archive_{n}.tar.gz"

    def extract_path_for(self, type_: str, n: int) -> Path:
        return self.extracted_dir / type_ / f"archive_{n}"

    def archive_url(self, type_: str, n: int) -> str:
        return f"{self.hf_base_url}/{type_}/{type_}_archive_{n}.tar.gz"

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def to_file(self, path: str):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_file(cls, path: str) -> "Config":
        with open(path) as f:
            data = json.load(f)
        # Strip derived properties if accidentally serialized
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def ensure_dirs(self):
        """Create all required directories."""
        for d in [
            self.graphs_dir,
            self.tarballs_dir,
            self.extracted_dir,
            self.manifests_dir,
        ]:
            Path(d).mkdir(parents=True, exist_ok=True)