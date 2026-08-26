"""Runtime configuration for the Vitis hls4ml dataset pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Config:
    data_dir: str = "./data"
    backend: str = "vitis"

    # Vitis HLS compilation and LLVM 16 normalization.
    vitis_root: str = "/opt/Xilinx/2025.2/Vitis"
    vitis_clang_binary: str = "/opt/Xilinx/2025.2/lnx64/tools/clang-16/bin/clang"
    vitis_target: str = "fpga64-xilinx-linux-gnu"
    vitis_timeout_seconds: int = 360
    bambu_clang_binary: str = "clang-16"

    # ProGraML LLVM 16 binaries.
    programl_binary: str = "/home/brend/projects/ir_parsing/ProGraML/bazel-bin/programl/bin/llvm2graph-16"
    programl_to_json_binary: str = "/home/brend/projects/ir_parsing/ProGraML/bazel-bin/programl/bin/graph2json"

    hls_source_file: str = "firmware/myproject.cpp"
    hf_base_url: str = (
        "https://huggingface.co/datasets/fastmachinelearning/"
        "wa-hls4ml-projects/resolve/main"
    )
    num_workers: int = 8
    delete_tarballs_after_extract: bool = True
    delete_source_after_compile: bool = True
    delete_ll_after_graph: bool = False
    retain_model_ir: bool = True

    @property
    def registry_path(self) -> Path:
        return Path(self.data_dir) / "registry.json"

    @property
    def manifests_dir(self) -> Path:
        return Path(self.data_dir) / "manifests"

    @property
    def ll_dir(self) -> Path:
        return Path(self.data_dir) / "ll"

    @property
    def graphs_dir(self) -> Path:
        return Path(self.data_dir) / "graphs"

    @property
    def cache_dir(self) -> Path:
        return Path(self.data_dir) / "cache"

    @property
    def source_dir(self) -> Path:
        """Compact, durable hls4ml project sources needed by later stages."""
        return Path(self.data_dir) / "source"

    @property
    def tarballs_dir(self) -> Path:
        return self.cache_dir / "tarballs"

    @property
    def extracted_dir(self) -> Path:
        return self.cache_dir / "extracted"

    def graphs_path_for(self, type_: str, n: int) -> Path:
        return self.graphs_dir / type_ / f"archive_{n}"

    def ll_archive_dir_for(self, type_: str, n: int) -> Path:
        return self.ll_dir / type_ / f"archive_{n}"

    def ll_path_for(self, type_: str, n: int, project_name: str) -> Path:
        return self.ll_archive_dir_for(type_, n) / f"{project_name}.ll"

    def pragma_dump_path_for(self, type_: str, n: int, project_name: str) -> Path:
        return self.ll_archive_dir_for(type_, n) / f"{project_name}.pragmas.log"

    def tarball_path_for(self, type_: str, n: int) -> Path:
        return self.tarballs_dir / type_ / f"archive_{n}.tar.gz"

    def extract_path_for(self, type_: str, n: int) -> Path:
        return self.extracted_dir / type_ / f"archive_{n}"

    def source_archive_dir_for(self, type_: str, n: int) -> Path:
        return self.source_dir / type_ / f"archive_{n}"

    def source_path_for(self, type_: str, n: int, project_name: str) -> Path:
        return self.source_archive_dir_for(type_, n) / project_name

    def archive_url(self, type_: str, n: int) -> str:
        return f"{self.hf_base_url}/{type_}/{type_}_archive_{n}.tar.gz"

    def to_file(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text())
        known = cls.__dataclass_fields__
        return cls(**{key: value for key, value in data.items() if key in known})

    def ensure_dirs(self) -> None:
        for path in (
            self.graphs_dir,
            self.ll_dir,
            self.source_dir,
            self.tarballs_dir,
            self.extracted_dir,
            self.manifests_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def preprocessing_config(self):
        """Translate dataset configuration to the standalone core contract."""

        from hls_ir_graph.config import BambuConfig, PreprocessConfig, ProgramlConfig, VitisConfig

        return PreprocessConfig(
            source_file=self.hls_source_file,
            compiler_timeout_seconds=self.vitis_timeout_seconds,
            programl=ProgramlConfig(
                llvm2graph=self.programl_binary,
                graph2json=self.programl_to_json_binary,
            ),
            vitis=VitisConfig(
                root=self.vitis_root,
                clang=self.vitis_clang_binary,
                target=self.vitis_target,
            ),
            bambu=BambuConfig(clang=self.bambu_clang_binary),
        )
