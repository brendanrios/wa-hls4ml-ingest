"""Runtime configuration for the Vitis and recovered Bambu datasets."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass
class Config:
    data_dir: str = "./data"
    # Recovered Bambu projects and every artifact derived from them live under
    # this independent root.  ``data_dir`` remains the source Vitis dataset.
    bambu_data_dir: str = "./data-bambu"
    backend: str = "vitis"

    # Vitis HLS compilation and LLVM 16 normalization.
    vitis_root: str = "/opt/Xilinx/2025.2/Vitis"
    vitis_clang_binary: str = "/opt/Xilinx/2025.2/lnx64/tools/clang-16/bin/clang"
    vitis_target: str = "fpga64-xilinx-linux-gnu"
    vitis_timeout_seconds: int = 360
    llvm_canonicalization_passes: str = "sroa,mem2reg"
    llvm_opt_binary: str = "/usr/bin/opt-16"
    llvm_analysis_triple: str = "x86_64-unknown-linux-gnu"
    enrich_natural_loops: bool = False
    bambu_clang_binary: str = "clang-16"
    bambu_binary: str = "bambu"
    # AppImages recurse through their desktop ``commander`` entry when FUSE is
    # unavailable.  Use the extracted Bambu executable by default; set false
    # to retain the normal AppImage invocation.
    bambu_use_extracted_binary: bool = True
    bambu_extracted_root: str = ""
    bambu_hls4ml_root: str = "/home/brend/hls4ml-dev/hls4ml-bambu/hls4ml"
    bambu_python_binary: str = "/home/brend/anaconda3/envs/bambu-env/bin/python"
    bambu_synthesis_timeout_seconds: int = 21600
    bambu_compiler_timeout_seconds: int = 3600
    bambu_num_workers: int = 1
    bambu_delete_intermediate_synthesis: bool = True
    bambu_run_rtl_simulation: bool = True
    bambu_simulator: str = "VERILATOR"
    bambu_run_evaluation: bool = True
    bambu_device_name: str = ""
    bambu_clock_period: float | None = None
    bambu_synthesis_args: tuple[str, ...] = (
        "-lm",
        "--compiler=I386_CLANG16",
        "-ftemplate-depth=2048",
        "--generate-interface=INFER",
        "-v4",
        "-m64",
    )

    # ProGraML LLVM 16 binaries.
    programl_binary: str = "/home/brend/projects/ir_parsing/ProGraML/build/lib/programl/bin/llvm2graph-16"
    programl_to_json_binary: str = "/home/brend/projects/ir_parsing/ProGraML/build/lib/programl/bin/graph2json"

    hls_source_file: str = "firmware/myproject.cpp"
    hf_base_url: str = (
        "https://huggingface.co/datasets/fastmachinelearning/"
        "wa-hls4ml-projects/resolve/main"
    )
    allow_downloads: bool = True
    num_workers: int = 8
    delete_tarballs_after_extract: bool = True
    delete_source_after_compile: bool = True
    delete_ll_after_graph: bool = False
    retain_model_ir: bool = True
    # Full Vitis runs optimize graph storage; standalone hls-ir-graph keeps
    # visualization text unless explicitly configured otherwise.
    retain_graph_full_text: bool = False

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

    @property
    def synthesis_dir(self) -> Path:
        """Bambu synthesis work/report cache (unused by the Vitis flow)."""
        return self.cache_dir / "synthesis"

    @property
    def labels_dir(self) -> Path:
        """Durable per-project labels emitted by backend pipelines."""
        return Path(self.data_dir) / "labels"

    def labels_path_for(self, type_: str, n: int, project_name: str) -> Path:
        return self.labels_dir / type_ / f"archive_{n}" / f"{project_name}.json"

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
        unknown = set(data) - set(known)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        return cls(**data)

    def ensure_dirs(self) -> None:
        for path in (
            self.graphs_dir,
            self.ll_dir,
            self.source_dir,
            self.tarballs_dir,
            self.extracted_dir,
            self.manifests_dir,
            self.labels_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def for_bambu(self) -> "Config":
        """Return a backend view rooted exclusively at ``bambu_data_dir``."""

        vitis_root = Path(self.data_dir).resolve()
        bambu_root = Path(self.bambu_data_dir).resolve()
        if (
            vitis_root == bambu_root
            or bambu_root.is_relative_to(vitis_root)
            or vitis_root.is_relative_to(bambu_root)
        ):
            raise ValueError(
                "bambu_data_dir and data_dir must be separate, non-nested roots"
            )
        return replace(self, data_dir=str(bambu_root), backend="bambu")

    def resolved_bambu_python(self) -> str:
        return self.bambu_python_binary or sys.executable

    def preprocessing_config(self):
        """Translate dataset configuration to the standalone core contract."""

        from hls_ir_graph.config import BambuConfig, PreprocessConfig, ProgramlConfig, VitisConfig

        if self.enrich_natural_loops:
            raise ValueError(
                "enrich_natural_loops=true is unsupported by the current graph schema"
            )
        transforms = []
        if self.backend == "vitis" and self.llvm_canonicalization_passes.strip():
            transforms.append(
                {
                    "name": "llvm_opt",
                    "options": {
                        "passes": self.llvm_canonicalization_passes,
                        "binary": self.llvm_opt_binary,
                        "analysis_triple": self.llvm_analysis_triple,
                        "timeout_seconds": self.vitis_timeout_seconds,
                    },
                }
            )
        return PreprocessConfig(
            source_file=self.hls_source_file,
            compiler_timeout_seconds=(
                self.bambu_compiler_timeout_seconds
                if self.backend == "bambu"
                else self.vitis_timeout_seconds
            ),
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
            ir_transforms=transforms,
            retain_full_text=self.retain_graph_full_text,
        )
