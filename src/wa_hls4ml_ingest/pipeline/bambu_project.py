"""Reconstruct a Bambu hls4ml project from a retained Vitis snapshot."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path


BAMBU_DEVICE_ALIASES = {
    "xcu250-figd2104-2L-e": "xcu250-2Lfigd2104",
}


def find_model(archive_project: Path) -> Path:
    for relative in (
        "model_ir/keras_model.keras.gz",
        "model_ir/keras_model.keras",
        "model_ir/keras_model.h5.gz",
        "model_ir/keras_model.h5",
    ):
        candidate = archive_project / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "No model_ir/keras_model.{keras,h5}[.gz] bundle found in "
        f"{archive_project}. Legacy retained snapshots must first have their "
        "original model bundle materialized."
    )


def _materialize_model(source: Path, destination: Path) -> None:
    if source.name.endswith(".gz"):
        with gzip.open(source, "rb") as input_file, destination.open("wb") as output_file:
            shutil.copyfileobj(input_file, output_file)
    else:
        shutil.copyfile(source, destination)


def _load_model(model_path: Path):
    import keras

    custom_objects = {}
    try:
        from qkeras.utils import _add_supported_quantized_objects
    except ImportError:
        pass
    else:
        _add_supported_quantized_objects(custom_objects)
    return keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)


def generate_project(
    archive_project: Path,
    output_dir: Path,
    hls4ml_root: Path,
    project_name: str = "myproject",
) -> Path:
    """Write one fresh project; refuse to merge with an existing directory."""

    archive_project = archive_project.resolve()
    output_dir = output_dir.resolve()
    hls4ml_root = hls4ml_root.resolve()
    config_path = archive_project / "hls4ml_config.yml"
    if not config_path.is_file():
        raise FileNotFoundError(f"hls4ml_config.yml not found in {archive_project}")
    if not hls4ml_root.is_dir():
        raise FileNotFoundError(f"Bambu hls4ml checkout not found: {hls4ml_root}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    model_source = find_model(archive_project)
    materialized = output_dir.parent / (
        f".{output_dir.name}.{model_source.name.removesuffix('.gz')}"
    )
    try:
        _materialize_model(model_source, materialized)
        sys.path.insert(0, str(hls4ml_root))
        import yaml
        from hls4ml.converters import convert_from_config

        config = yaml.safe_load(config_path.read_text().replace("!keras_model", ""))
        model = _load_model(materialized)
        config.update(
            {
                "Backend": "Bambu",
                "OutputDir": str(output_dir),
                "ProjectName": project_name,
                "KerasModel": model,
            }
        )
        converted = convert_from_config(config)
        converted.write()
        shutil.copyfile(config_path, output_dir / "source_hls4ml_config.yml")
        part = config.get("Part")
        clock_period = config.get("ClockPeriod")
        try:
            from hls4ml.backends.bambu.bambu_backend import partname_to_bambu
            part_mapping = partname_to_bambu.get(part, {})
        except ImportError:
            part_mapping = {}
        summary = {
            "backend": converted.config.backend.name,
            "archive_project": str(archive_project),
            "source_config": str(config_path),
            "model_source": str(model_source),
            "model_sha256": hashlib.sha256(materialized.read_bytes()).hexdigest(),
            "hls4ml_root": str(hls4ml_root),
            "project_dir": str(output_dir),
            "project_name": project_name,
            "part": part,
            "clock_period": clock_period,
            "bambu_device_name": BAMBU_DEVICE_ALIASES.get(
                part_mapping.get("device_name", part),
                part_mapping.get("device_name", part),
            ),
            "fpga_family": part_mapping.get("family"),
            "keras_layers": [layer.__class__.__name__ for layer in model.layers],
        }
        (output_dir / "recovery.json").write_text(json.dumps(summary, indent=2) + "\n")
    finally:
        materialized.unlink(missing_ok=True)
    return output_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_project", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--hls4ml-root", type=Path, required=True)
    parser.add_argument("--project-name", default="myproject")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        generate_project(
            args.archive_project, args.output_dir, args.hls4ml_root, args.project_name
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
