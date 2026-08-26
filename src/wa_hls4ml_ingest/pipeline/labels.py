"""
labels.py
---------
Loads synthesis result labels from the wa-hls4ml dataset metadata and
attaches them to processed graph JSON files.

The label CSV/parquet schema may vary — this module is the single place
to adapt if the dataset format changes.

Expected label columns (Vitis HLS outputs):
    project_name, lut, ff, dsp, bram, latency_cycles, latency_ns, ...

Usage:
    label_store = LabelStore.from_csv("data/labels.csv")
    labels = label_store.get("myproject_name")
"""

import csv
import json
from pathlib import Path
from typing import Optional, Union, List


# ---------------------------------------------------------------------------
# Which columns to extract as labels (edit freely)
# ---------------------------------------------------------------------------

VITIS_LABEL_COLUMNS = {
    "resource_report": ["lut", "ff", "dsp", "bram", "uram"],
    "latency_report": ["cycles_max", "cycles_min", "estimated_clock", "interval_max", "interval_min", "target_clock"],
}

SYNTHESIS_METADATA_COLUMNS = (
    "backend",
    "target_part",
    "vivado_version",
    "hls4ml_version",
)


class LabelStore:
    """
    In-memory label lookup keyed by project name.

    Supports CSV files. Extend with from_parquet() or from_hf() as needed.
    """

    def __init__(self, data: dict[str, dict]):
        # data: { project_name -> { "lut": ..., "ff": ..., ... } }
        self._data = data

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_json(cls, json_paths: Union[str, List[str]]) -> "LabelStore":
        data = {}

        if isinstance(json_paths, str):
            json_paths = [json_paths]

        for path in json_paths:
            with open(path) as f:
                print(f"Loading labels from {path}...")
                rows = json.load(f)

            if isinstance(rows, dict):
                rows = rows.values()

            for row in rows:
                try:
                    name = row["meta_data"]["artifacts_file"].removesuffix(".tar.gz")
                except TypeError:
                    print(f"Error getting label information from {row}")
                    continue

                labels = {}
                for key in VITIS_LABEL_COLUMNS.keys():
                    if key in row and row[key] not in ("", None):
                        for col in VITIS_LABEL_COLUMNS[key]:
                            if col in row[key] and row[key][col] not in ("", None):
                                try:
                                    labels[col] = float(row[key][col])
                                except (ValueError, TypeError):
                                    labels[col] = None

                for col in SYNTHESIS_METADATA_COLUMNS:
                    value = row.get(col)
                    if value not in ("", None):
                        labels[col] = str(value)
                # wa-hls4ml predates an explicit backend field but its vendor
                # metadata and reports are Vitis/Vivado outputs.
                labels.setdefault("backend", "vitis")
                labels["dataset_split"] = Path(path).parent.name

                if labels is not None and "uram" not in labels:
                    labels["uram"] = 0.0    # problematic label in dataset

                data[name] = labels  # later files overwrite same keys

        return cls(data)

    @classmethod
    def from_dict(cls, d: dict) -> "LabelStore":
        return cls(d)

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(self, project_name: str) -> Optional[dict]:
        """Return label dict for a project name, or None if not found."""
        return self._data.get(project_name)

    def has(self, project_name: str) -> bool:
        return project_name in self._data

    def __len__(self):
        return len(self._data)


# ---------------------------------------------------------------------------
# Merge labels into a saved graph JSON
# ---------------------------------------------------------------------------

def attach_label_to_graph(graph_path: Path, label: dict) -> bool:
    """
    Load a graph JSON, insert the label dict under key "labels", re-save.
    Returns True if successful, False if file not found.

    This is the final step that makes a graph file a complete training sample.
    """
    if not graph_path.exists():
        return False

    with open(graph_path) as f:
        data = json.load(f)

    data["labels"] = label

    with open(graph_path, "w") as f:
        json.dump(data, f)

    return True
