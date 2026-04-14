# hls4ml_pipeline

Preprocessing pipeline for graph-learning on LLVM IR from the `wa-hls4ml` dataset.

## Structure

```
hls4ml_pipeline/
  pipeline/
    config.py      — all paths and tool invocations in one place
    registry.py    — JSON-backed source of truth for what's been processed
    downloader.py  — download + extract archives from HuggingFace
    compiler.py    — emit LLVM IR via configurable clang binary
    grapher.py     — run ProGraML (binary or Python library)
    labels.py      — load and attach synthesis labels
    processor.py   — orchestrates the full per-archive pipeline
    manifest.py    — generate/load frozen training manifests
    purge.py       — free disk space while keeping registry records
  cli/
    cli.py         — command-line interface
  dataset.py       — PyTorch Dataset that reads from a manifest
  config.json      — default configuration (edit before use)
```

## Quick Start

### 1. Configure
Edit `config.json` to set your tool paths:
```json
{
  "clang_binary": "/path/to/bambu/clang++-16",
  "programl_binary": "/path/to/your/llvm2graph",
  "programl_to_json_binary": "/path/to/your/graph2json",
  "use_programl_python": false
}
```

### 2. Fetch and process archives
```bash
# Process 2layer archives 1 through 5, with labels
python -m hls4ml_pipeline fetch \
    --type 2layer \
    --archives 1-5 \
    --labels data/labels.csv

# Process multiple types
python -m hls4ml_pipeline fetch \
    --type conv1d,conv2d \
    --archives 1-3

# Process everything
python -m hls4ml_pipeline fetch --type all --archives 1-10
```

### 3. Check status
```bash
python -m hls4ml_pipeline status --list-manifests
```

### 4. Generate a training manifest
```bash
python -m hls4ml_pipeline manifest \
    --output data/manifests/v1.json \
    --types 2layer,conv1d \
    --min-archive 1 --max-archive 5
```

### 5. Free space (keep graphs)
```bash
# Delete tarballs + extracted C++ only
python -m hls4ml_pipeline purge --type 2layer --archives 1-5 --level cache

# Wipe all cache at once
python -m hls4ml_pipeline purge --all-cache
```

### 6. Retry failures
```bash
python -m hls4ml_pipeline retry --type 2layer
```

## Training
```python
from hls4ml_pipeline.dataset import HLS4MLDataset
from torch_geometric.loader import DataLoader

ds = HLS4MLDataset(
    "data/manifests/v1.json",
    label_keys=["lut", "ff", "dsp", "latency_cycles"],
    pyg_mode=True,
)
loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=8, pin_memory=True)
```

## Swapping Tools

All tool paths and flags are in `config.json`. To switch from system clang to Bambu's:
```json
{ "clang_binary": "/opt/bambu/bin/clang++-16" }
```

To switch to your custom ProGraML binary:
```json
{
  "programl_binary": "/path/to/llvm2graph",
  "programl_to_json_binary": "/path/to/graph2json",
  "use_programl_python": false
}
```

No Python code needs to change.