# hls4ml_pipeline

Recoverable preprocessing pipeline for graph learning on LLVM IR from the
`wa-hls4ml` dataset.

## Structure

```
hls4ml_pipeline/
  pipeline/
    config.py      — all paths and tool invocations in one place
    registry.py    — JSON-backed source of truth for what's been processed
    downloader.py  — download + extract archives from HuggingFace
    compiler.py    — preprocess with synthesis defines and emit Vitis LLVM IR
    grapher.py     — run ProGraML and inject compiler-reported pragma nodes
    labels.py      — load and attach synthesis labels
    processor.py   — orchestrates the full per-archive pipeline
    manifest.py    — generate/load frozen training manifests
    purge.py       — free disk space while keeping registry records
  cli/
    cli.py         — command-line interface
  config.json      — default configuration (edit before use)
```

## Quick Start

### 1. Configure
Edit `config.json` to set your tool paths:
```json
{
  "vitis_root": "/path/to/Vitis",
  "vitis_clang_binary": "/path/to/Vitis/clang-16/bin/clang",
  "programl_binary": "/path/to/your/llvm2graph",
  "programl_to_json_binary": "/path/to/your/graph2json"
}
```

### 2. Fetch and process archives
```bash
# Process 2layer archives 1 through 5, with labels
python -m hls4ml_pipeline fetch \
    --type 2layer \
    --archives 1-5 \
    --labels data/labels/

# Process multiple types
python -m hls4ml_pipeline fetch \
    --type conv1d conv2d \
    --archives 1-3

# Regraph every retained kernel/archive without source cache or downloads
python -m hls4ml_pipeline fetch \
    --type all \
    --archives all \
    --force-regraph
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

## Data safety

`data/registry.json` records state, but files are verified before reuse. If an
archive's tarball and extracted cache were deliberately removed, the pipeline
fails with an explicit `--force-download` instruction instead of silently
redownloading or reporting an empty archive as successful. Normal retries
preserve existing graphs; only explicit force flags rebuild them.

See [docs/DATA_LIFECYCLE.md](docs/DATA_LIFECYCLE.md) for the recommended backup,
manifest, and recovery workflow.
The current HLS4ML project → LLVM → pragma-augmented JSON workflow, its
limitations, and possible successor representations are documented in
[docs/HLS_PROJECT_TO_JSON_GRAPH.md](docs/HLS_PROJECT_TO_JSON_GRAPH.md).
The injected pragma-node contract is documented in
[docs/PRAGMA_SCHEMA.md](docs/PRAGMA_SCHEMA.md).
A read-only attachment audit and the current Conv1D archive 1 findings are in
[docs/PRAGMA_ATTACHMENT_AUDIT.md](docs/PRAGMA_ATTACHMENT_AUDIT.md).
