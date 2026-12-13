# wa-hls4ml-ingest

Download and process the [wa-hls4ml-projects](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml-projects) benchmark into retained project sources, labels, LLVM, graphs, and training manifests. Compilation and graph construction are provided by [hls-ir-graph](https://github.com/brendanrios/hls-ir-graph); model training lives in [hls-surrogate-lab](https://github.com/brendanrios/hls-surrogate-lab).

## Setup

Requires Python 3.10+, the external tools configured in `config.json`, and `hls-ir-graph`. For local development with both repositories checked out:

```bash
pip install -e ../hls-ir-graph
pip install --no-deps -e .
cp config.example.json config.json
```

Edit `config.json` for your machine (or create one with `python -m wa_hls4ml_ingest init-config`): set the Vitis and LLVM paths and the ProGraML `llvm2graph-16` and `graph2json` binaries. Binaries on `PATH` may be named directly. The configured `sroa,mem2reg` LLVM passes require `opt-16`. Set `retain_graph_full_text` to true if instruction text is needed in graph JSON.

## Ingest and export

```bash
python -m wa_hls4ml_ingest fetch --type 2layer --archives 1-5 --labels data/labels
python -m wa_hls4ml_ingest status --list-manifests
python -m wa_hls4ml_ingest manifest --output data/manifests/v1.json --types 2layer
```

Use `python -m wa_hls4ml_ingest --help` and a command's `--help` for selection, retry, force, purge and registry recovery options. Start with a small archive; force and purge options can replace or delete derived artifacts. See [data lifecycle](docs/DATA_LIFECYCLE.md) before cleaning data.

## Bambu

`bambu-regenerate` downloads and retains source, translates projects to Bambu and runs synthesis. `bambu-fetch` processes already retained Vitis projects and also produces LLVM and graphs:

```bash
python -m wa_hls4ml_ingest bambu-regenerate --type 2layer --archives 1
python -m wa_hls4ml_ingest bambu-fetch --type 2layer --archives 1
```

Set `bambu_data_dir` to a separate, non-nested root and `bambu_hls4ml_root` to a Bambu-enabled hls4ml checkout. Set `bambu_python_binary` if it requires a different Python environment. The default extracts the Bambu AppImage; configure `bambu_extracted_root` to reuse an extraction or disable `bambu_use_extracted_binary` to run the wrapper. Runs resume from completed stages; use command help for force flags.

Canonical latency and initiation interval labels come only from Bambu post-logic evaluation. Simulation and scheduling measurements are retained as diagnostics, not substituted for missing training labels.

The published dependency is pinned to an `hls-ir-graph` commit. Local development uses the sibling checkout above; choose matching revisions when reproducing a dataset.

## Tests

```bash
PYTHONPATH=../hls-ir-graph/src:src python -m unittest discover -s tests -v
```

Tests use temporary directories and do not operate on the dataset.
