# wa-hls4ml-ingest

Download and process the [wa-hls4ml projects](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml-projects) into retained sources, labels, LLVM, graphs, and manifests. Compilation and graph construction use [hls-ir-graph](https://github.com/brendanrios/hls-ir-graph); training uses [hls-surrogate-lab](https://github.com/brendanrios/hls-surrogate-lab).

## Setup

Python 3.10+, Vitis, LLVM 16 `opt`, and ProGraML's `llvm2graph-16` and `graph2json` binaries are required for Vitis graph generation. Install the package and create a local configuration:

```bash
pip install -e .
cp config.example.json config.json
```

Edit `config.json`: set `data_dir`, the Vitis root and Clang paths, and the LLVM and ProGraML binaries. Executables on `PATH` may be named directly. The default `sroa,mem2reg` passes require `opt-16`. For local development with a sibling graph checkout, use `pip install -e ../hls-ir-graph` followed by `pip install --no-deps -e .` instead; the normal install pins the graph dependency to a commit.

## Ingest

Project archives are downloaded automatically. Download the corresponding JSON label files separately from the companion [wa-hls4ml dataset](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml/tree/main), for example `train/train_2layer_merged.json` and the matching validation and test files. Preserve their split directories: the label loader records the parent directory name as the dataset split.

```bash
python -m wa_hls4ml_ingest fetch --type 2layer --archives 1 --labels /path/to/wa-hls4ml/train/train_2layer_merged.json /path/to/wa-hls4ml/val/val_2layer_merged.json /path/to/wa-hls4ml/test/test_2layer_merged.json
python -m wa_hls4ml_ingest status --list-manifests
python -m wa_hls4ml_ingest manifest --output data/manifests/v1.json --types 2layer
```

`--labels` accepts JSON files or directories; directory searches select files whose paths match the kernel type. Rows are matched to projects by `meta_data.artifacts_file`. A manifest includes labeled, ready graphs by default. Start with one archive and use each command's `--help` for selection, retry, and force options.

Under the configured `data_dir`, outputs are organized as:

```text
data/
  source/<type>/archive_<n>/   retained project sources
  ll/<type>/archive_<n>/       LLVM and directive artifacts
  graphs/<type>/archive_<n>/   graph JSON, with labels when available
  cache/                       downloads and intermediate data
  manifests/                   exported graph manifests
  registry.json                processing state
```

See [data lifecycle](docs/DATA_LIFECYCLE.md) before purging or regenerating data. Set `retain_graph_full_text` to true if instruction text is needed in graph JSON.

## Bambu

`bambu-regenerate` downloads source, translates projects to Bambu, and runs synthesis; `bambu-fetch` processes retained Vitis projects and also produces LLVM and graphs:

```bash
python -m wa_hls4ml_ingest bambu-regenerate --type 2layer --archives 1
python -m wa_hls4ml_ingest bambu-fetch --type 2layer --archives 1
```

Set `bambu_data_dir` to a separate, non-nested root and `bambu_hls4ml_root` to a Bambu-enabled hls4ml checkout. Set `bambu_python_binary` if that checkout uses a different environment. Bambu, and the configured simulation and evaluation tools, must also be available. Runs resume from completed stages; see command help for force flags. Canonical latency and initiation interval labels come from post-logic evaluation; simulation and scheduling measurements are diagnostics.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use temporary directories and do not operate on the dataset.
