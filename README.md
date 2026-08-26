# wa-hls4ml-ingest

Dataset-specific acquisition and bookkeeping for the
[`wa-hls4ml-projects`](https://huggingface.co/datasets/fastmachinelearning/wa-hls4ml-projects)
benchmark. This repository owns downloads, compact source/model retention,
synthesis labels, manifests, and the recoverable registry. General HLS project
to LLVM/graph processing lives in the sibling `hls-ir-graph` repository.

## Boundary

```text
Hugging Face archives -> compact project snapshots -> hls-ir-graph -> labeled graphs
                             |                         |
                       model_ir bundle          backend adapters
```

`data/` is external state and is never versioned. Existing snapshots without a
`model_ir/` directory remain valid legacy compilation inputs. Newly downloaded
projects retain a compressed, checksummed root model artifact and omit redundant
`firmware/weights/*.txt` files; synthesis weight headers remain present.

## Setup

```bash
/home/brend/anaconda3/bin/conda run -n pipeline-env --no-capture-output \
  pip install -e ../hls-ir-graph -e .
```

Edit `config.json`, then use the dataset CLI:

```bash
python -m wa_hls4ml_ingest fetch --type 2layer --archives 1-5 --labels data/labels
python -m wa_hls4ml_ingest status --list-manifests
python -m wa_hls4ml_ingest manifest --output data/manifests/v1.json --types 2layer
```

Materialize a future self-contained snapshot for hls4ml regeneration without
changing the retained copy:

```bash
python scripts/materialize_model_ir.py DATA_SOURCE_PROJECT /tmp/regenerable-project
```

The storage/recovery rules are in [docs/DATA_LIFECYCLE.md](docs/DATA_LIFECYCLE.md).
The implemented repository split and migration notes are in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tests

Tests use temporary directories and do not access the real dataset:

```bash
PYTHONPATH=../hls-ir-graph/src:src \
  /home/brend/anaconda3/bin/conda run -n pipeline-env --no-capture-output \
  python -m unittest discover -s tests -v
```
