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

Vitis ingestion defaults to `"retain_graph_full_text": false`: full instruction
text is available during pragma placement and is stripped only from the final
JSON. Set it to `true` when generating graphs intended for detailed visualization.
The configured `llvm_canonicalization_passes` are applied after Vitis emission;
the default `sroa,mem2reg` pipeline uses `llvm_opt_binary` and preserves the
original FPGA target triple. Unknown configuration keys are rejected.

```bash
python -m wa_hls4ml_ingest fetch --type 2layer --archives 1-5 --labels data/labels
python -m wa_hls4ml_ingest status --list-manifests
python -m wa_hls4ml_ingest manifest --output data/manifests/v1.json --types 2layer
```

## Recovered Bambu dataset

For the server-friendly dataset regeneration path, use `bambu-regenerate`.
It downloads and retains the compact Vitis project inputs, translates each
project to Bambu, and runs synthesis only. It does not invoke Vitis LLVM,
ProGraML, or graph generation. The Bambu project source is under
`bambu_data_dir/source/`; labels, the complete Bambu log, the report, and
`reproducibility.json` are under the corresponding synthesis cache directory.

```bash
python -m wa_hls4ml_ingest bambu-regenerate --type 2layer --archives 1
```

Set `bambu_data_dir` to a separate, non-nested data root and
`bambu_hls4ml_root` to the checkout containing the hls4ml Bambu backend. If
that checkout needs a different Python environment, set `bambu_python_binary`
to that environment's interpreter. `bambu_binary` is resolved like
`which bambu` and defaults to `bambu`. Because this AppImage's `commander`
entry loops when FUSE is unavailable, `bambu_use_extracted_binary` defaults to
true. The first run extracts the AppImage under the Bambu cache; set it to
false to use the AppImage wrapper directly, or set `bambu_extracted_root` to an
existing extraction.

```bash
python -m wa_hls4ml_ingest bambu-fetch --type 2layer --archives 1
```

The command reads retained Vitis projects from
`<data_dir>/source/<type>/archive_<n>/`, but writes all recovered projects,
LLVM, graphs, synthesis reports, labels, registry state, and logs under
`bambu_data_dir`, using the same `source/`, `ll/`, `graphs/`, `cache/`, and
`manifests/` hierarchy. Labels parsed from `bambu_results.xml` are retained as
`cache/synthesis/.../labels.json` and embedded in each graph JSON.

Canonical latency and II target labels are accepted only from Bambu's
post-logic `--evaluation` metrics. RTL simulation cycles and HLS schedule II
may be retained under explicitly diagnostic names, but never populate the
`cycles_*` or `interval_*` training-target keys. If post-logic evaluation does
not report II, canonical II labels remain absent rather than inferred. The
original hls4ml `Part` and `ClockPeriod` are carried into the recovered project
and Bambu device mapping. Use
`bambu_device_name` or `bambu_clock_period` only when an explicit server-side
override is required. The U250 Vitis part is mapped to Bambu's
`xcu250-2Lfigd2104` device name. RTL simulation uses Verilator by default; set
`bambu_simulator` to `XSIM` only when the Vivado environment is known to be
available.

Runs are resumable. Completed projects are skipped, partial artifacts are
reused, and failed projects retain their reconstruction/Bambu logs. The default
is one synthesis worker; raise `bambu_num_workers` deliberately on a server.
Use `--force-resynthesis`, `--force-regraph`, `--force-recompile`, or
`--force-reconstruct` to restart at a particular stage.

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
