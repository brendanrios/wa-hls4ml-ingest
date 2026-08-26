# Dataset ingestion architecture

The former all-in-one `hls4ml_pipeline` was separated at the stable artifact
boundaries instead of by workflow command:

- `wa-hls4ml-ingest`: Hugging Face archive and dataset lifecycle.
- `hls-ir-graph`: any written HLS project to LLVM/directives/graph.
- `hls-surrogate-lab`: tensorization, augmentation, training, and evaluation.

The ingestion registry continues to use the existing `data/{source,ll,graphs}`
layout, so the split does not require dataset regeneration. `compiler.py` and
`grapher.py` adapt those paths to the standalone API.

## Future download contract

A retained source snapshot contains:

```text
firmware/                    compilable generated project source
hls4ml_config.yml            conversion configuration
model_ir/manifest.json       schema, format, checksum, sizes, original name
model_ir/<model>.<ext>.gz    serialized model artifact
```

`firmware/weights/*.txt` is excluded because generated synthesis headers carry
the same initialized arrays under synthesis defines. Existing snapshots are not
rewritten and remain valid for LLVM/graph reproduction. Use
`scripts/materialize_model_ir.py` to produce a separate regenerable copy with
the model decompressed and the YAML model path rewritten.

Backend additions should be implemented in `hls-ir-graph`; dataset variants
select them through `Config.backend`. Dataset-specific filtering or metadata
belongs here. Graph augmentation and learning-time transformations belong in
`hls-surrogate-lab`, while compiler/IR augmentation belongs in `hls-ir-graph`.

After authenticating GitHub CLI, `scripts/migrate_github_repositories.sh`
idempotently renames the two existing repositories, creates `hls-ir-graph` with
matching visibility, and pushes all three local `main` branches.
