# Data lifecycle and recovery

The downloaded wa-hls4ml projects are expensive source material. Treat them as
stateful data; treat LLVM, graph JSON, vocabularies, tensors, and checkpoints as
derived artifacts with different rebuild costs.

## Artifact tiers

| Tier | Artifacts | Policy |
|---|---|---|
| Source | compact project snapshots, label JSON | Keep. Each snapshot contains `firmware/` and `hls4ml_config.yml`, sufficient for recompilation and source-aware graph enrichment. |
| Disposable source cache | outer/inner archives and full extracted HLS projects | Replace with compact project snapshots after processing. |
| Expensive derived | normalized LLVM IR, pragma dumps, graph JSON | Keep graph JSON and pragma dumps. LLVM may be deleted after a sampled rebuild check. |
| Cheap derived | vocabularies, PyG tensors, EDA tables | Rebuild from a frozen graph manifest when the feature schema changes. |
| Experiment | configs, split manifests, checkpoints, metrics | Keep config and split identity with every result. Checkpoints are optional after final metrics are exported. |

## Safe operating rules

1. Process a deliberately small archive first and validate compile, pragma
   injection, graph structure, labels, and tensorization.
2. Generate a frozen manifest before a large preprocessing or training run.
3. Back up `registry.json`, manifests, and graph JSON before purging source
   caches. A compressed graph backup is far smaller than the original projects.
4. Use stage-specific force flags. A normal retry must not delete successful
   graphs or trigger a hidden redownload.
5. Record toolchain identity with a dataset release: Vitis version and clang
   path, ProGraML revision, pipeline commit, graph schema version, and label
   source.

## Recovery order

When registry state is lost, reconstruct it from local artifacts. When a graph
is missing but LLVM and its pragma dump exist, re-run only graphing. When only
source exists, re-run compilation and graphing. Redownload an archive only when
all local source forms are absent, and do it explicitly with `--force-download`.

## Compact retained source

Every source-stage run saves a compact project snapshot at:

```text
data/source/<type>/archive_<n>/<project_name>/
  hls4ml_config.yml
  firmware/
```

The complete `firmware/` tree is copied without filtering, so generated headers,
weights, `nnet_utils`, `ap_types`, and future include files remain available.
This compact path becomes the registry's canonical `project_dir` before
compilation and graph generation. With `delete_source_after_compile=true`, the
outer extraction cache is deleted after every project has a validated compact
snapshot. With it set to `false`, the outer cache and inner tarballs are kept as
well; the compact snapshot is still always created. Inner tarballs are streamed
directly into compact snapshots, so a second full project tree is not
materialized merely to retain source. Compilation retries use `data/source/`
directly without downloading or extracting the archive again.

## Before deleting derived artifacts

- Confirm every expected project is `READY`, `UNLABELED`, or intentionally
  `INVALID`; investigate `FAILED`.
- Count graphs and labels against the archive's project count.
- Re-open a sample of graph JSON and run tensorization.
- Copy graph manifests and the registry to a second disk or durable cloud
  location.
- Back up `data/source/`; cache purges intentionally leave it untouched.
