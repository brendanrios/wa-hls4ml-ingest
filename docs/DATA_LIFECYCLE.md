# Data lifecycle and recovery

The downloaded wa-hls4ml projects are expensive source material. Treat them as
stateful data; treat LLVM, graph JSON, vocabularies, tensors, and checkpoints as
derived artifacts with different rebuild costs.

## Artifact tiers

| Tier | Artifacts | Policy |
|---|---|---|
| Source | outer/inner archives, extracted HLS projects, label JSON | Preserve until the corresponding graph set is validated and backed up. |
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

## Before deleting source caches

- Confirm every expected project is `READY`, `UNLABELED`, or intentionally
  `INVALID`; investigate `FAILED`.
- Count graphs and labels against the archive's project count.
- Re-open a sample of graph JSON and run tensorization.
- Copy graph manifests and the registry to a second disk or durable cloud
  location.
- Keep a small representative source archive for end-to-end regression checks.
