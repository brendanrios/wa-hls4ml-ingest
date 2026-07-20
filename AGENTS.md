# hls4ml_pipeline

## Purpose and boundary

This is the operational data pipeline for the `wa-hls4ml` benchmark: download an
archive, extract projects, emit LLVM IR, convert it to CDFG JSON, attach labels,
and record progress. It owns the production of `../data/{cache,ll,graphs,manifests,registry.json}`.
`ll-hls4ml` owns model exploration, tensorization, training, and evaluation.

This is exploratory thesis software. Prefer a clear, local implementation that
makes the next experiment easier. Do not introduce a large framework, generalized
abstraction, or broad test suite unless the immediate task needs it.

## Start here

- `src/hls4ml_pipeline/cli/cli.py`: CLI argument parsing and command dispatch.
- `src/hls4ml_pipeline/pipeline/config.py`: all path and external-tool settings.
- `src/hls4ml_pipeline/pipeline/processor.py`: per-archive orchestration.
- `src/hls4ml_pipeline/pipeline/registry.py`: JSON-backed processing state.
- `src/hls4ml_pipeline/pipeline/{downloader,compiler,grapher,labels}.py`: one pipeline stage each.
- `src/hls4ml_pipeline/pipeline/{manifest,purge,reconstruct,force}.py`: dataset selection, storage cleanup, recovery, and forced reruns.
- `config.json`: local runtime configuration; check it before diagnosing tool/path behavior.

## Working rules

- Treat `data_dir` (normally `./data`) as large and stateful. Do not recursively
  search or read `data/`, tarballs, extracted projects, `.ll`, graph JSON, tensors,
  or registry/manifests unless the task specifically requires a targeted file.
- Never run `fetch`, `retry`, `reconstruct`, or `purge` across broad archive ranges
  merely for validation. They can download data, consume significant compute/disk,
  mutate registry state, or delete cache. Confirm the exact type/archive/level first.
- Keep registry transitions and filesystem effects consistent. A pipeline-stage
  change should be reviewed alongside `registry.py`, `processor.py`, and any
  relevant force/recovery logic.
- External compiler and ProGraML paths belong in configuration, not scattered
  through pipeline logic. The configured ProGraML binaries may live under
  `../ir_parsing`; inspect that third-party tree only when explicitly needed.
- Use narrow commands for manual checks, e.g. `python -m hls4ml_pipeline status`.
  There is currently no established automated test suite; add focused tests only
  when they materially protect the change.

## CLI map

`python -m hls4ml_pipeline` provides `fetch`, `purge`, `manifest`, `status`,
`retry`, and registry reconstruction. See `README.md` and CLI help for exact
arguments. Labels are JSON inputs despite older README examples that may mention
CSV; rely on `cli.py` for current behavior.
