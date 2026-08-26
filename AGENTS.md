# wa-hls4ml-ingest agent guide

## Scope

This repository owns only wa-hls4ml acquisition and dataset state: archive
download/extraction, minimal retained snapshots, labels, manifests, registry,
and orchestration. Backend compilation and graph semantics belong in the sibling
`../hls-ir-graph` repository. Modeling belongs in `../hls-surrogate-lab`.

Start with `pipeline/{config,processor,downloader,model_ir,registry}.py`. The
`compiler.py` and `grapher.py` files are intentionally thin registry adapters to
`hls_ir_graph`; do not rebuild frontend logic here.

## Safety

- Treat configured `data_dir` as stateful research data. Never run broad fetch,
  reconstruct, retry, purge, or regeneration commands for validation.
- Do not modify existing retained projects to add model bundles. The bundle
  policy applies when a project is newly extracted from a downloaded archive.
- Tests must use temporary directories and standard-library `unittest` through
  the `pipeline-env` Conda environment.
- Keep registry transitions consistent with filesystem effects and preserve
  legacy snapshots that contain only `firmware/` plus `hls4ml_config.yml`.

## Artifact handoff

The dataset layout supplies written project source, explicit LLVM/directive
paths, labels, and output graph paths to `hls-ir-graph`. `hls-surrogate-lab`
consumes frozen manifests and graph JSON; it must not depend on this package's
internal registry implementation.
