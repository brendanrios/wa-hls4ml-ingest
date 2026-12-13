# Agent guide

This repository owns wa-hls4ml acquisition, retained snapshots, labels, manifests, registry and orchestration. Compiler and graph semantics belong in `../hls-ir-graph`; modeling belongs in `../hls-surrogate-lab`.

Treat configured data roots as stateful research data. Do not run broad downloads, reconstruction, retries, purges or regeneration for validation. Preserve registry consistency and existing snapshots containing only `firmware/` and `hls4ml_config.yml`.

Run standard-library `unittest` with temporary directories and the pipeline environment. Keep generated data outside version control.
