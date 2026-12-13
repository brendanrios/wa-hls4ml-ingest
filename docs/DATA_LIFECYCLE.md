# Data lifecycle

`data_dir` and `bambu_data_dir` are stateful and excluded from version control. Keep retained sources, labels, registry and manifests; LLVM and graphs can be rebuilt, but may be expensive to regenerate. Back up the registry, manifests, graphs and source before purging or regenerating data.

## Retained source

A compact snapshot is stored under `source/<type>/archive_<n>/<project>/`. It contains `hls4ml_config.yml` and `firmware/`. With `retain_model_ir` enabled, it also contains a compressed, checksummed model bundle in `model_ir/`; redundant `firmware/weights/*.txt` files are omitted. Snapshots without model bundles remain valid compilation inputs but cannot necessarily regenerate a Bambu project.

To produce a separate regenerable snapshot without modifying the retained copy:

```bash
python scripts/materialize_model_ir.py DATA_SOURCE_PROJECT /tmp/regenerable-project
```

The extraction cache and tarballs are controlled separately by the cleanup settings in `config.json`. `delete_ll_after_graph` controls LLVM retention. Record toolchain versions, the pipeline revision and graph schema with a dataset release.

## Recovery

Use `reconstruct-registry` to rebuild registry state from local artifacts; inspect its `--help` and use `--dry-run` first. Retry or force only the stage that needs rebuilding. A graph can be rebuilt from retained LLVM and its directive dump; source can be used to recompile. Redownload only when the necessary local source is absent. Before purging, verify project statuses, graph and label counts, and backups.
