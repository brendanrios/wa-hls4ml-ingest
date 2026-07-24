# Structured pragma schema

`hls4ml_pipeline` injects Vitis pragmas as nodes with `type: 3` and
`text: "pragma.<directive>"`. Schema version 2 makes the compiler dump the
authoritative semantic source and uses `llvm.sideeffect` carriers only for
precise graph attachment.

Each injected pragma node has these single-value feature lists:

- `schema_version`: currently `"2"`;
- `directive`: normalized lowercase directive name;
- `raw_options`: lossless `PragmaOptions` text from Vitis;
- `arguments_json`: JSON object mapping normalized keys to lists of values;
- `carrier_arguments`: raw LLVM carrier operands, when present;
- `target_names`, `source_file`, and `source_line`: provenance;
- `anchor_reason`: `llvm.sideeffect`, `named_target`, `function_entry`, or
  `llvm.sideeffect_fallback`.

Target names are represented semantically by `FLOW_PRAGMA` edges and are not
included in learned node features. Scalar carrier constants are retained as
`_carrier_arg_<position>` arguments because their directive-specific meaning is
not stable enough to guess in the producer.

Compiler dump records that cannot be tied to an instantiated graph function
are kept under top-level `pragma_injection.unmatched_records`. They are not
injected as model nodes because included template headers can contain valid
pragmas for functions that are absent from the synthesized CDFG.

`ll-hls4ml` uses a deliberately closed feature schema. Selected
resource/timing-relevant directives receive named numeric value/mask slots and
named categorical flags. Other known directives receive only their directive
ID; unknown directives map to `UNK`. Unlisted arguments are not tensorized.
They remain losslessly available in `arguments_json`, `raw_options`, and the
durable `.pragmas.log` so the explicit schema can be extended and graphs
regenerated without recompiling LLVM.
