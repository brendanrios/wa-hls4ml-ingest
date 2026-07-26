# Pragma attachment audit

This audit asks whether compiler-dump pragma semantics are attached to the
correct ProGraML functions, instructions, and variables. It is deliberately
separate from testing whether pragma features improve prediction accuracy.

Run the read-only audit with:

```bash
python scripts/audit_pragma_attachments.py \
  --ll-dir ../data/ll/conv1d/archive_1 \
  --graph-dir ../data/graphs/conv1d/archive_1 \
  --output /tmp/conv1d_archive_1_pragma_attachment_audit.json
```

The command does not compile, graph, inject, or modify the registry. It reads
the retained LLVM, pragma dumps, graph JSON, and referenced source lines.

## What the checks mean

### LLVM carriers

`llvm_carriers_by_directive` counts `xlx_*` bundles in LLVM. A missing carrier
does not mean that the source pragma was invalid: Vitis only materializes some
directives this way.

For a carrier attachment, check:

- the carrier directive equals the dump directive;
- the carrier operand identifies the reported target;
- the carrier belongs to the reported function or has explicit evidence of
  inlining/specialization from it.

Matching only a common target name such as `acc`, `mult`, or `biases` is not
sufficient when the same name occurs in many functions.

### Function attachment

The audit demangles graph function names and compares their function identifier
with `PragmaFunction` from the Vitis dump.

- `exact_matches_by_reason` is the conservative high-confidence count.
- `substring_only_by_reason` means the current injector found a function only
  because the reported name appeared somewhere inside the mangled name.
- `mismatches_by_reason` also includes specializations or inlined code that may
  be legitimate but require additional evidence.

Exact-name comparison is intentionally conservative. A mismatch is a review
queue, not automatic proof of an error. Cases such as `elu` attaching to
`relu`, however, are clear false positives.

### Variable identity

`named_target_attachment.fanout` retains its historical output name so old and
new graphs can be compared. The robust injector attaches to every variable
occurrence of the exact local object, or every constant occurrence of the exact
LLVM global symbol.

ProGraML can contain several nodes for one LLVM object, so fanout is expected:
all such occurrences should receive the pragma. Instruction edges occur only
when an instruction is itself the carrier or a coarse function-scope anchor,
not simply because the instruction text uses the object.

- `exact_name_variable_edges` contain `%target`;
- `alias_variable_edges` contain names such as `%target.addr`;
- `nodes_without_variable_anchor` found only instruction anchors.

These counts establish name consistency, not C++ object identity.

### Source provenance

`source_line_failures` means the recorded file and line no longer contain the
reported directive. This detects stale source as well as preprocessing changes
that corrupt line numbers.

`unmatched_records` are not automatically failures. Vitis dumps pragmas from
included templates that may never be instantiated. Leaving those records
unmatched is preferable to attaching them to an unrelated function.

## Conv1D archive 1 pre-change baseline

The baseline below was measured on 49 complete source/LLVM/dump/graph cases.
Another six retained LLVM/dump pairs had no graph and were excluded from graph
attachment checks.

One representative project (`03c73b3e-...`, source directory
`conv1d_16801_rf16383`) was recompiled and regraphed in a temporary directory.
Its new pragma dump was byte-identical to the retained dump, its carrier counts
were identical, and injection again produced 120 pragma nodes from 287 dump
records with 190 unmatched. The findings are therefore reproducible with the
current compiler and injector rather than an artifact of stale retained output.

### Carrier availability

Across all 55 LLVM files, carriers existed only for:

| Directive | Carriers |
| --- | ---: |
| `array_partition` | 1,684 |
| `reqd_pipe_depth` | 797 |
| `array_reshape` | 261 |

The observation that most pragma types have no `llvm.sideeffect` carrier is
therefore correct.

### Injection summary

| Attachment reason | Pragma nodes | Outgoing edges |
| --- | ---: | ---: |
| `llvm.sideeffect` | 1,287 | 2,377 |
| `llvm.sideeffect_fallback` | 1,166 | 2,332 |
| `named_target` | 1,268 | 30,530 |
| `function_entry` | 2,115 | 2,115 |

There were 15,831 dump records, of which 11,161 were left unmatched. Much of
this is expected included-template noise. The important failure mode is that
some of that noise was matched anyway.

### Function findings

Of 4,670 dump-derived injected nodes:

- 2,740 attached only to exact demangled function-name matches;
- 1,930 had at least one non-exact attached function;
- 1,800 had no exact candidate and relied on substring-style matching.

The current substring fallback is not robust. Confirmed examples include
pragmas reported for `elu` attached to the instantiated `relu` function.
Records for unused `conv_1d_latency_cl` templates were also paired with
same-directive/same-target carriers in unrelated resource implementations.

Inlining can explain some non-exact functions, but the current algorithm does
not establish inlining provenance. It simply scores directive, substring
function matches, and target-name overlap.

### Variable findings

Named-target attachment had:

- median fan-out 13 nodes;
- 90th-percentile fan-out 64 nodes;
- maximum fan-out 126 nodes;
- 17,310 instruction edges and 13,220 variable edges.

For example, the top-level `STREAM variable=layer22_out` pragma attached to 13
nodes: six ProGraML variable occurrences plus the allocation and six
instructions that mention `%layer22_out`. All refer to the intended name in the
intended `myproject` function, but this is a broad def/use broadcast rather than
one unambiguous variable-object attachment.

Template-local names are less safe. Names such as `weights`, `biases`, `acc`,
and `mult` occur in many instantiations, and current substring function
matching can expand them into unrelated functions.

Carrier directives were internally consistent, but 197 carrier-based nodes
with dump targets lacked an exact target variable anchor. Many of these use
LLVM global symbols (`@...`) rather than SSA names (`%...`); the current carrier
parser extracts only SSA names. Such carriers can therefore be greedily paired
using insufficient target evidence.

### Source-line finding

All 1,118 source-line failures came from `nnet_dense_resource.h`. The compiler
compatibility filter removes each unsupported `ROM_nP_BRAM` pragma together
with its newline. Later Vitis diagnostic line numbers in that file are shifted,
so the stored path remains correct but the line is not.

## Acceptance criteria for the robust injector

After changing the injector, treat these as acceptance criteria:

1. Pure substring-only function matches are zero. Use exact demangled
   identifiers or explicit, tested specialization/inlining mappings.
2. An uninstantiated dump record remains unmatched instead of borrowing a
   carrier from another function.
3. Every dump/carrier match has directive, owning-function, and target evidence.
   Global carrier operands must be parsed rather than ignored.
4. Variable pragmas fan out to all graph occurrences of one exact local or
   global object, without attaching to unrelated same-name objects or ordinary
   instruction uses.
5. Source paths and lines resolve to the same pragma. Compatibility edits must
   preserve newlines.
6. A stratified manual sample covers every directive and attachment reason,
   especially repeated template-local names.

The audit numbers should be interpreted alongside those manual traces. A low
unmatched count is not a success criterion: attaching an unused source-template
pragma incorrectly is worse than preserving it as unmatched metadata.

## Post-change representative validation

`conv1d_16801_rf16383` was recompiled and regraphed into `/tmp` after the
attachment changes; no retained dataset artifact was overwritten. Its 287 dump
records and 50 LLVM carriers produced:

- 50 `carrier_exact` nodes, including all 15 source `STREAM` records reconciled
  with `reqd_pipe_depth` carriers;
- 21 `variable_identity` nodes and 96 variable-occurrence edges, with no
  ordinary instruction-use edges;
- 84 `function_scope_entry` nodes;
- 229 deliberately unmatched dump records;
- zero substring-only or non-exact function attachments;
- zero carrier directive/target failures;
- zero source-line failures after preserving compatibility-edit newlines.

Four carrier edges target constant occurrences of exact LLVM globals. Those
occurrences may appear outside the reported function (for example in global
initialization), which is expected: the raw `@symbol` establishes shared object
identity and all occurrences receive the pragma.
