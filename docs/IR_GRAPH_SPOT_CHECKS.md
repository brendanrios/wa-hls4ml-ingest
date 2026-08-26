# LLVM IR → ProGraML graph spot-check checklist

This checklist is for auditing a saved `.ll` file against its saved graph JSON.
The companion script is `scripts/audit_ir_graph.py`; it is dependency-free:

```bash
python3 wa_hls4ml_ingest/scripts/audit_ir_graph.py \
  --ll data/ll/rule4ml/archive_1/0a71f622badcce1444e4220a7e8acd51.ll \
  --graph data/graphs/rule4ml/archive_1/0a71f622badcce1444e4220a7e8acd51.json \
  --focus '%isneg.i'
```

## A. File identity and pipeline provenance

- Confirm the graph UUID matches the `.ll` UUID.
- Confirm the graph was generated from the retained `.ll`, not an earlier IR.
- Check graph metadata: relation schema, hierarchy enrichment, intrinsic pruning,
  pragma injection, and source/compiler provenance.
- Repeat at least one sample from every kernel family and several archive levels.

## B. Instruction retention

- Count source instruction rows versus graph instruction nodes.
- Compare opcode histograms.
- Check that every ordinary source instruction has a graph node with matching
  `features.full_text` or at least matching opcode and function.
- Separately account for intentionally pruned `llvm.lifetime.*`, debug,
  `llvm.assume`, and similar non-hardware markers.
- Check that calls, invokes, returns, branches, switches, PHIs, loads, stores,
  casts, arithmetic, comparisons, selects, GEPs, atomics, and fences survive.
- Check that compiler initialization functions and external declaration stubs are
  removed only when documented.
- Check that duplicate textual instructions in different functions remain
  distinct by function/block ownership.

## C. Basic-block and function structure

- Every ordinary instruction has exactly one block membership edge.
- Every block has exactly one function membership edge.
- Every block has a sensible entry/exit and no cross-function CFG edge.
- Every conditional branch has the expected CFG successors.
- Every PHI has incoming control predecessors matching its incoming labels.
- Loop back-edges, unreachable blocks, and multiple exits are retained or
  removed only by an explicit rule.
- Calls point to the intended callee function; recursive and indirect calls are
  reported separately.
- Function roots, entry functions, and unreachable helper functions are sane.

## D. SSA definitions and data flow

- Every instruction result that is used has a defining instruction or explicit
  global/external origin.
- Every variable occurrence has exactly one `defines` edge, unless it is an
  explicitly documented external/global value.
- Every `operand` edge has an allowed endpoint: variable/constant → instruction.
- Operand positions are stable and correspond to the LLVM operand order.
- Compare a sample of arithmetic, call, PHI, branch, load, store, and GEP
  operands against the source text.
- Check that constants are not mistaken for variables and vice versa.
- Check repeated uses of the same SSA value: ProGraML may create separate
  variable-occurrence nodes, but they should share the same defining instruction.
- Check pointer/memory values: alloca → pointer occurrences, pointer casts,
  loads, and stores should remain connected through the pointer variable nodes.
- Do not expect a direct store → bitcast or store → load edge merely because both
  mention the same address; this graph is SSA/data-flow oriented, not a complete
  memory-dependence graph.
- If direct memory dependence is required, audit alias/points-to or memory-SSA
  edges separately; they are not supplied by the current canonical schema.

## D.1 Interprocedural dataflow intuition

- SSA values are function-scoped: a caller value cannot be directly used by a
  callee instruction. It must cross a call through an actual argument and a
  formal argument.
- Confirm that the caller actual operands are present on the call instruction.
- Confirm that callee formal arguments are present and used in the callee.
- Record whether the graph has an explicit actual→formal binding edge. The
  current canonical schema does not; it retains the callsite→function relation
  and separate local argument uses.
- For stream/pointer-heavy calls, decide whether that abstraction is adequate
  for the model. If end-to-end stream identity matters, add an explicit
  interprocedural binding relation or a call-argument mapping before claiming
  complete dataflow coverage.
- Similarly check return values: call-result SSA values and callee returns are
  not currently connected by a canonical data relation.

## E. Constants and literal handling

- Identify numeric scalar literals: `iN`, `float`, `double`, and `half` forms.
- Identify booleans: `i1 true` and `i1 false`.
- Identify null, undef, poison, zeroinitializer, and aggregate constants.
- Identify string/byte-array constants.
- Identify global-address/GEP operands.
- Confirm that literal operands become constant nodes when ProGraML considers
  them operands.
- Confirm that `align N`, calling-convention attributes, metadata tags, and
  instruction attributes are not incorrectly treated as data constants.
- Confirm that numeric indices inside GEPs are either intentionally represented
  as part of the aggregate/address constant or intentionally discarded.
- Check whether repeated identical literals are interned or represented as
  separate occurrence nodes, and ensure the choice is consistent.
- Check the graph tensorizer's handling of booleans and non-decimal literals.
- Check whether GEP/global-array constants retain array shape in the field that
  tensorization actually consumes; `features.full_text` alone is not enough if
  `node.text` is only the element pointer type.

## F. Type and memory representation

- Exercise ordinary `iN`, `float`, `double`, pointers, arrays, and nested arrays.
- Exercise AP integer/fixed types, unsigned variants, explicit signedness,
  quantization, overflow, and omitted default modes.
- Exercise streams, `nnet::array`, and shift registers.
- Check pointer depth for `*`, `**`, and casts.
- Check whether named wrapper structs become meaningful typed nodes or generic
  unknown structs.
- Check spatial shape preservation: `[4 x [8 x T]]` versus `[2 x [16 x T]]`.
- Check whether spatial array length and stream/packing length are being merged
  even though they have different hardware meanings.
- Check shift-register depth and any default-depth assumptions.
- Check AC types separately; they may not occur in the current Vitis-heavy data.

## F.1 Shared constant ownership

- Module-level constants must not inherit the current/default function or block.
- Expect `function=-1` and `block=-1` on constant nodes produced by ProGraML.
- Infer a constant's possible local owners only from its surviving constant →
  instruction operand edges.
- A constant used in two functions should be visible to both consumers, without
  becoming a child of an arbitrary initializer function.
- Do not use constant node metadata alone to assign a constant to one function.

## G. Pragma and enrichment integrity

- Every injected pragma has a valid target and expected directive type.
- Numeric pragma arguments are not confused with LLVM constants.
- Stream depths, array partition factors, pipeline II, unroll factors, and dataflow
  directives are attached to the intended node/function/block.
- Unmatched and ambiguous pragma attachments are counted and inspected.
- Check that enrichment does not alter the original instruction/data edges.

## H. Visualization checks

- Render a small local slice around an alloca → cast → store/load sequence.
- Render a PHI and its incoming branches.
- Render a loop with a back-edge.
- Render a call and its callee boundary.
- Render a GEP into a global array.
- Render a stream/nnet-array variable and its pragma.
- Render a constant-heavy operation and confirm constants are visible as operand
  nodes rather than being mistaken for instructions.
- Verify that the visualization includes all node types and relation labels;
  absence from a view may be a filtering/layout issue rather than graph loss.

## I. Checks that are not equivalence checks

These are model-design questions, not proof that ProGraML is faithful to LLVM:

- A constant shared by multiple functions should fan out to those consumers,
  but should not acquire one arbitrary function owner.
- A store and a later load of the same pointer are not guaranteed to have a
  direct edge; memory dependence requires alias/memory-SSA analysis.
- A pointer cast preserves a data-flow use of the pointer, but does not imply a
  semantic numeric conversion of the pointee.
- Removing lifetime/debug/assume markers may be sensible for hardware modeling,
  but it is a deliberate abstraction and should be evaluated separately from
  graph correctness.
- Collapsing repeated variable occurrences into owner-level dependencies is a
  visualization convenience; it is not an LLVM edge and must not be used to
  infer memory ordering.
