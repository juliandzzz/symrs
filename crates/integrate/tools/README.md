# Offline RUBI compilation

The integration engine consumes ordinary static Rust `integ_rule!` descriptors.
This maintainer tool is not linked into the library or run by Cargo.

From the repository root, with Python 3.11+, Git, and `rustfmt` installed:

```sh
python3 -B crates/integrate/tools/rubi_compile.py /path/to/Rubi
python3 -B crates/integrate/tools/rubi_compile.py /path/to/Rubi --check
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -p no:cacheprovider crates/integrate/tools
```

Use the upstream checkout revision recorded in `rubi_chapters.toml`. The tool
reads `Rubi/IntegrationRules` without executing Wolfram Language or changing
upstream files. Selected source lines become stable trace IDs, such as
`rubi-1.1.1.2-6`. The original MIT terms are in `RUBI-LICENSE`.

## Extending the selection

1. Inspect upstream chapter rules (`--list --chapter 1` lists candidates
   expressible by the compiler; it is **not** an integrability or soundness check).
2. Select a source file and exact rule lines in `rubi_chapters.toml`. Leave
   unknown predicates and branch-specific transformations outside the selection.
   Use `module = "chapter.section"` to partition a large generated chapter.
   A specialization such as `F = "E"` instantiates an upstream parameter
   before matching Rust’s canonical natural-exponential form.
3. Add real-domain, distinct examples to the chapter corpus and check their
   verification reports and traces. Choose the rank by specificity relative
   to existing rules. A recursive rule must make progress toward covered
   subproblems; the runtime does not backtrack to alternatives after accepting it.
4. Regenerate and run the offline `--check` and Rust workspace gates.

The compiler lowers structural patterns, exact scalar guards, and additive
plans with constant-weight recursive integrals. Unsupported syntax or an
unknown selected rule fails generation. Some upstream algorithms need local
Rust adaptations, for example polynomial expansion in a transformed variable;
curated rules are kept separately from generated chapters and cite their source
sections. This is a conservative real subset, not a Wolfram interpreter or a
port of RUBI’s full rule tree.

## Full static IR compiler

The full compiler builds the production tables for `symrs-integrate`. Cargo uses
the committed tables; only regeneration needs a RUBI checkout and Python.

```sh
python3 -B crates/integrate/tools/rubi_full_compile.py --audit /path/to/Rubi
python3 -B crates/integrate/tools/rubi_full_compile.py /path/to/Rubi --emit crates/integrate/src/rubi_ir/generated
python3 -B crates/integrate/tools/rubi_full_compile.py /path/to/Rubi --emit crates/integrate/src/rubi_ir/generated --check
```

`--check` compares every generated file without changing the output. Use a
fresh output directory for `--section PREFIX`, `--limit N`, or
`--include-unloaded` samples; the generator refuses to overwrite a tree that
contains unexpected files.

Default emission follows the active `Rubi.m` loader sequence and authored
order within each source file, **not** a Wolfram snapshot of `DownValues[Int]`.
The audit selects the non-display `$LoadShowSteps` branch and counts files that
`Rubi.m` never loads. The generated `sources.tsv` records coverage for every
selected file, including those with no supported rules. All 7,431 active rules
in the pinned corpus lower, including the 21 curried derivative rules. The audit
and manifest count provably wrong upstream formulas separately; their authored
forms are lowered for audit but not dispatched. `--include-unloaded` adds the
dormant files before the active terminal fallback. A lowered rule can still
require host operations or encounter unsupported inputs; the audit lists those
dependencies separately.

Generated Rust shards contain typed rules, patterns, and opcodes. The compact
opcode stream holds little-endian `u16` indices into that typed dictionary; the
VM reads these directly from static storage, without parsing or allocation.

The index admits only compatible root/exponent rows and required function heads.
Keys are conservative: a rule with a generic pattern (for example `F_^u_` in
the exponential chapter) is not excluded by its chapter number. The runtime
merges postings in compiled order, including for mixed-head inputs.

To benchmark static RUBI dispatch in release mode:

```sh
cargo bench -p symrs-integrate --bench rubi_dispatch
```
