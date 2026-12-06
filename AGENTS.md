# AGENTS.md

Cold-start map and anti-debt governance contract for coding agents working in `SymRS` (MIT-licensed 32-crate Rust CAS workspace + standalone `symrs` Python bindings).

## Context Pointers (Read Before Acting)

- **Architecture & FR–DP coupling matrix**: read [ARCHITECTURE.md](ARCHITECTURE.md) before moving modules, adding crates, or changing cross-crate dependencies.
- **Domain specs & semantic contracts**: read [docs/README.md](docs/README.md) when modifying mathematical contracts, domain guides, or domain-condition invariants.
- **External formats & solver guarantees**: read [Interoperability & External Solvers](docs/compute/interoperability.md) before changing an exchange format or a `symrs.interop` export.

## 2D Repository Taxonomy & Ownership (Pure Virtual Workspace)

SymRS separates **Horizontal Cross-Cutting Backbones** from **Vertical Domains**, with corresponding guides under `docs/` and PyO3 bindings under `crates/python/src/`:

### 1. Kernel & Pure Mathematics (Horizontal Foundation)
- `crates/core/`: `Expr` DAG, `DomainCondition`, `SymbolRegistry` structural attributes/namespaces, AC/conditional/`opt_*`/sequence/alternation matching, guarded & `AlgebraicRewrite` engines, and composable Rayon `Transformer` pipelines.
- `crates/algebra/`: `Polynomial` & `CompactPoly`, rational functions, `Zp64` + `PrimePool` + CRT/Wang/Newton–EEA reconstruction, `Zp64`/Rayon modular GCD, univariate/multivariate & $\mathbb{Q}(\alpha)$ Trager factorization, certified modular-trace F4 + exact FGLM Gröbner bases (`Lex`/`Grevlex`), commutative algebra (quotient/saturation/radical/Hilbert/GTZ primary decomposition/Schreyer syzygies & Betti tables), noncommutative Gröbner bases, dense/sparse & Rayon modular matrices (`SparseMatrixZp64`), `high_precision`, certified `ball` arithmetic, and `ntheory`.
- [`crates/symrs/`](crates/symrs/): high-level math facade (`io/` Mathematica & MathML; `math/` primitives, special functions, Lazard CAD/real QE/Sturm–Habicht/SOS/Wu/LP & certified polyhedral homotopy solving, analysis + radii-polynomial fixed-point certification, reasoning, simplification, Risch & RUBI integration, summation/`rsolve`/holonomic/multivariate Ore/$q$-hypergeometric, numerics/VEGAS+/PDE discretization/`OptimizedProgram`, symbolic matrices, Lie/Clifford/Hopf/B-series/shuffle algebras, symmetric functions/Coxeter–Hecke/cluster combinatorics, and `math/diffeq/` ODE/PDE/differential-algebra engines: [ODE](docs/math/ode.md) · [PDE](docs/math/pde.md)).
- `crates/integrate/`: compile-time rule-based integrator — 345-rule indexed fast core + **7,426 active static-IR MIT RUBI rules** (198/198 active `Rubi.m` files, 5 provably unsound upstream rules quarantined) via multi-level `RubiDecisionTree` + `rubi_runtime` (zero runtime WL text parsing), `IntegrationTrace`, optional verification, and Rayon batch integration.
- [`crates/math/tensor/`](crates/math/tensor/): abstract indices, $\mathbb{Z}_2$-graded Butler–Portugal canonicalization, Young projectors, Bianchi/Schouten straightening, torsionful covariant commutators, and manifold IBP ([guide](docs/math/tensor_algebra.md)).
- [`crates/math/diffgeom/`](crates/math/diffgeom/): charts, metrics, connections, curvature, forms/frames, `petrov` (Newman–Penrose), `symmetry` (Killing/geodesics), `adm` (3+1), and `variation` ([guide](docs/math/differential_geometry.md)).
- [`crates/math/stats/`](crates/math/stats/): symbolic probability, conjugate Bayes, information measures, multivariate laws, factor-graph variable elimination, and algebraic statistics (toric/CI ideals, ML degree, identifiability) ([guide](docs/math/probability.md)).
- [`crates/math/sde/`](crates/math/sde/): Itô/Stratonovich calculus, Fokker–Planck/Feynman–Kac & moment ODEs, Malliavin/BEL weights, rough paths/signatures/regularity trees, and kernel generation ([guide](docs/math/stochastic_calculus.md)).
- [`crates/math/ant/`](crates/math/ant/): maximal orders, prime ideals and units; $p$-adic lifting, Galois/splitting fields, class fields, modular symbols, Kedlaya point counting, Thue/$S$-unit Diophantine equations, rational elliptic curves and modular forms ([guide](docs/math/ant.md)).
- [`crates/math/topology/`](crates/math/topology/): finite complexes, integral/field invariants, persistent homology, discrete Morse, fundamental groups, derived functors, knot polynomials, Khovanov homology, Steenrod algebra, and Adams Ext ([guide](docs/math/topology.md)).

### 2. Compute, HPC & Reasoning Backbones (Horizontal Cross-Cutting Engines)
- [`crates/compute/sparse-ad/`](crates/compute/sparse-ad/): graph-colored Jacobian/Hessian AD, KKT/multiple shooting, sparse interior-point NLP, C99/Rust kernel codegen, and symplectic integrators ([guide](docs/compute/sparse_ad.md)).
- [`crates/compute/distributed/`](crates/compute/distributed/): hybrid Distributed + Node-Local Rayon HPC backbone — `Communicator` trait (`LocalCluster`, `TcpCommunicator`, optional `--features mpi` `MpiCommunicator`), checksummed `SYMR` frames + canonical `wire::codecs` (`Expr`, `Symbol`, `BigInt`, `BigRational`, `Polynomial`, `UniPolynomial`), `CheckpointStore`, `distributed_map_ordered` & `distributed_rayon_map`, and cross-domain `workloads::{symbolic, reasoning, modular, hep_flow, integrate, vegas}` ([guide](docs/compute/distributed_hpc.md)).
- [`crates/cs/logic/`](crates/cs/logic/): exact Presburger Cooper QE, ACF quantifier elimination, QBF/Boolean games, propositional Craig interpolation, classical/intuitionistic/modal sequent calculi & Kripke countermodels, term rewriting/unification/LPO-KBO/Knuth–Bendix completion, untyped $\lambda$/SKI & Hindley–Milner/STLC types, and Brzozowski regex/rational weighted automata ([guide](docs/cs/logic.md)).
- [`crates/cs/verify/`](crates/cs/verify/): CDCL + exact NLSAT & CAD/QE SMT-NRA, exact virtual substitution, `symrs-logic` Presburger integer QE & Craig interpolation bridge, Hoare VCs, template/ideal-fixpoint invariants, ranking functions, SOS/Putinar/Lyapunov & rational Gram rounding, and independent proof certificate replay + Lean 4/Coq/Isabelle export ([guide](docs/cs/verification.md)).

### 3. Vertical Scientific, CS, Engineering & Bioscience Domains
- **Physics (`crates/physics/`, 9 crates)**:
  - [`hep/`](crates/physics/hep/) ([guide](docs/physics/hep.md)) · [`quantum/`](crates/physics/quantum/) ([guide](docs/physics/quantum.md)) · [`string/`](crates/physics/string/) ([guide](docs/physics/string.md)) · [`condmat/`](crates/physics/condmat/) ([guide](docs/physics/condmat.md)) · [`gravity/`](crates/physics/gravity/) ([guide](docs/physics/gravity.md)) · [`qft/`](crates/physics/qft/) ([guide](docs/physics/qft.md)) · [`statmech/`](crates/physics/statmech/) ([guide](docs/physics/statmech.md)) · [`continuum/`](crates/physics/continuum/) ([guide](docs/physics/continuum.md)) · [`amo-optics/`](crates/physics/amo-optics/) ([guide](docs/physics/amo_optics.md))
- **Computer Science (`crates/cs/`, vertical domains alongside `logic` & `verify`)**:
  - [`tcs/`](crates/cs/tcs/) (algorithms/master-Akra–Bazzi/potential/competitive, Boolean Fourier/decision-tree/communication, Pit/VP-VNP/permanent/monotone/communication algebraic complexity, resolution/Frege/PC/SOS proof complexity, spectral graph/Tutte/Lovász $\vartheta$/Kirchhoff, and tensor spectral geometry/LP–SOS certificates; [guide](docs/cs/tcs.md)) · [`crypto/`](crates/cs/crypto/) ([guide](docs/cs/cryptography.md)) · [`ml/`](crates/cs/ml/) (typed matrix calculus, exact certificates and witnesses; [guide](docs/cs/ml.md))
- **Engineering (`crates/engineering/`, 4 crates)**:
  - [`mechanics/`](crates/engineering/mechanics/) ([guide](docs/engineering/mechanics.md)) · [`control/`](crates/engineering/control/) ([guide](docs/engineering/control.md)) · [`dsp/`](crates/engineering/dsp/) ([guide](docs/engineering/signal_processing.md)) · [`circuits/`](crates/engineering/circuits/) ([guide](docs/engineering/circuits.md))
- **Bioscience (`crates/bioscience/`, 2 crates)**:
  - [`crnt/`](crates/bioscience/crnt/) ([guide](docs/bioscience/reaction_networks.md)) · [`bio/`](crates/bioscience/bio/) ([guide](docs/bioscience/bio.md))
- **Python Delivery**: [`pyproject.toml`](pyproject.toml), [`crates/python/`](crates/python/) (standalone PyO3 `abi3` crate outside root Cargo workspace, mirroring domains under `crates/python/src/math/` and `crates/python/src/domains/{physics,cs,engineering,bioscience}/`), [`python/symrs/`](python/symrs/), [`python/tests/`](python/tests/), [`demos/`](demos/), and [`skills/symrs/`](skills/symrs/).

## Hard Architectural & Anti-Debt Boundaries

1. **Cleanroom MIT**: never copy or inspect proprietary/source-available Symbolica or GPL CAS source code. Public docs, papers, textbooks, and MIT repos are fair references.
2. **Strict Directory Taxonomy (No Grab-Bags)**: never create `applications/`, `misc/`, `extra/`, or `utils/` directories. Every crate belongs strictly to `{core,algebra,symrs,integrate}`, `math/`, `compute/`, `physics/`, `cs/`, `engineering/`, or `bioscience/`, mirrored by `docs/<family>/` and the Python binding tree (see Python Delivery above).
3. **Organic Horizontal Backbone Reuse**: new features MUST compose existing horizontal backbones rather than reimplementing isolated loops or ad-hoc solvers:
   - Distribute multi-item sweeps via `symrs-distributed` (`distributed_rayon_map` + `wire::codecs`) so workloads scale uniformly from serial → Rayon → `LocalCluster` → TCP → MPI.
   - Route integer linear QE, Craig interpolation, sequents, rewriting, and automata through `symrs-logic`; route real semialgebraic SMT/SOS through `symrs-verify`; route sparse Jacobians/Hessians/NLP through `symrs-sparse-ad`; route numerical evaluation sweeps through `OptimizedProgram`.
   - Heavy batch APIs must be pure, deterministic, `Send + Sync`, and codec-serializable, with Rayon workload thresholds (keeping tiny inputs serial) and `py.detach` GIL release in `crates/python`.
4. **Acyclic FR–DP Layering**: follow the [direct dependency graph](ARCHITECTURE.md#dependency-layering-strictly-acyclic-dag). `symrs-ant` and `symrs-topology` depend on `symrs-core` and `symrs-algebra`, not on `symrs` or on each other. Put shared domain predicate constants in `crates/symrs/src/math/primitives/domain_predicates.rs`, never in `calculus` or `special`.
5. **No Interpreted Text-DSL Integrator**: rule-based integration lives in `crates/integrate/` using the compiled fast core plus offline-compiled binary static-IR RUBI tables (`rubi_tables.bin`, zero runtime WL parsing) with optional post-hoc verification.
6. **Rust `std`-Idiomatic Organization, Trait Placement & Zero Deprecation**:
   - **Capability modules + curated `prelude`**: organize each crate around orthogonal capability modules with a small curated `pub mod prelude;` (everyday types + traits); avoid piling new flat kitchen-sink re-exports onto crate roots.
   - **Trait placement & sealing**: co-locate domain traits with their owning capability module (conversion/extension traits re-exported in `prelude`, e.g., `IntoSymbol`, `ExprExt`, `RewriteRule`, `CoefficientDomain`, `Communicator`, `WireCodec`), seal closed traits uniformly via a private `mod sealed { pub trait Sealed {} }`, and define crate-level `pub type Result<T> = std::result::Result<T, CrateError>;` where a crate has a canonical error enum.
   - **Uniform module layout & `*Limits` builders**: pick ONE directory-module style per crate (`foo/mod.rs` consistently wherever subdirectories exist; never mix `foo/mod.rs` and `foo.rs + foo/` in the same `src/`), implement `Default + Clone + Copy + Debug` + `#[must_use] pub const fn with_*` builders on `*Limits` structs, organize files top-down, maintain 0 `deslop-please` diagnostics (no waivers), and keep standalone Rust benchmarks in top-level `benches/` (`symrs-benches`, `harness = false`) and Rust examples in top-level `examples/` (`symrs-examples`).
   - **Delete superseded APIs directly**: never leave `#[deprecated]` shims, legacy serialization paths, or dead compatibility aliases behind—update callers and delete obsolete code in the same change.
7. **Domain Guide, Figure & Stub Parity Contract (Mandatory for Every New/Changed Domain)**: no domain crate or Python module is complete until it ships ALL FOUR:
   - `docs/<family>/<domain>.md` in the standard user-guide template (`Quick Start` + runnable Python verified against tests + displayed LaTeX + `![...](../assets/figures/<domain>.svg){ .domain-figure }` + `Core Workflows` + updated `Module Map & Reference`),
   - a live figure generator in `docs/scripts/generate_domain_figures.py` writing `docs/assets/figures/<domain>.svg` computed directly by `symrs`,
   - complete `.pyi` type stubs (`python/symrs/_*_stubs.pyi` / `_symrs.pyi`) covered by `ty check` and `python/tests/test_typing_contracts.py`,
   - synchronized entries in `zensical.toml`, `python/symrs/_api_catalog.py`, `docs/README.md`, `docs/index.md`, `README.md`, `ARCHITECTURE.md`, `AGENTS.md`, and `skills/symrs/SKILL.md`.
8. **Jupyter Rich Display Parity Contract**: every primary user-facing `#[pyclass]` across all domains MUST implement native Jupyter rich display using `crates/python/src/display/` (`_repr_latex_` for algebraic/symbolic objects, `_repr_html_` for certificates/tables/proof trees/reports, and `_repr_svg_` for graphs/automata/circuits/trees/sparsity patterns), paired with `symrs.init_printing()` container formatting, `lambdify()`, and PEP 562 lazy submodule imports in `python/symrs/__init__.py`.

## Mandatory Verification Gates

Run before completing any change (all commands are wrapped in [`justfile`](justfile): `just check-rust`, `just check-py`, `just docs-build`, or `just ci`; run `just` to list all recipes):
```sh
# Rust workspace (all 32 crates) — use `.cargo/cranelift.toml` with nightly Cranelift for all local debug/test builds
cargo +nightly --config .cargo/cranelift.toml nextest run --workspace --all-targets
cargo +nightly --config .cargo/cranelift.toml test --workspace --doc
# (Stable fallback without nightly cranelift: `cargo nextest run --workspace --all-targets` / `cargo test --workspace --doc`)
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
deslop-please --lang rust

# TOML hygiene
tombi lint --error-on-warnings
tombi format --check
```

For Python bindings (`crates/python` is excluded from root Cargo workspace; `pyproject.toml` is at repo root) & Docs:
```sh
cargo clippy --manifest-path crates/python/Cargo.toml --all-targets -- -D warnings
cargo fmt --manifest-path crates/python/Cargo.toml -- --check
(cd crates/python && deslop-please --lang rust)
maturin develop --release
ruff check python demos docs/scripts
ty check python/symrs demos scripts python/tests/test_typing_contracts.py
pytest python/tests -q
uv run --group docs python docs/scripts/gen_ref_pages.py
uv run --group docs zensical build --strict
```

When hot paths change, refresh benchmarks **on an idle machine** (no concurrent builds/tests) and update `README.md` + `docs/BENCHMARKS.md`:
```sh
python scripts/bench_sympy_vs_symrs.py
```
