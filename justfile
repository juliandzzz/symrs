# SymRS developer task runner (`just --list` to inspect recipes).
set shell := ["bash", "-euo", "pipefail", "-c"]

export PATH := justfile_directory() / ".venv/bin:" + env_var("PATH")
cargo_fast := "cargo +nightly --config .cargo/cranelift.toml"

# List available recipes
default:
    @just --list --unsorted

# --- Rust Workspace (31 crates) ---

# Run workspace tests via nightly Cranelift + nextest (pass extra filters, e.g. `just test -p symrs-hep`)
test *args:
    {{cargo_fast}} nextest run --workspace --all-targets {{args}}

# Run workspace tests with stable rustc (fallback without nightly Cranelift)
test-stable *args:
    cargo nextest run --workspace --all-targets {{args}}

# Run workspace doctests via nightly Cranelift
doctest *args:
    {{cargo_fast}} test --workspace --doc {{args}}

# Run clippy with -D warnings on root workspace and standalone crates/python
clippy:
    cargo clippy --workspace --all-targets -- -D warnings
    cargo clippy --manifest-path crates/python/Cargo.toml --all-targets -- -D warnings

# Format Rust (root + crates/python) and TOML files in place
fmt:
    cargo fmt --all
    cargo fmt --manifest-path crates/python/Cargo.toml
    tombi format

# Check Rust (root + crates/python) and TOML formatting without modifying files
fmt-check:
    cargo fmt --all -- --check
    cargo fmt --manifest-path crates/python/Cargo.toml -- --check
    tombi format --check

# Lint and format-check all TOML manifests
lint-toml:
    tombi lint --error-on-warnings
    tombi format --check

# Run Rust architectural linter (0 diagnostics required)
deslop:
    deslop-please --lang rust
    (cd crates/python && deslop-please --lang rust)

# Compile all Rust benchmark targets without running them
bench-compile:
    cargo bench --workspace --no-run

# Run all Rust workspace verification gates
check-rust: fmt-check lint-toml clippy deslop test doctest

# --- Python Bindings (symrs) ---

# Build and install the release PyO3 wheel into the active virtualenv
py-build:
    maturin develop --release

# Fast incremental optimized PyO3 build for local iteration (dev-release)
py-build-fast:
    maturin develop --profile dev-release

# Run Ruff and ty typechecks (default Python + Python 3.9 floor)
py-lint:
    ruff check python demos docs/scripts scripts
    ty check python/symrs demos/*.py scripts python/tests
    ty check --python-version 3.9 python/symrs demos/*.py scripts python/tests

# Run the Python test suite (pass extra pytest args, e.g. `just py-test -k spectral`)
py-test *args:
    pytest python/tests -q {{args}}

# Build Python bindings and run all Python lint + test gates
check-py: py-build py-lint py-test

# --- Documentation & Figures ---

# Regenerate API reference pages and build Zensical docs strictly
docs-build:
    uv run --no-sync --group docs python docs/scripts/gen_ref_pages.py
    uv run --no-sync --group docs zensical build --strict

# Serve Zensical documentation site locally
docs-serve:
    uv run --no-sync --group docs python docs/scripts/gen_ref_pages.py
    uv run --no-sync --group docs zensical serve

# Regenerate domain guide SVGs and README light/dark benchmark SVGs
figures:
    uv run --group demos python docs/scripts/generate_domain_figures.py
    python docs/scripts/generate_readme_figures.py

# --- Benchmarks & Full CI Mirror ---

# Run SymPy vs symrs Python benchmarks (optional category: algebra|calculus|batch_symbolic|numeric)
bench category="":
    if [ -n "{{category}}" ]; then python scripts/bench_sympy_vs_symrs.py --category {{category}}; else python scripts/bench_sympy_vs_symrs.py; fi

# Exercise differential checks and the benchmark harness, not a performance threshold
check-seams:
    python scripts/diff_sympy_vs_symrs.py --fail-on-wrong
    python scripts/bench_sympy_vs_symrs.py --repeats 1

# Check nonlinear real formulas and exact SymRS models against Z3 (requires z3 on PATH)
verify-z3:
    python scripts/verify_z3_qfnra.py

# Run the full local verification gate (Rust + Python + seams + Docs)
ci: check-rust check-py check-seams docs-build
