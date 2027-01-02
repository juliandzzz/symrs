# Semantic Modes & Verification Boundary

`symrs` enforces a sharp separation between **Domain-Certified Mode** and **Fast Algebraic Mode**. Callers choose the mode explicitly; domain guards are never silently dropped inside certified APIs.

## 1. Domain-Certified Mode (Default for `Expr` & `symrs::math`)

- **Contract**: Every partial operation (`x^-1`, `x^0`, `log`, `sqrt`, even-denominator `RationalPow`, division) attaches explicit `DomainCondition` restrictions to the resulting `Expr` node and propagates child restrictions upward.
- **Guarded rewriting**: `symrs_core::rewrite_bottom_up` and `symrs_core::simplify` always preserve source and rebuilt domain guards.
- **Fail-closed reasoning**: Domain implication (`crates/symrs/src/math/reasoning/domain_reasoning/`), guarded cancellation (`crates/symrs/src/math/simplify/guarded_cancellation.rs`), branch-aware simplification (`crates/symrs/src/math/simplify/branch_aware_simplify.rs`), limits, and checked integration return explicit unsupported/guarded outcomes rather than guessing sign or branch assumptions.

## 2. Fast Algebraic Mode (Explicit Opt-In)

- **Algebraic rewriting (`symrs_core::AlgebraicRewrite`)**: explicitly strips nested domain conditions (leveraging the cached `conditions_free` flag on `Node`) before and after applying rewrite rules. An algebraic rewrite is not a certificate for [integration](../math/calculus.md). Use `cert::integrate_formal` for local primitives and `integrate_interval` for real intervals.
- **Exact polynomial & rational rings (`symrs-algebra`)**: `Polynomial`, `CompactPoly`, `RationalFunction`, and `AlgebraicExtension` operate in total algebraic rings/fields where equivalence is algebraic rather than pointwise partial-function equality.
- **Modular lifting with verification**: `CompactPoly::gcd_zp64` and `solve_sparse_rational_modular` use 64-bit prime fields (`Zp64`) with exact division or residual checks. [HEP Laporta IBP](../physics/hep.md) checks independent held-out prime/point solves and checks the exact row space when at most one symbol remains. Held-out probes alone are not an exact row-space certificate.

## 3. Cleanroom & Verification Policy

- **Cleanroom MIT**: All implementations derive strictly from mathematical textbooks, peer-reviewed papers, and MIT/permissive public specifications.
- **Verification gates**: See the [workspace checks](https://github.com/juliandzzz/symrs/blob/main/AGENTS.md#verification-gates) for Rust tests, lints, and the Python suite. [External oracles and audits](../BENCHMARKS.md) record tested cases and their evidence; a differential test is not a proof over all inputs.
