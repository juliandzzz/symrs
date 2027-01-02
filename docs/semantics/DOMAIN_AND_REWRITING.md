# Domain Conditions, Attributes, Assumptions & Rewriting Semantics

This document consolidates the semantic contracts implemented across `crates/core/` and `crates/symrs/src/math/{primitives,reasoning,simplify}/`. For real rational-power branch rules, see [RADICAL_SEMANTICS.md](RADICAL_SEMANTICS.md).

## 1. Normalization & Domain Propagation (`crates/core/src/expr/`)

- Constructors (`Expr::add`, `Expr::mul`, `Expr::pow`, `Expr::pow_rational`, `Expr::apply`) flatten associative sums/products, combine exact rational coefficients consistently across guarded unit and non-unit terms, reject undefined constant forms (`0^0`, `0^-n`, negative base with even-denominator rational exponent), and attach `DomainCondition` guards (`NonZero(e)`, `Predicate { name, args }`) to symbolic partial forms.
- Shared predicate identifier constants live at leaf level in `crates/symrs/src/math/primitives/domain_predicates.rs`.

## 2. Structural Symbol Attributes, Namespaces & AST Inspection (`crates/core/src/attributes/`)

- `SymbolRegistry` manages namespaces (`ns::name`), canonical aliases, string tags, domain flags (`Real`, `Integer`, `Positive`), and structural head attributes (`Symmetric`, `Antisymmetric`, `Cyclesymmetric`, `Flat`, `Linear`, `Scalar`).
- `canonicalize_attributes` applies guard-preserving normalization (argument sorting with antisymmetry parity/zeroing, minimal cyclic shift, associative flattening, and multilinear expansion with scalar extraction).
- `Expr::atom_kind` classifies expressions cleanly into `AtomKind::{Num, Var, Fn, Add, Mul, Pow}`.

## 3. Assumptions, Numeric Predicates & Piecewise (`crates/symrs/src/math/reasoning/`)

- **Numeric predicates (`numeric_predicates/`)**: exact real sign/positivity/non-zero certification via exact rational arithmetic and validated interval bounds.
- **Assumptions & domain reasoning (`assumptions/`, `domain_reasoning/`)**: three-valued `GuardResult` (`Satisfied`, `Violated`, `Unknown`) decides whether a `DomainCondition` follows from declared `Assumptions` facts.
- **Piecewise (`piecewise/`)**: guarded branch expressions with disjoint/ordered condition tracking and branch-local simplification.

## 4. Guarded, Branch-Aware & Multi-Stage Simplification (`crates/symrs/src/math/simplify/`)

- **Guarded cancellation (`guarded_cancellation.rs`)**: cancels common polynomial factors in rational quotients while retaining denominator `NonZero` guards.
- **Multi-stage & specialized simplification**: `trigsimp`, `radsimp`, `sqrtdenest`, `logcombine`, `complex_re`/`im`/`conjugate`/`expand`, `branch_aware_simplify`, `goal_simplification`, and bounded cost-guided `simplify_full`.

## 5. Pattern Matching, Replacement & Composable `Transformer` (`crates/core/src/`)

- **Matcher (`pattern/`, `conditional_matching.rs`)**: associative-commutative (`Add`, `Mul`) matching, sequence wildcards (`SeqOne` `x__`, `SeqZero` `x___`, including symmetric/antisymmetric heads), alternation (`Pattern::Alt`), optional wildcards (`opt_wildcard`, `opt_add_term`, `opt_mul_factor`, `opt_pow_exp`), level bounds, non-greedy matching, composable `PatternCondition` predicates, and `MatchLimits`.
- **Rewriting & `Transformer` (`rewrite.rs`, `replacement.rs`, `transformer.rs`)**: simultaneous `replace_multiple`, single-site `replace_iter`, guard-preserving `rewrite_bottom_up` / `simplify`, unchecked `AlgebraicRewrite`, and composable `Transformer` pipelines (`expand`, `replace`, `canonicalize`, `seq`, `repeat`, Rayon `map_terms`, `if_then`, `if_changed`, `break_chain`, `hold`).
