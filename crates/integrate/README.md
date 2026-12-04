# symrs-integrate

`symrs-integrate` is the rule-based symbolic integration crate for `SymRS`.
It computes real elementary and special-function antiderivatives directly on
`symrs_core::Expr` using two compiled stages:

1. **Fast indexed core (339 rules)** — compiled Rust pattern-action rules for
   common algebraic, trigonometric, hyperbolic, exponential, logarithmic, and
   special-function forms.
2. **Static RUBI engine (7,426 rules)** — an offline-compiled binary table
   (`rubi_tables.bin`) lowered from Albert Rich's MIT-licensed **RUBI**
   (*Rule-based Integration*) collection. There is no Wolfram Language parser
   or runtime rule text loading.

For Python usage (`symrs.integrate`, `symrs.calculus.integrate_rules`), see the
[Calculus guide](../../docs/math/calculus.md).

## Rust Quick Start

```rust
use symrs_core::{Expr, Symbol};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, VerificationMode, integrate};

let x = Symbol::new("x");
let expr = Expr::apply("exp", [Expr::mul([Expr::integer(2), Expr::symbol("x")])]);
let options = IntegrateOptions::default()
    .with_trace(true)
    .with_verification(VerificationMode::Both);
let result = integrate(&expr, &x, &options).expect("valid integration input");
assert!(matches!(result.outcome(), IntegrateOutcome::Solved(_)));
assert!(result.verification().unwrap().is_verified());
```

## Key APIs

- `integrate(&expr, &var, &options)` runs the 339-rule core and falls back to
  the 7,426-rule static RUBI table on a no-rule or cycle stop.
- `integrate_rubi_ir(&expr, &var, &options)` dispatches directly to the static
  RUBI decision tree.
- `integrate_batch` / `integrate_rubi_ir_batch` run batches in parallel with
  Rayon while preserving input order and thread-independent traces.
- `IntegrateLimits` bounds recursion depth, expression nodes, rule steps, and
  match effort. `IntegrateOutcome::Partial` keeps an `Integrate(f, x)`
  placeholder for unfinished subproblems, and `stop()` distinguishes no-rule,
  cycle, and budget stops.
- `integ_rule!` / `rule_set!` / `integrate_with_rules` let Rust callers define
  and run custom compiled rule tables.

## Mathematical Scope & Verification

- **Covered families**: rational functions, binomial and trinomial algebraic
  forms, quadratic/quartic radicals, circular and inverse circular functions,
  hyperbolic functions, exponentials, logarithms, and special-function
  antiderivatives (`erf`, `Erfi`, `ExpIntegralEi`, `SinIntegral`, `CosIntegral`,
  `SinhIntegral`, `CoshIntegral`, `LogIntegral`, `PolyLog`). The rule engine is
  a broad heuristic table, not a complete decision procedure.
- **Local real domains**: rule-based integration intentionally runs in fast
  algebraic mode and discards input domain predicates. Returned antiderivatives
  hold locally on real intervals where both expressions are defined, and
  symbolic denominator parameters are treated as generically nonzero.
- **Optional verification**: `VerificationMode::{Symbolic, Numeric, Both}`
  checks the returned antiderivative without influencing rule selection.
  Symbolic verification differentiates the result and tests `F' - f = 0` under
  bounded exact normalization; numeric verification compares finite differences
  at deterministic real sample points (a sanity check, not a domain proof).

## Running Tests & Maintainer Tools

```sh
cargo test -p symrs-integrate
cargo bench -p symrs-integrate --bench rubi_dispatch
```

- Maintainer offline RUBI table compiler: [tools/README.md](tools/README.md)
- Workspace architecture and contributor gates: [AGENTS.md](../../AGENTS.md)
