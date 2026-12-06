# SymRS Logic

Exact decision procedures for symbolic logic and formal languages. Use this crate when an answer needs a proof, a witness, a countermodel, or a symbolic projection rather than a numerical approximation.

## Quick start

A modal axiom can be checked in different frame classes without changing its syntax. Here `□p → p` has a countermodel in K but a proof in T:

```rust
use symrs_logic::{LogicLimits, ModalFormula as F, Sequent, SequentLogic as L};
use symrs_logic::sequent::{SequentResult, decide, verify_countermodel, verify_proof};

let p = F::atom("p");
let goal = Sequent::goal(F::Imp(Box::new(F::Box(Box::new(p.clone()))), Box::new(p)));
let limits = LogicLimits::default();
match decide(&goal, L::K, &limits)? {
    SequentResult::Countermodel(m) => assert!(verify_countermodel(&goal, &m, L::K, &limits)?),
    SequentResult::Proof(_) => unreachable!(),
}
match decide(&goal, L::T, &limits)? {
    SequentResult::Proof(proof) => assert!(verify_proof(&goal, &proof, L::T, &limits)?),
    SequentResult::Countermodel(_) => unreachable!(),
}
# Ok::<(), symrs_logic::LogicError>(())
```

## What each module decides

| Module | Input | Result |
| --- | --- | --- |
| `qe` | Quantified linear integer arithmetic, polynomial equations/inequations over an algebraically closed characteristic-zero field, or Boolean games | Quantifier-free integer or polynomial formula; ordered integer witnesses; winning Boolean strategy; or an automatically verified Craig interpolant for an implication |
| `sequent` | Classical or intuitionistic propositional sequents, or modal sequents in K/T/S4/S5 | Replayable proof or finite Kripke countermodel; the countermodel checker tests both the frame and the truth values |
| `rewriting` | First-order terms, equations, a symbol precedence, and (for KBO) weights | Idempotent MGU, normal forms, critical pairs, termination/confluence checks, or an interreduced completion |
| `lambda_calc` | Named λ/SKI terms, let-polymorphic ML expressions, or explicitly typed proof terms | Capture-avoiding reduction traces, bounded common-reduct witnesses, bracket abstraction, principal types and constraint traces, or a Curry–Howard type check |
| `automata` | Extended regular expressions over Unicode scalar values or finite linear representations over the rationals | Derivative DFA, rational series weights, minimal weighted representation of Hankel-rank dimension, or a shortest distinguishing word |

ACF projection is **constructible**: `∃x. xy = 1` yields the condition `y ≠ 0`, not the whole affine line. Weighted equivalence compares exact rational series, not just the languages on which their weights are nonzero.

## Interpreting a bounded result

All searches take `LogicLimits`. A limit error is **not** unsatisfiability, inequivalence, nontermination, or a countermodel. In particular, untyped λ reduction and Knuth–Bendix completion need not terminate without limits. Completion can also report that the selected ordering could not orient an equation. A bounded joinability search with no common reduct does not decide unrestricted nonjoinability.

Run `cargo test -p symrs-logic --all-targets` for the decision and certificate regressions, or `cargo doc -p symrs-logic --open` for the API. See the [workspace guide](../../../AGENTS.md) for development conventions.
