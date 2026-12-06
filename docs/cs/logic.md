# Symbolic Logic and Formal Languages

Use `symrs.logic` to eliminate a quantified variable, extract an integer witness, replay a proof or countermodel, or find a word that distinguishes two automata. For propositional queries, use `BoolExpr`, `satisfiable`, and `entails` directly; the `qe`, `sequent`, `rewriting`, `lambda_calc`, and `automata` namespaces handle richer objects.

## Quick Start

Project the integer points on $y = 2x + 1$ for $0 \le x \le 3$ onto the $y$ axis. Construct a linear term from its constant and a mapping of variable names to coefficients; then eliminate $x$ and test which values satisfy the remaining formula.

```python
from symrs.logic import qe

Term, Formula = qe.LinearTerm, qe.PresburgerFormula
x, y = Term.variable("x"), Term.variable("y")
line = Formula.eq(y, Term(1, {"x": 2}))
window = Formula.le(Term(0), x) & Formula.le(x, Term(3))
projected = qe.eliminate_presburger(Formula.exists("x", line & window))

feasible = []
for value in range(11):
    query = Formula.exists("y", projected & Formula.eq(y, Term(value)))
    if qe.decide_presburger(query):
        feasible.append(value)
assert feasible == [1, 3, 5, 7]
```

$$
\exists x \in \mathbb{Z}:\; 0 \le x \le 3 \land y = 2x + 1
\quad\Longleftrightarrow\quad 1 \le y \le 7 \land y \equiv 1 \pmod{2}.
$$

![Bounded integer lattice points on y = 2x + 1 and the derivative DFA for a*β](../assets/figures/logic.svg){ .domain-figure }

*The lattice panel shows the feasible pairs before projecting onto $y$. In the automaton, any number of `a` transitions may precede the final `β` that reaches an accepting state.*

`eliminate_presburger` preserves free variables; `decide_presburger` requires a closed sentence. For a leading existential block, `existential_witnesses` returns pairs in binder order rather than a dictionary, so repeated names are not lost. When working over an algebraically closed field instead of the integers, `eliminate_acf` produces a constructible projection: eliminating $x$ from $xy = 1$ gives $y \ne 0$.

## Core Workflows

### Check proofs and countermodels

Necessity implies truth on reflexive frames (`T`), but not on unrestricted frames (`K`). Try the same sequent in both logics and replay the proof or countermodel returned by the solver.

```python
from symrs.logic import sequent

F, L = sequent.Formula, sequent.SequentLogic
p = F.atom("p")
goal = sequent.Sequent.goal(F.imp(F.box(p), p))
model = sequent.decide(goal, L.K).countermodel
assert model is not None and sequent.verify_countermodel(goal, model, L.K)
proof = sequent.prove(goal, L.T)
assert proof is not None and sequent.verify_proof(goal, proof, L.T)
```

### Compile and compare regular languages

Compile `a*β` to a DFA using regular-expression derivatives. Then compare it with a language that also admits the one-character word `λ`. The comparison returns a shortest distinguishing word or `None` when the languages agree.

```python
from symrs.logic import automata

R = automata.Regex
a, beta = R.literal("a"), R.literal("β")
language = R.concat([a.star(), beta])
dfa = language.to_dfa()
assert dfa.is_match("aaaβ") and not dfa.is_match("aaa")
broader = R.union([language, R.literal("λ")])
assert language.counterexample(broader) == "λ"
```

For rational weighted automata, use `minimize()` for Hankel-rank reduction or `distinguishing_word()` to compare whole series. Equal support is not sufficient: two machines can assign different weights to the same word.

### Trace a capture-avoiding beta reduction

Substitute a free $y$ into $(\lambda x.\,\lambda y.\,x)\,y$. The inner binder must be renamed so that the argument is still free after substitution. Compare the result up to alpha-equivalence rather than relying on the particular fresh name.

```python
from symrs.logic import lambda_calc

T = lambda_calc.LambdaTerm
x, y = T.var("x"), T.var("y")
redex = T.app(T.abs("x", T.abs("y", x)), y)
one_step = lambda_calc.reduce_trace(
    redex, lambda_calc.LambdaStrategy.NormalOrder, lambda_calc.LambdaRules.Beta
)
assert len(one_step) == 1
assert lambda_calc.alpha_equivalent(one_step[0].result, T.abs("z", y))
```

Use `rewriting.unify` instead when working with first-order terms and needing a most general substitution. A Knuth–Bendix completion can report an unorientable equation rather than return a rule system.

## Module Map & Reference

| Python Module | Rust Source | Highlights |
| :--- | :--- | :--- |
| `symrs.logic.qe` | `crates/cs/logic/src/qe/` | Cooper elimination for linear integer arithmetic and divisibility, ordered existential witnesses, algebraically closed characteristic-zero field projection, quantified Boolean games with strategy certificates, and Craig interpolation |
| `symrs.logic.sequent` | `crates/cs/logic/src/sequent/` | G3c and G4ip propositional calculi, K/T/S4/S5 modal logics, and replayable proofs or finite Kripke countermodels |
| `symrs.logic.rewriting` | `crates/cs/logic/src/rewriting/` | First-order unification, term normalization, critical pairs, LPO/KBO termination orders, and Knuth–Bendix completion |
| `symrs.logic.lambda_calc` | `crates/cs/logic/src/lambda_calc/` | Capture-avoiding lambda reduction, SKI bracket abstraction, Hindley–Milner Algorithm W, and simply typed Curry–Howard proof terms |
| `symrs.logic.automata` | `crates/cs/logic/src/automata/` | Brzozowski derivatives, DFA equivalence, rational weighted series, Hankel-rank minimization, and shortest distinguishing words |

### Interpret bounded results

Most search and verification operations accept `limits=LogicLimits(...)` to bound work, structure size, and depth within a call. A limit error is a `ValueError`, not a negative decision: it does not prove that no witness exists, that two languages differ, or that a reduction cannot terminate. Untyped normalization and completion need not terminate without bounds.

A Boolean-game result includes a strategy whether the verifier or the falsifier wins. Sequent search yields a proof or a countermodel; the countermodel checker tests both the frame conditions and the truth values.

See the [Python facade](../../python/symrs/logic.py), [type signatures](../../python/symrs/_logic_stubs.pyi), and [native bindings](../../crates/python/src/domains/cs/logic/mod.rs) for the exposed API. The [crate guide](https://github.com/juliandzzz/symrs/blob/main/crates/cs/logic/README.md) covers Rust usage; the [Python tests](../../python/tests/test_logic_theory.py) check exact results and boundary cases.

[Documentation Index](../index.md)
