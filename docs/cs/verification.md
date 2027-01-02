# Program Verification

Use this guide to find a point satisfying nonlinear real constraints, check an annotated polynomial program, or search for exact polynomial positivity certificates. SymRS distinguishes a proof, a counterexample, and an inconclusive search.

## Quick Start

Find a point inside a disk of radius 2 and strictly above a parabola. Combine the comparisons with `&`; each exact coordinate comes with its own single-variable defining polynomial and isolating interval.

```pycon
>>> from symrs import E, symbols
>>> x, y = symbols("x", "y")
>>> region = (x**2 + y**2 <= 4) & (y > x**2 - 1)
>>> result = region.solve()
>>> result.status
'sat'
>>> result.model.satisfies(region)
True
>>> wx, wy = result.model.real(x), result.model.real(y)
>>> wx.verify_certificate()
>>> wy.verify_certificate()
>>> assert wx.polynomial == E("x+1301/1024")
>>> assert wy.polynomial == E("x-1903545/2097152")
```

$$
\left(-\frac{1301}{1024},\,\frac{1903545}{2097152}\right)
\in\{(x,y)\in\mathbb R^2:x^2+y^2\leq 4,\ y>x^2-1\}.
$$

![Certified feasible point in a disk above a parabola, alongside a Lyapunov phase portrait](../assets/figures/verification_smt.svg){ .domain-figure }

*The left panel marks the certified witness in the feasible region; the right shows a level set whose invariance is checked below.*

## Core Workflows

### Certify an irrational coordinate

The equation $x^2=2$ has two real solutions. Restrict $x$ to be positive and check the returned polynomial and isolating interval, rather than rounding the root to a float.

```pycon
>>> from symrs import E, Eq, Symbol
>>> x = Symbol("x")
>>> result = (Eq(x**2, 2) & (x > 1)).solve()
>>> result.status
'sat'
>>> root = result.model.real(x)
>>> root.verify_certificate()
>>> lo, hi = root.isolating_interval
>>> assert root.polynomial == E("x**2-2")
>>> assert 0 <= lo < hi and lo * lo < 2 < hi * hi
```

$$
x=\sqrt{2}.
$$

To use exact conflict-driven search instead of the default CAD backend, pass the formula to `symrs.verify.NlsatSolver().solve(formula)`.

### Eliminate a low-degree real variable without CAD

Virtual substitution is useful when the quantified variable has small degree,
even if other variables are still symbolic. For example, eliminating $x$ from
$x(x^2-a)=0 \land x>0$ leaves exactly the condition $a>0$.

```python
from symrs import verify
from symrs.real_geometry import RealFormula

matrix = RealFormula.eq("x*(x^2-a)") & RealFormula.gt("x")
condition = verify.eliminate_exists(matrix, "x")
assert condition.evaluate({"a": 2})
assert not condition.evaluate({"a": 0})

univariate = RealFormula.eq("x*(x^2-2)") & RealFormula.gt("x", 1)
witness = verify.find_univariate_witness(univariate, "x")
assert witness is not None and univariate.evaluate({"x": witness})
```

`eliminate_exists` takes a quantifier-free `RealFormula`. Its output does not
contain the eliminated variable, radicals, or infinitesimals.
`find_univariate_witness` takes a conjunction of comparisons in one variable
and returns a `RealAlgebraic` coordinate, or `None` when the conjunction is
infeasible. Both support linear and quadratic atoms and cubic atoms that
factor exactly over the rationals into factors of degree at most two in the
eliminated variable. Unsupported inputs or exhausted limits raise `ValueError`.

### Recover and export an exact SOS proof

If an SDP solver supplies an approximate Gram matrix, `round_gram` projects
it onto the exact polynomial coefficient constraints and recovers an exact
positive semidefinite rational Gram matrix (including rank-deficient boundary
cases via rational Schur-span projection). Here the ordered monomial basis is $(1,x,x^2)$,
so each row of `basis` is a one-element exponent vector.

```python
from symrs import verify

approximate = [[0.99999, 0.00001, -0.03126], [0.0, 0.06247, 0.0], [-0.03124, 0.0, 1.00001]]
sos = verify.round_gram("1 + x^4", ["x"], [[0], [1], [2]], approximate)
assert sos is not None
proof = verify.ProofCertificate.from_sos("1 + x^4", sos)
assert verify.verify_certificate(proof).kind == "positivstellensatz_sos"
lean4 = verify.export_lean4(proof)
coq = verify.export_coq(proof)
isabelle = verify.export_isabelle(proof)
```

`None` from Gram rounding is inconclusive (for instance when the projected
matrix is indefinite or exceeds precision bounds). For an **exact** rational matrix,
use `verify.SosCertificate.from_gram(variables, monomials, gram)` instead. It returns
`None` if the matrix is not positive semidefinite. Both this method and `decompose_sos`
produce certificates accepted by `ProofCertificate.from_sos`.
For constrained nonnegativity, pass the target,
the inequalities ($g_i\ge0$), the equalities ($h_j=0$), and the decomposition
in `ProofCertificate.from_putinar(target, inequalities, equalities, certificate)`.
Both conversions check the identities against the supplied claim. Independent
replay then checks the exact data without using the SDP solver or CAD; the
audit reports the kind and scope of the replayed proof.

Each exporter also independently replays the proof before returning source text.
Lean 4 source imports Mathlib; Coq uses the standard library; save the Isabelle/HOL
output as `Symrs_Certificate.thy`. The export functions do not run the external
proof assistants. See [the TCS guide](tcs.md#replay-a-polynomial-refutation) for
exporting a Nullstellensatz refutation through the same format.

### Replay a proof witness in Lean 4

Use `symrs.interop` to exchange a `ProofWitness` as JSON. Version 1 covers ideal identities (`ideal`), cell covers (`cover`), sums of squares (`sos`), Gram matrices (`gram`), interval enclosures (`ball`) and telescoping identities (`ore`). Both writing and reading replay the exact claim. Check that the claim and variable order match your problem.

For $1 \le x \le 2$, the following witness proves $1 \le x^2 \le 4$. Each rational is a numerator–denominator pair. In the exponent list `e`, `[0, 2]` squares variable zero.

```python
from symrs import interop

witness = {
    "version": 1, "kind": "ball", "variables": ["x"],
    "payload": {
        "polynomial": [{"c": [1, 1], "e": [[0, 2]]}],
        "inputs": [[[1, 1], [2, 1]]],
        "bounds": [[1, 1], [4, 1]],
    },
}
text = interop.export_proof_witness(witness)
checked = interop.parse_proof_witness(text)
source = interop.export_proof_lean4(checked)
assert "theorem symrs_enclosure" in source
```

For an independent check, save `source` as `Enclosure.lean` in a Mathlib project and run `lake env lean Enclosure.lean`. Export alone does not run Lean. For cell covers, the generated proof uses `nlinarith`, which may fail even when SymRS accepts the cover.

### Certify a polynomial Hermitian matrix

For a Hermitian polynomial matrix $H$, `putinar_certificate` proves nonnegativity of
$u^* H u$ in fresh real vector coordinates. For example, with $r=(z,-i)^T$, the matrix
$H=ab\,rr^*$ is positive semidefinite wherever $a,b\ge 0$. The product $ab$ is available
with `preordering=True`; `max_degree` includes the two vector factors.

```python
from symrs import I, M, S, verify

z = S("z")
a, b = (z - 6) * (z - 20), (z - 42) * (z - 72)
p = a * b
target = M([[p * z**2, I * p * z], [-I * p * z, p]])
options = verify.SosOptions(preordering=True, tssos="chordal", max_steps=50_000)
cert = verify.putinar_certificate(target, (a, b), (), 8, options=options)
assert cert is not None and cert.verify(target, (a, b), ())
proof = verify.ProofCertificate.from_putinar(target, (a, b), (), cert)
assert verify.verify_certificate(proof).statistics["inequalities"] == 2
```

When all entries share constraint factors, the search can divide those out exactly
and build a smaller Gram basis from the diagonal polynomials. This step works with
polynomial vector entries, not just constant vectors. A failed factor search does not
rule out a sum of several different multipliers.

### Prove that a level set cannot be exited

For the flow $\dot x=-x$, $\dot y=-2y$, test whether the quadratic function $V=x^2+2y^2$ can increase inside its unit sublevel set. A counterexample would require $V\leq1$ and a positive derivative along the flow.

```pycon
>>> from symrs import E, symbols
>>> x, y = symbols("x", "y")
>>> V = x**2 + 2*y**2
>>> rate = V.diff(x) * (-x) + V.diff(y) * (-2*y)
>>> assert rate == E("-2*x**2-8*y**2")
>>> ((V <= 1) & (rate > 0)).solve().status
'unsat'
```

$$
\dot V=-2x^2-8y^2\leq 0.
$$

To search for $V$ instead of proposing it, use `symrs.verify.synthesize_lyapunov`. The returned certificate checks nonincrease, not asymptotic stability.

### Verify a loop and prove termination separately

Repeatedly subtract 3 from a nonnegative input $n$, maintaining $3q+r=n$ and $r\geq 0$. The Hoare checker proves the remainder bound if the loop finishes; the ranking check proves that each step decreases $r$ by at least 1 while the guard holds.

```pycon
>>> from symrs import Eq, symbols, verify as v
>>> n, q, r = symbols("n", "q", "r")
>>> S = v.Stmt
>>> invariant = Eq(3*q + r, n) & (r >= 0)
>>> guard = r >= 3
>>> body = S.sequence([S.assign(q, q + 1), S.assign(r, r - 3)])
>>> loop = S.while_loop(guard, invariant, body)
>>> program = S.sequence([S.assign(q, 0), S.assign(r, n), loop])
>>> program.verify(n >= 0, invariant & ~guard).is_verified
True
>>> step = v.Transition([n, q, r], [(q, q + 1), (r, r - 3)])
>>> step.verify_ranking(invariant & guard, r).status
'verified'
```

$$
3q+r=n,\quad 0\leq r<3\quad\text{at exit},\qquad
R(r)=r,\quad R(r)-R(r-3)=3\quad\text{during the loop}.
$$

### Discover equalities that persist

Start on $y=x^2$ with $z=0$, then apply simultaneous updates that move along the parabola and set $z$ to 1. An equality can remain true without its polynomial being fixed: $z(z-1)$ vanishes before and after the step, but is not unchanged as a polynomial.

```pycon
>>> from symrs import E, verify as v
>>> step = v.Transition(["x", "y", "z"], [
...     ("x", "x+1"), ("y", "y+2*x+1"), ("z", 1),
... ])
>>> initial = ["y-x**2", "z"]
>>> fixed = step.synthesize_invariants(initial, 2)
>>> inductive = step.synthesize_invariants(initial, 2, mode="inductive")
>>> assert fixed == [E("y-x**2")]
>>> assert inductive == [E("y-x**2"), E("z**2-z")]
```

$$
\text{Fixed: }y-x^2=0.\qquad
\text{Inductive: }y-x^2=0,\quad z(z-1)=0.
$$

### Check integer inductiveness and interpolate a bounded refutation

Use `decide_presburger_lia` and `eliminate_presburger_lia` for linear integer
arithmetic (LIA). The explicit quantifier prefix is outermost first. Decision
requires a closed sentence; elimination can leave free variables and return
divisibility predicates as a [`symrs.logic.qe.PresburgerFormula`](logic.md).
For an integer-affine `Transition`, `check_integer_inductive` decides both obligations:

$$
\forall x \in \mathbb{Z}^n.\; \mathrm{init}(x) \Rightarrow I(x),
\qquad
\forall x \in \mathbb{Z}^n.\; I(x) \Rightarrow I(T(x)).
$$

```python
from symrs import verify as v

assert v.smt_solve(v.Eq("2*x", 1)).is_sat  # real x = 1/2
assert not v.decide_presburger_lia(v.Eq("2*x", 1), [("exists", "x")])
even = v.eliminate_presburger_lia(v.Eq("a", "2*x"), [("exists", "x")])
assert even.kind == "divides" and even.divisor == 2

step = v.Transition(["x"], [("x", "2*x+1")])
report = v.check_integer_inductive(step, v.Eq("x", 1), v.Ne("x", 0))
assert report.is_inductive()  # 2*x+1 is never zero for integer x

s0, s1, s2 = [v.SmtFormula.proposition(f"safe@{k}") for k in range(3)]
a = s0 & s0.implies(s1)          # initial state and first step
b = s1.implies(s2) & ~s2         # subsequent step and bad state
cut = v.craig_interpolant_smt(a, b, unsat_conjunction=True)
assert v.smt_solve(cut & ~s1).is_unsat
assert v.smt_solve(a & ~cut).is_unsat and v.smt_solve(cut & b).is_unsat
```

In implication form (the default), the interpolant satisfies $A\Rightarrow I$
and $I\Rightarrow B$. In BMC partition form, it instead satisfies $A\Rightarrow I$
and makes $I\land B$ unsatisfiable. Only atoms present on both sides are retained.
Polynomial comparisons are opaque atoms for interpolation, not arithmetic facts.
Unsupported fragments and exhausted limits raise `ValueError`, rather than
returning a negative proof result.

## Module Map & Reference

### API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `decide_presburger_lia(...)`, `eliminate_presburger_lia(...)` | Decide a closed integer sentence or eliminate a prefix while preserving the other variables. |
| `check_integer_inductive(...)`, `craig_interpolant_smt(...)` | Check integer loop invariants or project a propositional refutation onto shared atoms. |
| `symrs.Symbol`, `symrs.Eq`, `symrs.verify.SmtFormula` | Construct exact symbolic comparisons and Boolean formulas. |
| `symrs.verify.smt_solve`, `symrs.verify.smt_solve_all` | Solve a formula or a conjunction, returning a certified model when satisfiable. |
| `symrs.verify.SmtSolver(backend="nlsat")`, `symrs.verify.NlsatSolver`, `symrs.verify.NlsatLimits` | Select a bounded NLSAT search; the dedicated solver exposes learned theory conflicts on `unsat`. |
| `symrs.verify.decompose_sos`, `symrs.verify.putinar_certificate`, `symrs.verify.synthesize_lyapunov`, `symrs.verify.SosOptions` | Search for recheckable sum-of-squares, constrained nonnegativity, or Lyapunov certificates. |
| `symrs.verify.round_gram` | Recover a rational SOS identity from an approximate Gram matrix. |
| `symrs.verify.ProofCertificate`, `symrs.verify.verify_certificate`, `symrs.verify.CertificateAudit` | Bind exact proof data to a claim and replay it independently. |
| `symrs.interop.export_proof_witness`, `symrs.interop.parse_proof_witness`, `symrs.interop.export_proof_lean4` | Replay versioned proof data and emit Lean 4 source. |
| `symrs.verify.export_lean4`, `symrs.verify.export_coq`, `symrs.verify.export_isabelle` | Export checked claims as proof-assistant source. |
| `symrs.verify.eliminate_exists`, `symrs.verify.find_univariate_witness` | Use virtual substitution for low-degree real elimination and exact witnesses. |
| `symrs.verify.Stmt`, `symrs.verify.generate_vcs`, `symrs.verify.verify_hoare_triple` | Describe a program, generate the obligations, and check partial correctness. |
| `symrs.verify.Transition`, `symrs.verify.synthesize_invariants`, `symrs.verify.ideal_fixpoint` | Describe a simultaneous polynomial update and derive equality invariants. |
| `symrs.verify.verify_ranking_function`, `symrs.verify.synthesize_linear_ranking` | Check a proposed ranking or search for an affine one. |
| `symrs.verify.export_smtlib2`, `symrs.verify.parse_smtlib2`, `SmtSolver.solve_smtlib2` | Exchange and solve exact, non-incremental `QF_NRA` or `QF_LRA` scripts. |

See [Interoperability & External Solvers](../compute/interoperability.md#verification-and-optimization) to exchange queries with Z3 or cvc5.

## Guarantees, Internals & Verification

The Python entry point is [symrs.verify](../../python/symrs/verify.py); see its [domain stubs](../../python/symrs/_domain_stubs.pyi), [certificate and virtual substitution stubs](../../python/symrs/_verify_ext_stubs.pyi), and the [symbolic formula implementation](../../python/symrs/formula.py). Use `&`, `|`, and `~` to compose formulas, and `Eq` or `Ne` for formula-valued equality or inequality. Rust support comes from [symrs-verify](../../crates/cs/verify/), including the [independent verifier](../../crates/cs/verify/src/certificates/mod.rs) and [virtual substitution](../../crates/symrs/src/math/solving/real_geometry/qe/virtual_sub/mod.rs).

??? info "Mathematical contracts and limitations"

    ### Quantifier-free nonlinear real arithmetic

    Atoms compare sparse rational polynomials to zero: $p(x)\mathrel{\bowtie}0$, where $\bowtie\in\{=,\ne,<,\le,>,\ge\}$.
    Independent Boolean variables and connectives form a quantifier-free formula. Variables are real, not integer or floating point.
    The solver takes formula objects, not program syntax or SMT-LIB text.

    CDCL searches the Boolean abstraction, passing true atoms and exact complements of false atoms to the chosen theory backend.
    CAD remains the default for `formula.solve()`, `smt_solve`, and `smt_solve_all`. Its optional Gröbner precheck may
    establish a conflict; otherwise it calls [real QE](../../crates/symrs/src/math/solving/real_geometry/qe/mod.rs) with
    Lazard projection and valuation lifting and [Brown’s variable heuristic](../../crates/symrs/src/math/solving/real_geometry/qe/ordering.rs).
    NLSAT instead samples exact algebraic sections and rational sectors, projects conflicts locally, and skips variable
    stages when the conflict does not depend on them. Neither solves quantified formulas or nonpolynomial atoms such as
    $\sin(x)>0$.

    Both backends validate the selected literals before returning `sat`: the model contains exact `RealAlgebraic` coordinates
    and Boolean assignments. `unsat` means the Boolean search is exhausted using proved conflicts; an exhausted limit or
    uncertifiable sample yields `unknown` with a reason, not a verdict (Rust’s checked APIs return `Err(SmtUnknown)`).
    The formula depth cap is 128; default `SmtLimits` allow 2,048 formula nodes and 256 nonempty theory checks
    (including CAD conflict minimization). For one NLSAT theory check, `NlsatLimits(*, max_variables=12, max_cells=20_000, max_steps=1_000_000)`
    bounds variable count, candidate samples, and search steps; exact algebraic and elimination operations have separate limits.
    Direct CAD uses separate, optional `CadLimits` for variables, retained nonroot cells and symbolic steps.

    Use `SmtSolver(*, backend="cad", max_theory_checks=256, nlsat_limits=None)` for backend selection, or
    `NlsatSolver(*, limits=None, max_theory_checks=256)` to read `SmtResult.conflicts` on `unsat`. Each `NlsatConflict`
    gives signed constraints that cannot hold jointly, plus `learned_cells` and `skipped_stages` counts. A purely Boolean
    contradiction may produce no theory conflicts; `SmtSolver(backend="nlsat")` returns the status without these diagnostics.

    ### Polynomial certificates

    These searches use rational polynomials. A numerical semidefinite solve can propose a Gram matrix; only exact rational
    factorization and identity checks can yield a certificate. Inspect the certificate or call its `verify(...)` method
    with the original inputs. `None` means no certificate was found by that search, not a negative verdict. Python reports
    native validation and resource errors as `ValueError`.

    - `decompose_sos(target, *, options=None)` returns `None` or a `SosCertificate`: an exact identity $p=\sum_i w_i q_i^2$
      with positive rational weights. Pass a real scalar polynomial, a `Matrix`, or nested rows of polynomials.
      For symmetric or Hermitian matrices the identity certifies the quadratic form on fresh vector coordinates.
      With default options, scalar targets first undergo exact univariate factor extraction or direct
      Gram completion. An unresolved search falls back to Newton-reduced sparse and dense Gram
      relaxations with exact rational replay. `symrs.real_geometry` re-exports this same function
      and certificate type. Read `certificate.weighted_squares` for the `(Fraction, Expr)` pairs.
    - `putinar_certificate(polynomial, inequalities, equalities, max_degree, *, options=None)` returns a `PutinarCertificate`
      for $p=\sigma_0+\sum_j\sigma_jg_j+\sum_k\lambda_kh_k$, where $\sigma_i$ are SOS and $\lambda_k$ are unrestricted
      rational polynomials. It proves $p\ge 0$ wherever the ordered input constraints $g_j\ge 0$ and $h_k=0$ hold. Every
      summand is bounded by `max_degree`; the search neither establishes that the set is nonempty nor proves strict positivity.
    - `synthesize_lyapunov(variables, dynamics, degree_bound, epsilon, *, options=None)` returns a `LyapunovCertificate`
      for polynomial dynamics $\dot x=f(x)$, one component per declared variable in order, vanishing at the origin. It checks
      $V(0)=0$ and provides SOS identities for $V-\epsilon\lVert x\rVert^2$ and $-\nabla V\cdot f$, with rational
      $\epsilon>0$. This certifies global nonincrease of $V$, not strict decrease, attraction, or asymptotic stability.

    `SosOptions(*, max_columns=None, max_iterations=None, max_denominator=None, max_steps=None, tssos=None, preordering=False)`
    configures the relaxation search. Caller-supplied positive bounds are honored without downward clamps, guarded only by
    checked arithmetic, workspace allocation safety, and cancellation. `tssos` selects `'auto'` (default), `'chordal'`,
    `'components'`, or `'dense'` (or a `bool`), while `preordering=True` adds degree-admissible square-free products of the
    input inequalities. The denominator bound limits rounding of free Gram coordinates, not the final certificate coefficients.

    ### Hoare logic: partial correctness

    The statement AST supports skip, polynomial assignment, sequence, conditional, annotated while, and assertion. A sequence
    executes in program order; weakest-precondition substitution traverses it backward. An assertion must hold, not merely be assumed.
    For loop invariant $I$, guard $G$, body $B$, and continuation $Q$, generation checks entry into $I$, preservation
    $I\land G\Rightarrow\operatorname{wp}(B,I)$, and exit $I\land\neg G\Rightarrow Q$. A nested loop’s initialization
    is part of the enclosing obligation.
    `weakest_precondition` uses the annotation as a cutpoint; run VC generation to check the remaining obligations.
    A VC is valid only when its negation is unsatisfiable. A countermodel refutes the VC, but need not be reachable from
    program entry. A verified report does not imply termination. `VcLimits` cap syntax visits and polynomial expansion.

    ### Invariants and termination

    A `Transition` represents a deterministic polynomial map $F$ over declared coordinates. Updates are simultaneous,
    and omitted coordinates stay unchanged. Equality synthesis starts from an initial ideal $I_0$ in the same polynomial ring.
    It uses membership in $I_0$, which is stronger than vanishing on the real variety of $I_0$.

    - **Fixed template:** enumerate monomials up to a total-degree bound and solve exact linear kernel problems for
      $p\in I_0$ and $p\circ F=p$ as a polynomial identity.
    - **Inductive template:** shrink the degree-bounded space until each returned generator has its pullback in the ideal
      generated by the family. The pullbacks themselves need not have degree bounded by the template.
    - **Ideal fixpoint:** descend by $I_{k+1}=I_k\cap(F^*)^{-1}(I_k)$ for $F^*(p)=p\circ F$. Compute the preimage by
      eliminating old coordinates from $I_k(x)+\langle y-F(x)\rangle$ and renaming $y$ to $x$. Return the largest stable
      subideal of $I_0$ only if stabilization is established. This is not a reachability decision procedure.

    `InvariantLimits` default to 8,192 template monomials and 64 rounds, plus polynomial and ideal budgets. Polynomial
    expansion also caps terms, work, total degree, and coefficient bit lengths. Failure to stabilize within budget is an error,
    not a partial invariant result. Synthesis does not take a loop guard; verify the resulting equalities in context with Hoare VCs.

    For a candidate polynomial ranking $R$, SMT checks that $R\ge0$ and $R-R\circ F\ge1$ throughout the supplied domain
    (typically the verified invariant conjoined with the guard). Affine ranking synthesis requires affine updates and a
    conjunction of affine real comparisons, excluding disequality; it verifies exact rational LP/Farkas certificates.
    It checks strict feasibility before using the closure for the non-strict affine ranking obligations. `None` means no affine
    unit-decrease ranking on that domain, not nontermination. The empty domain admits the zero ranking.

??? info "Rust APIs and resource limits"

    Paths below are relative to [`symrs_verify`](../../crates/cs/verify/src/lib.rs) unless indicated otherwise.

    **Types & Methods**

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`smt::Formula`](../../crates/cs/verify/src/smt/mod.rs) (also `SmtFormula`) | `True`, `False`, `Prop(String)`; `Formula::atom(polynomial, relation)`; `Formula::{eq, ne, lt, le, gt, ge}(&lhs, &rhs)` for polynomials; `Formula::{expr_eq, expr_ne, expr_lt, expr_le, expr_gt, expr_ge}(&lhs, &rhs)` for expressions; `Formula::from_real_formula(&formula)`; `Formula::and_all(children)`, `Formula::or_all(children)` | `&`, `\|`, `!`; `.implies(other)`, `.solve()`, `.solve_with_limits(limits)`. Checked solving returns `Err(SmtUnknown)` if uncertified. |
    | [`logic_bridge`](../../crates/cs/verify/src/logic_bridge.rs) | `decide_presburger_formula`, `eliminate_presburger_quantifiers`, `check_integer_transition_inductive` | Use `craig_interpolant_formula` for implications or `craig_interpolant_unsat_conjunction` for refutation partitions; `verify_interpolant_formula` independently checks a candidate. |
    | `smt::SmtLimits` | `SmtLimits::new(max_formula_nodes, max_theory_checks, cad)`, `SmtLimits::default()` | `.with_ideal_limits(ideal)`, `.with_nlsat_limits(nlsat)`. |
    | `SmtSolver` | `SmtSolver::new(limits).with_backend(SmtBackend::Nlsat)` | `.solve(&formula)`, `.solve_all(formulas)` return `Result<SmtResult, SmtUnknown>`; `SmtBackend::Cad` is the default. |
    | `NlsatSolver`, `NlsatLimits` | `NlsatSolver::new(smt_limits)`, `NlsatLimits::new(max_variables, max_cells, max_steps)` | `.solve(&formula)`, `.solve_all(formulas)` return `Result<NlsatResult, SmtUnknown>`; match `Sat(model)` or `Unsat(conflicts)`. Limits also expose `.with_elimination_limits(limits)` and `.with_real_algebraic_limits(limits)`. |
    | [`sos::SosCertificate`, `sos::PutinarCertificate`, `sos::LyapunovCertificate`](../../crates/cs/verify/src/sos/mod.rs) | Returned by the corresponding searches; configure with `sos::SosOptions::new(max_columns, max_iterations, max_denominator)` | `.verify(&polynomial)`, `.verify(&polynomial, inequalities, equalities)`, and `.verify(variables, dynamics, &epsilon)`, respectively. |
    | `smt::SmtResult` | Returned by SMT solving | Match `Sat(model)`, `Unsat`, `Unknown(reason)`; `.is_sat()`, `.is_unsat()`, `.is_unknown()`, `.model()`. |
    | `smt::Model` | Borrowed from a satisfiable result or returned in a counterexample | `.real(&variable)`, `.proposition(name)`, `.satisfies(&formula, limits)`. |
    | [`symrs::RealAlgebraic`](../../crates/symrs/src/math/solving/real_algebraic/mod.rs) | Borrowed from `.real(...)`; `RealAlgebraic::from_rational(value)`, `RealAlgebraic::from_rational_with_limits(value, limits)` | `.defining_polynomial()`, `.isolating_interval()`, `.to_root_of()`, `.verify_certificate()`, `.verify_certificate_with_limits(limits)`. |
    | [`hoare::Stmt`](../../crates/cs/verify/src/hoare.rs) | `Skip`, `Assign(variable, polynomial)`, `Seq(statements)`, `If { cond, then_branch, else_branch }`, `While { cond, invariant, body }`, `Assert(formula)` | `.weakest_precondition(&post)`, `.weakest_precondition_with_limits(&post, limits)`, `.generate_vcs(&pre, &post)`, `.generate_vcs_with_limits(&pre, &post, limits)`, `.verify(&pre, &post)`, `.verify_with_limits(&pre, &post, vc_limits, smt_limits)`. |
    | `hoare::VcLimits` | `VcLimits::new(max_visits, polynomial)`, `VcLimits::default()` | Syntax and polynomial expansion budget for VC generation. |
    | `hoare::VerificationCondition` | Returned by `.generate_vcs(...)` or borrowed from `.obligations()` | `.kind()`, `.formula()`. |
    | `hoare::VcKind` | `Entry`, `LoopInitialization`, `LoopPreservation(loop_id)`, `LoopExit(loop_id)` | Classifies the obligation. |
    | `hoare::VcOutcome` | Borrowed from `.obligations()` | Match `Valid`, `Counterexample(model)`, or `Unknown(reason)`. |
    | `hoare::VerificationReport` | Returned by `.verify(...)` | `.is_verified()`, `.obligations()` (pairs of conditions and outcomes). |
    | [`transition::Transition`](../../crates/cs/verify/src/transition.rs) | `Transition::new(variables, assignments)` | `.coordinates()`, `.dimension()`, `.pullback(&polynomial, limits)`, `.synthesize_invariants(&initial, max_degree, mode)`, `.synthesize_invariants_with_limits(&initial, max_degree, mode, limits)`, `.ideal_fixpoint(&initial)`, `.ideal_fixpoint_with_limits(&initial, limits)`, `.verify_ranking(&domain, &ranking)`, `.verify_ranking_with_limits(&domain, &ranking, polynomial_limits, smt_limits)`, `.synthesize_linear_ranking(&domain)`, `.synthesize_linear_ranking_with_limits(&domain, polynomial_limits, lp_limits)`. |
    | `transition::PolynomialLimits` | `PolynomialLimits::new(max_terms, max_steps, max_degree, max_coefficient_bits)`, `PolynomialLimits::default()` | Bounds symbolic expansion. |
    | [`invariant::InvariantMode`](../../crates/cs/verify/src/invariant.rs) | `Fixed`, `Inductive` | Chooses fixed polynomials or a jointly inductive family. |
    | `invariant::InvariantLimits` | `InvariantLimits::new(max_monomials, max_rounds, polynomial, ideal)`, `InvariantLimits::default()` | Bounds the template, iteration, polynomial expansion, and ideal operations. |
    | [`termination::RankingObligation`](../../crates/cs/verify/src/termination.rs) | `Nonnegative`, `UnitDecrease` | Identifies the failed or inconclusive ranking check. |
    | `termination::RankingResult` | Returned by `.verify_ranking(...)` | Match `Verified`, `Counterexample { obligation, model }`, or `Unknown { obligation, reason }`. |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | `solve(&formula, limits)` | `smt` — solve with explicit bounds, returning an unknown status in `SmtResult`. |
    | `smt_solve_all(formulas)`, `smt_solve_all_with_limits(formulas, limits)` | `smt` — solve a conjunction with one budget and model; return `Err(SmtUnknown)` if uncertified. |
    | `decompose_sos(&polynomial, options)`, `putinar_certificate(&polynomial, inequalities, equalities, max_degree, options)`, `synthesize_lyapunov(variables, dynamics, degree_bound, &epsilon, options)` | `sos` — search for an exact certificate; return `Result<Option<Certificate>, SosError>` with the corresponding certificate type. |
    | `putinar_matrix_certificate(&matrix, inequalities, equalities, max_degree, options)` | `sos` — retain fresh vector coordinates separately from unconstrained parameters; replay against `quadratic_form(&matrix, inequalities, equalities)`. |
    | `weakest_precondition(&statement, &post, limits)` | `hoare` — compute the liberal precondition. |
    | `generate_vcs(&pre, &statement, &post, limits)` | `hoare` — generate, but do not discharge, the obligations. |
    | `verify_hoare_triple(&pre, &statement, &post, vc_limits, smt_limits)` | `hoare` — generate and discharge obligations. |
    | `synthesize_invariants(&initial, &transition, max_degree, mode, limits)` | `invariant` — synthesize fixed or inductive polynomial generators. |
    | `ideal_fixpoint(&initial, &transition, limits)` | `invariant` — compute the maximal stable subideal of the initial `PolynomialIdeal`. |
    | `verify_ranking_function(&domain, &transition, &ranking, polynomial_limits, smt_limits)` | `termination` — check nonnegativity and unit decrease with explicit bounds. |
    | `synthesize_linear_ranking(&domain, &transition, polynomial_limits, lp_limits)` | `termination` — synthesize an affine unit-decrease ranking with explicit bounds. |

### Verification, benchmarks, and demos

- **Unit tests:** `cargo test -p symrs-verify --lib` exercises [SMT](../../crates/cs/verify/src/smt/mod.rs),
  [Hoare VCs](../../crates/cs/verify/src/hoare.rs), [invariants](../../crates/cs/verify/src/invariant.rs), and
  [ranking functions](../../crates/cs/verify/src/termination.rs).
  See also [NLSAT algebraic models and conflicts](../../crates/cs/verify/src/nlsat/mod.rs) and
  [SOS identities and nonlinear Lyapunov synthesis](../../crates/cs/verify/src/sos/mod.rs).
- **Exact integration corpus:** `cargo test -p symrs-verify --test smtlib_qfnra_corpus` runs
  [47 offline cases](../../crates/cs/verify/tests/smtlib_qfnra_corpus.rs): 25 SAT with exact witness checks and 22 UNSAT.
  Set `SYMRS_DUMP_QFNRA=1` and pass `-- --nocapture` to emit SMT-LIB inputs and separate reference-witness constraints.
- **External oracle:** the [Z3 verifier](../../scripts/verify_z3_qfnra.py) compares verdicts and checks SAT models.
  The [historical audits](../BENCHMARKS.md#32-historical-pre-release-audits) separately record 120 degenerate queries
  and a pre-NLSAT sweep of 516 cases, three of which returned `unknown`. Degenerate geometry regressions live in
  [real_geometry_adversarial.rs](../../crates/symrs/tests/real_geometry_adversarial.rs).
  [symrs-verify](../../crates/cs/verify/Cargo.toml) has no dedicated Cargo benchmark target.
- **Python:** `.venv/bin/python -m pytest python/tests/test_verify.py -q` runs the [binding tests](../../python/tests/test_verify.py).
  Run `.venv/bin/python demos/engineering_bio_verify.py` for the [cross-domain demo](../../demos/engineering_bio_verify.py).
  [Backend selection and polynomial certificates](../../python/tests/test_dom_verify_crypto.py) have additional binding tests.

[Documentation Index](../index.md)