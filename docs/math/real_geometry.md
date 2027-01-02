# Real Algebraic Geometry

Use real algebraic geometry to answer exact questions about regions cut out by polynomial equations and inequalities. You can decide whether a region is empty, describe which parameters make it nonempty, or produce a checkable certificate instead of relying on a plot or a numerical guess.

## Quick Start

Is there a point inside the unit circle and strictly above the parabola? Combine the two inequalities with `&` and ask the solver for an exact point satisfying both.

```pycon
>>> from symrs import S, rational
>>> x, y = S("x", "y")
>>> circle = x**2 + y**2 - 1
>>> parabola = y - x**2 + rational(1, 2)
>>> region = (circle < 0) & (parabola > 0)
>>> region
```

$$
x^2+y^2<1\quad\text{and}\quad y>x^2-\frac12
$$

```pycon
>>> result = region.solve()
>>> result.status
'sat'
>>> result.model.satisfies(region)
True
```

![Cylindrical decomposition of the unit circle and a parabola, with a shaded feasible region and a marked witness](../assets/figures/real_geometry.svg){ .domain-figure }

Vertical cuts help partition the plane into cells of constant sign; the dot locates the solver’s certified witness at approximately $(-0.89,0.30)$.

`satisfies` checks the exact model, not its rounded position in the plot.

## Core Workflows

### Inspect signs instead of sampling a grid

A cylindrical algebraic decomposition (CAD) splits the base axis and then the coordinate above it. At depth two both polynomials have a fixed sign within each cell, so `[-1, 1]` selects the cells inside the circle and above the parabola.

```pycon
>>> from symrs.real_geometry import cad
>>> tree = cad([circle, parabola], [x, y])
>>> feasible = [cell for cell in tree.cells_at(2) if cell.signs == [-1, 1]]
>>> bool(feasible)
True
>>> region.to_real_formula().evaluate(dict(feasible[0].sample))
True
```

### Count distinct roots or sum signs at them

A repeated root counts once in a Sturm–Habicht count. A Tarski query adds the sign of a second polynomial at each of those same roots, so a zero value contributes nothing.

```pycon
>>> from symrs.real_geometry import sturm_habicht_count, tarski_query
>>> p = (x**2 - 2)**2*x
>>> sturm_habicht_count(p, x), tarski_query(p, x**2, x)
(3, 2)
```

### Determine which parameters admit a real solution

Leave coefficients free to get a condition on them instead of a yes-or-no answer for one input. Quantifier elimination also handles degree drops: when the quadratic coefficient is zero, the equation may be linear or constant.

```pycon
>>> from fractions import Fraction
>>> from symrs import Eq, exists
>>> a, b, c = S("a", "b", "c")
>>> original = exists(x, Eq(a*x**2 + b*x + c))
>>> condition = original.eliminate_quantifiers()
>>> condition.evaluate({"a": 1, "b": 0, "c": -Fraction(1, 3)})
True
>>> condition.evaluate({"a": 0, "b": 1, "c": 1})
True
>>> condition.evaluate({"a": 0, "b": 0, "c": 1})
False
```

### Verify a nonnegativity certificate

A sum of squares with positive rational weights proves nonnegativity for every real input. `real_geometry` and [`verify`](../cs/verification.md) expose the same `decompose_sos` function and `SosCertificate` type.

```pycon
>>> from symrs.real_geometry import decompose_sos
>>> p = x**4 + y**4 - x**2*y**2
>>> certificate = decompose_sos(p)
>>> assert certificate is not None and certificate.verify(p)
>>> sum(w*q**2 for w, q in certificate.weighted_squares).equals(p)
True
```

One such identity is

$$
p = \left(y^2-\tfrac12x^2\right)^2+\tfrac34(x^2)^2.
$$

<a id="python-api"></a>

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.Eq`, `symrs.Ne`, `symrs.exists`, `symrs.forall` | Build real polynomial formulas, combining comparisons with `&`, `~`, or disjunction. |
| `symrs.formula.Formula.solve`, `.decide`, `.eliminate_quantifiers` | Find a model for a quantifier-free formula, decide a closed formula, or get an equivalent condition on free variables. |
| `symrs.real_geometry.RealFormula.evaluate` | Check a quantifier-free formula at exact coordinates. |
| `symrs.real_geometry.cad` | Partition real space into cells with fixed polynomial signs. |
| `symrs.real_geometry.sturm_habicht_count`, `.tarski_query` | Count distinct real roots or add signs evaluated at those roots. |
| `symrs.real_geometry.decompose_sos`, `SosCertificate.verify` | Find or verify an exact nonnegativity certificate. |
| `symrs.real_geometry.characteristic_set`, `.wu_prove_theorem` | Triangularize equations or prove an implication under nondegeneracy conditions. |

## Guarantees, Internals & Verification

The [`symrs` real geometry module](../../crates/symrs/src/math/solving/real_geometry/mod.rs) uses [real-algebraic arithmetic](../../crates/symrs/src/math/solving/real_algebraic/mod.rs) and [rational polynomials](../../crates/algebra/src/polynomial/mod.rs). The `symrs-verify` crate uses the same formula machinery for [SMT-NRA](../../crates/cs/verify/src/smt/mod.rs).

??? info "Mathematical contracts and limits"

    **Inputs and exact samples.** A formula compares two rational polynomials using `==`, `!=`, `<`,
    `<=`, `>` or `>=`. Each comparison tests the sign of their difference. Formulas compose with
    Boolean connectives and quantifiers over the reals.
    Transcendental functions, inexact coefficients and variable denominators are outside this fragment.
    [`Polynomial::from_expr`](../../crates/algebra/src/polynomial/mod.rs#L69) refuses to drop attached
    domain conditions. To model a restricted expression, encode its domain separately as polynomial
    constraints and account for denominator signs if clearing inequalities.
    Each `RealAlgebraic` coordinate is identified by a square-free univariate rational polynomial and
    an **open** rational interval containing exactly one root. The defining polynomial need not be
    minimal. Rust offers fallible, bounded verification, comparison, refinement and arithmetic; Python
    exposes the defining expression and `Fraction` endpoints, not those Rust operations.

    For rational polynomials, `symrs.real_roots` clears denominators and uses a signed primitive
    Sturm chain. Removing positive content preserves sign variations without accumulating rational
    denominators. Square-free inputs reuse the chain for isolation; repeated factors determine
    multiplicities by exact sign changes in the same brackets. `RealAlgebraicLimits::default()`
    does not cap coefficient bit length. In Rust, use `with_max_coefficient_bits` to opt into that
    budget; the other standalone isolation limits still apply.

    **Lazard CAD.** [Projection](../../crates/symrs/src/math/solving/real_geometry/projection.rs#L30) follows the operator justified by
    McCallum–Parusiński–Păunescu (2019), Theorem 5.1. At each level the implementation carries contents
    down and builds a primitive square-free, pairwise coprime basis, treating the coordinate factor
    separately. It projects leading and nonzero constant coefficients, discriminants and pairwise
    resultants, the last two controlling the discriminant of the product. Projection eliminates
    coordinates from last to first; lifting goes in the opposite direction.
    [Lifting](../../crates/symrs/src/math/solving/real_geometry/lifting.rs#L14) uses ordinary specialization when nonzero. On nullification it walks
    the earlier coordinates in order, differentiating until the first nonzero Taylor coefficient on the
    selected sample is reached. The derivative represents the Lazard evaluation up to a nonzero
    factorial and remains a rational polynomial before specialization. Exact isolation of a fiber
    eliminant supplies candidates; exact evaluation on the selected fiber rejects other conjugates.
    The ordered roots form sections, and the intervening intervals form sectors with rational samples.
    The original input can have sign zero on the whole fiber even when its valuation adds a section.
    `cells_at(depth)` counts coordinates, not geometric dimension; dimension counts sectors along the
    path. Each cell has signs in original input order; an entry is absent until its variables are present.

    **Real quantifier elimination.** [QE](../../crates/symrs/src/math/solving/real_geometry/qe/mod.rs) prenexes with capture avoidance. It first tries
    virtual substitution on supported innermost linear/quadratic patterns (including single atoms and
    existential conjunctions guarded by an equality with nonzero constant leading coefficient). The CAD
    path puts free variables first and folds existential blocks by disjunction and universal blocks by
    conjunction. It describes the accepted free-coordinate cells by rational polynomial sign tests,
    including mixed derivative signs to distinguish sections on nullified stacks. The result is equivalent
    over the reals, not promised to be a canonical or minimal formula.
    [Brown ordering](../../crates/symrs/src/math/solving/real_geometry/qe/ordering.rs#L9) ranks variables for elimination by increasing lexicographic
    (maximum degree in the variable, maximum total degree of a monomial containing it, number of such
    monomials). Ties retain their input order in the returned base-to-fiber order. QE and sentence
    decision only reorder within adjacent same-kind quantifier blocks; free variables and alternation
    boundaries stay fixed. Direct CAD instead uses the explicit order supplied by the caller.

    **Decisions, queries and certificates.** `formula.decide()` requires a closed formula. It uses
    virtual substitution and CAD to decide support-connected components independently. Boolean
    branches can short-circuit, but they share the caller’s work budget. A shared quantified
    variable keeps its constraints together: `exists(x, Lt(x) & Gt(x))` is false even though
    each inequality separately admits a witness. A true outer existential or false outer universal
    has a decisive sample path in prenex order. Under alternation, this is a representative path,
    not a strategy.
    Sturm–Habicht exposes indexed signed subresultants, including defective indices, and signed
    variations at infinities or one-sided rational endpoints. Root counts use distinct roots of a
    nonzero univariate polynomial. A Tarski query sums `sign(Q(r))` over distinct real roots `r` of `P`
    using the Cauchy index of `P′Q/P`; zeros of `Q` contribute nothing.

    A Python `SosCertificate` stores positively weighted squares. Its `verify(p)` method checks
    the polynomial identity exactly. `SosCertificate.from_gram(variables, monomials, gram)`
    factors a rational Gram matrix by exact LDLᵀ, returning `None` if it is not positive
    semidefinite. Supply each monomial as an exponent vector in the given variable order.
    `None` from `decompose_sos` means no certificate was found. It proves neither negativity
    nor the absence of an SOS representation.
    For SOS certificates on polynomial constraint sets and Lyapunov synthesis, see
    [Program Verification](../cs/verification.md).

    Wu pseudo-reduction proves `conclusion = 0` from polynomial equations **where the returned
    initials are nonzero**. If the pseudo-remainder is nonzero, a separate real decision can return a
    counterexample satisfying the hypotheses and those nonvanishing conditions. If no such point exists,
    Wu returns `undetermined`, not `proved`. No result certifies the excluded degenerate strata.

    **Work limits.** [CadLimits](../../crates/symrs/src/math/solving/real_geometry/limits.rs) is unbounded by default. In Python, `RealGeometryLimits` can bound cells, variables, symbolic steps,
    elimination and root isolation. Explicit `max_steps` and `max_cells` keywords override the
    corresponding entries. Formula validation caps nesting depth at 256. Invalid input, exhausted work
    or invariant failure returns an error, not a partial CAD, root list or guessed truth value.
    Rust geometry errors surface as `ValueError` in Python, separate from ordinary false decisions
    or `undetermined` results.

??? info "Full Python reference"

    Native types come from [`symrs.real_geometry`](../../python/symrs/real_geometry.py); the
    symbolic formula DSL comes from [`symrs`](../../python/symrs/formula.py). See the
    [native signatures](../../python/symrs/_domain_stubs.pyi#L1596). Use exact polynomial inputs
    (`Expr`, string, integer, or `Fraction`); variable arguments accept symbol expressions or names.

    **Classes**

    | Class | Constructors | Properties & Methods |
    | --- | --- | --- |
    | `Formula` | Abstract DSL base; produced by comparisons, Boolean operators, and quantifiers | `.implies(other)`, `.iff(other)`, `.to_real_formula()`, `.to_smt_formula()`, `.decide()`, `.eliminate_quantifiers()`, `.solve(*, max_theory_checks=256)` (quantifier-free SMT). |
    | `Relational` | `Relational(lhs, rhs, op)` | `.lhs`, `.rhs`, `.op`; implements `.to_real_formula()` and `.to_smt_formula()`. |
    | `Eq` | `Eq(lhs, rhs=0)` | Inherits `Relational`; `.as_expr()` returns the zero form `lhs - rhs`. `lhs == rhs` tests structural equality instead. |
    | `RealFormula` | `.atom(polynomial, relation)`; `.eq(lhs, rhs=0)`, `.ne(lhs, rhs=0)`, `.lt(lhs, rhs=0)`, `.le(lhs, rhs=0)`, `.gt(lhs, rhs=0)`, `.ge(lhs, rhs=0)`; `.and_(*formulas)`, `.or_(*formulas)`, `.exists(variable, formula)`, `.forall(variable, formula)` | `.not_()`, `.implies(other)`, `.iff(other)`, `.free_variables`, `.evaluate(sample)` (quantifier-free; exact coordinate dictionary), `.decide()` (closed formula), `.eliminate_quantifiers()` (returns a quantifier-free `RealFormula`). |
    | `RealDecision` | Returned by `.decide()` or `decide_real_sentence()` | `.is_true`, `.is_false`, `.evidence` (optional list of name/value pairs), `bool(decision)`. |
    | `RealAlgebraic` | Returned in CAD samples and decision or proof evidence | `.defining_polynomial`, `.isolating_interval` (two `Fraction` endpoints). |
    | `CadTree` | Returned by `cad()` | `.variable_order`, `.root`, `.cells_at(depth)`. |
    | `CadCell` | Returned by `CadTree.root`, `CadTree.cells_at()` or `.children` | `.kind`, `.dimension`, `.children`, `.sample` (name/value pairs), `.signs` (`-1`, `0`, `1`, or `None`). |
    | `SosCertificate` | `decompose_sos` or `SosCertificate.from_gram(variables, monomials, gram)` | `.basis_size`, `.verify(polynomial)`, `.weighted_squares` (list of `(Fraction, Expr)` pairs). |
    | `CharacteristicSet` | Returned by `characteristic_set()` | `.equations`, `.non_degeneracy_conditions` (initials required to be nonzero). |
    | `WuProofResult` | Returned by `wu_prove_theorem()` | `.status`, `.characteristic_set`, `.non_degeneracy_conditions`, `.counterexample`; the last three may be `None`. |

    **Module Functions**

    | Function | Purpose |
    | --- | --- |
    | `symrs.Ne(lhs, rhs=0)`, `Lt(lhs, rhs=0)`, `Le(lhs, rhs=0)`, `Gt(lhs, rhs=0)`, `Ge(lhs, rhs=0)` | Build a DSL `Relational`; `x < y`, `x <= y`, `x > y`, and `x >= y` with an `Expr` also build symbolic relations. |
    | `symrs.exists(var, body)`, `symrs.forall(var, body)` | Bind a real variable in a DSL or native formula; return a DSL `Formula`. The `symrs.real_geometry` versions take `(variable, formula)` and return a native `RealFormula`. |
    | `symrs.real_geometry.Eq(lhs, rhs=0)`, `Ne(lhs, rhs=0)`, `Lt(lhs, rhs=0)`, `Le(lhs, rhs=0)`, `Gt(lhs, rhs=0)`, `Ge(lhs, rhs=0)` | Aliases for the native `RealFormula` comparison factories. |
    | `decide_real_sentence(formula)`, `eliminate_quantifiers(formula)` | Decide a closed real formula or eliminate quantifiers while preserving free variables; accept DSL or native formulas. |
    | `cad(polynomials, variable_order)` | Build a sign-invariant `CadTree` in base-to-fiber order. |
    | `sturm_habicht_count(polynomial, variable)`, `tarski_query(polynomial, query, variable)` | Count distinct real roots or sum signs of the query over those roots. |
    | `decompose_sos(target, *, options=None)` | Search for an exact SOS certificate. Returns `SosCertificate` or `None`; configure with `symrs.verify.SosOptions`. |
    | `characteristic_set(hypotheses, variable_order)`, `wu_prove_theorem(hypotheses, conclusion, variable_order)` | Compute a triangular chain or check a polynomial implication on the nondegenerate locus. The last variable ranks highest. |

    Use `&`, `|`, and `~` to build symbolic formulas. `and`, `or`, and `not` try to get a
    truth value; use `.decide()` on a closed formula or `.evaluate(sample)` on a native
    quantifier-free formula instead.

### Rust API

??? info "Rust types and operations"

    Geometry modules below are under [`symrs::real_geometry`](../../crates/symrs/src/math/solving/real_geometry/mod.rs).
    Fallible geometry operations return `GeometryError`; `symrs::RealAlgebraic` uses `RealAlgebraicError`.

    **Types & Methods**

    | Type | Constructors | Key Methods |
    | --- | --- | --- |
    | [`formula::RealFormula`](../../crates/symrs/src/math/solving/real_geometry/formula.rs) | `atom(polynomial, relation)`, `eq_zero(polynomial)`, `eq/ne/lt/le/gt/ge(&lhs, &rhs)` for polynomials, fallible `expr_eq/expr_ne/expr_lt/expr_le/expr_gt/expr_ge(&lhs, &rhs)` for `Expr` inputs; `and_all(children)`, `or_all(children)`, `exists(variable, body)`, `forall(variable, body)` | `&`, <code>&#124;</code>, and `!` consume operands. `.free_variables()`, `.evaluate(sample, limits)`, `.prenex_normal_form(limits)`, `.decide()` and `.eliminate_quantifiers()` (default limits), or `.decide_with_limits(limits)` and `.eliminate_quantifiers_with_limits(limits)`. |
    | [`qe::RealDecision`](../../crates/symrs/src/math/solving/real_geometry/qe/mod.rs) | Returned by `.decide()` or `decide_real_sentence()` | `.is_true()`, `.is_false()`, `.evidence()`. |
    | [`symrs::RealAlgebraic`](../../crates/symrs/src/math/solving/real_algebraic/mod.rs) | `from_rational(value)`, `from_rational_with_limits(value, limits)`; also returned by `real_roots()` | `.defining_polynomial()`, `.isolating_interval()`, `.to_root_of()`, `.verify_certificate()`, `.compare(other)`, `.refine()`, `.add(other)`, `.subtract(other)`, `.multiply(other)`, `.divide(other)`. |
    | [`cad::CadTree`](../../crates/symrs/src/math/solving/real_geometry/cad.rs) | Returned by cylindrical decomposition | `.variable_order()`, `.root()`, `.cells_at(depth)` (iterator). |
    | `cad::CadCell` | Returned via the tree | `.kind()`, `.dimension()`, `.sample()`, `.sign_table()`, `.children()`. |
    | `cad::CadCellKind` | `Root`, `Section`, `Sector` | Match the kind returned by `.kind()` on `CadCell`. |
    | `cad::ProjectionStats` | Returned with the tree when collecting projection statistics | Fields: `polynomials_per_level`, `cells`, `nullifications`. |
    | `CadLimits` | `default()` | `.with_max_cells(maximum)`, `.with_max_variables(maximum)`, `.with_max_steps(maximum)`, `.with_sos_search(candidates, height)`, `.with_elimination_limits(limits)`, `.with_real_algebraic_limits(limits)`. |
    | [`sturm_habicht::SturmHabicht`](../../crates/symrs/src/math/solving/real_geometry/sturm_habicht.rs) | Returned by `sturm_habicht_sequence()` | `.member(index)`, `.variations(&endpoint, limits)`. |
    | `sturm_habicht::SturmEndpoint` | `NegativeInfinity`, `Below(value)`, `Above(value)`, `PositiveInfinity` | Selects the endpoint or one-sided evaluation at a rational value. |
    | [`sos::SosCertificate`](../../crates/symrs/src/math/solving/real_geometry/sos.rs) | `from_gram(variables, monomials, gram, limits)` | `.basis_size()`, `.verify(&polynomial)` (default limits), `.weighted_squares(limits)`. |
    | `sos::SosDecomposition` | Returned by `decompose_sos()` | Match `Certified(certificate)`, `NotSos`, or `Undetermined`. |
    | [`wu::CharacteristicSet`](../../crates/symrs/src/math/solving/real_geometry/wu.rs) | Returned by `characteristic_set()` | `.equations()`, `.non_degeneracy_conditions()` (iterators). |
    | `wu::WuProofResult` | Returned by `wu_prove_theorem()` | Match `Proved { characteristic_set, non_degeneracy_conditions }`, `Disproved { counterexample }`, or `Undetermined`. |

    **Free Functions**

    | Function | Module & Purpose |
    | --- | --- |
    | [Cylindrical decomposition](../../crates/symrs/src/math/solving/real_geometry/cad.rs) | `cad`: build a `CadTree`, optionally reporting projection stats. The order must contain all input variables without duplicates. |
    | `decide_real_sentence(&formula, limits)`, `eliminate_quantifiers(&formula, limits)`, `choose_variable_order(&polynomials, &variables)` | `qe`: decide or eliminate with explicit budgets; reorder one freely permutable block. |
    | `sturm_habicht_sequence(&p, &x, limits)`, `count_real_roots(&p, &x, limits)`, `tarski_query(&p, &q, &x, limits)` | `sturm_habicht`: generate the sequence, count distinct roots, or compute their signed count. |
    | `verify_sos_certificate(&p, &certificate, limits)`, `decompose_sos(&p, limits)` | `sos`: verify with explicit limits or search for a certificate. |
    | `pseudo_rem(&p, &divisor, &x, limits)`, `characteristic_set(hypotheses, order, limits)`, `wu_prove_theorem(hypotheses, &conclusion, order)`, `wu_prove_theorem_with_limits(hypotheses, &conclusion, order, limits)` | `wu`: pseudo-reduce, triangularize, or check a polynomial implication. The last variable ranks highest. |
    | `real_roots(&p)`, `real_roots_with_limits(&p, limits)` | `symrs`: isolate distinct real roots of a univariate polynomial. |
    | `real_roots_with_multiplicities(&p)` | `symrs::math::solving::real_algebraic`: return the same ordered roots with their input multiplicities. |

??? info "Rust examples"

    Refute the claim that there is no square root of two in `(1, 2)`, then eliminate `x` from
    the open formula `∃x: x² = a`. The latter yields a condition equivalent to `a >= 0`.

    ```rust
    use symrs::real_geometry::formula::RealFormula;
    use symrs::{Expr, Polynomial, Symbol, parse_expr};

    fn main() -> Result<(), Box<dyn std::error::Error>> {
        let x = parse_expr("x")?;
        let square = parse_expr("x^2")?;
        let two = Expr::integer(2);
        let p = Polynomial::from_expr(&square)?;
        let q = Polynomial::from_expr(&two)?;
        let root = RealFormula::eq(&p, &q);
        let in_interval = RealFormula::expr_gt(&x, &Expr::integer(1))?
            & RealFormula::expr_lt(&x, &two)?;
        let no_root_in_interval = RealFormula::forall(Symbol::new("x"), !root | !in_interval);
        let decision = no_root_in_interval.decide()?;
        assert!(decision.is_false());
        let sample = decision.evidence().expect("false universal has a counterexample");
        for (_, coordinate) in sample {
            coordinate.verify_certificate()?;
        }

        let has_root = RealFormula::exists(
            Symbol::new("x"),
            RealFormula::expr_eq(&square, &parse_expr("a")?)?,
        );
        let condition = has_root.eliminate_quantifiers()?;
        assert_eq!(condition.free_variables(), [Symbol::new("a")].into());
        Ok(())
    }
    ```

    For explicit budgets, pass a `CadLimits` value such as `CadLimits::default().with_max_cells(128)`
    to the `_with_limits` methods.

### Tests, benchmarks, and demos

- [Geometry unit tests](../../crates/symrs/src/math/solving/real_geometry/tests.rs) cover Lazard projection and valuations, alternating QE, budgets,
  Sturm–Habicht, SOS and Wu. [Brown ordering tests](../../crates/symrs/src/math/solving/real_geometry/qe/ordering.rs#L74) check ranking and block
  boundaries. [Real-algebraic unit tests](../../crates/symrs/src/math/solving/real_algebraic/mod.rs) check root isolation, arithmetic and limits.
- [Adversarial CAD/QE tests](../../crates/symrs/tests/real_geometry_adversarial.rs) cover close
  Mignotte roots, degree-20 Wilkinson roots, cusps, tangencies and nullified 3D fibers.
  [Python regressions](../../python/tests/test_real_geometry.py) cover the corresponding public types
  and errors. The runnable [algebra and geometry demo](../../demos/algebra_geometry_crypto.py#L59)
  exercises QE, SOS and Wu; run `.venv/bin/python -B demos/algebra_geometry_crypto.py` from the root.
- The [offline SMT-LIB test](../../crates/cs/verify/tests/smtlib_qfnra_corpus.rs) checks 47 `QF_NRA` problems
  (25 SAT, 22 UNSAT). It validates supplied reference points separately from the solver’s own models.
  Run `cargo test -p symrs-verify --test smtlib_qfnra_corpus` without an external solver.
- Z3 4.13.3 agreed on all 47 verdicts and accepted all 25 reference points exported by the Rust test.
  To compare verdicts and check SAT models, run the [Z3 verifier](../../scripts/verify_z3_qfnra.py)
  with `python scripts/verify_z3_qfnra.py` from the repository root. These finite checks do not prove
  CAD or quantifier elimination correct. The [historical sweeps](../BENCHMARKS.md#32-historical-pre-release-audits),
  including 120 additional degenerate queries, have no committed drivers.

[Documentation Index](../index.md)