# Algebraic Number Theory

Use `symrs.ant` to compute in number fields, lift roots $p$-adically, find splitting fields, and work with rational elliptic curves and modular forms. Integer and rational results are exact; finite-precision objects and numerical estimates expose their precision separately.

## Quick Start

The curve $y^2=x^3-x$ has eight points over $\mathbb F_5$, including the point at infinity. Its Frobenius trace at 5 is therefore negative.

```pycon
>>> from symrs import ant
>>> curve = ant.EllipticCurveQ([0, 0, 0, -1, 0])
>>> curve.count_points(5)
8
>>> curve.a_p(5)
-2
```

At a prime of good reduction, Hasse’s bound constrains the trace:

$$
a_p=p+1-\#E(\mathbb F_p),\qquad |a_p|\leq 2\sqrt{p}.
$$

![Frobenius traces of y² = x³ − x with the Hasse bound, and normalized coefficients of the modular discriminant](../assets/figures/ant.svg){ .domain-figure }

The left panel shows traces at good primes; the right shows $\tau(n)/n^{11/2}$ for the weight-12 form $\Delta$. The panels illustrate two separate computations, not a match between this particular curve and $\Delta$.

## Core Workflows

### Work in the maximal order and factor a rational prime

Pass a monic irreducible polynomial in ascending degree order. The integral basis is given in power-basis coordinates. For $K=\mathbb Q(\sqrt{5})$, $\mathbb Z[\sqrt{5}]$ has index 2 in the maximal order, so its discriminant is not the field discriminant. Each prime factor is reported as $(e,f,N\mathfrak p)$; pair it with the corresponding row Hermite basis in `ideal_bases`.

```pycon
>>> from fractions import Fraction
>>> from symrs import ant
>>> field = ant.NumberField([-5, 0, 1])
>>> assert field.index == 2 and field.discriminant == 5
>>> golden_ratio = field.element([Fraction(1, 2), Fraction(1, 2)])
>>> assert field.integral_element(field.integral_coordinates(golden_ratio)) == golden_ratio
>>> assert golden_ratio.trace() == 1 and golden_ratio.norm() == -1
>>> assert len(field.integral_basis) == 2
>>> assert field.prime_decomposition(11).factors == [(1, 1, 11), (1, 1, 11)]
```

Use `class_group()` for certified invariant factors (or the class number) and `unit_group()` for torsion and fundamental units. Unit generators are available for $\mathbb Q$, quadratic fields and mixed-signature cubic fields; `unit_rank` gives the Dirichlet rank independently of generator support. A regulator is evaluated numerically, not returned as an exact logarithmic expression.

```pycon
>>> from symrs import ant
>>> field = ant.NumberField([5, 0, 1])  # Q(sqrt(-5))
>>> assert field.class_group().invariant_factors == [2]
>>> units = field.unit_group()
>>> assert (units.rank, units.torsion_order) == (0, 2)
```

### Lift roots and residue representatives

`Qp(p)(value, digits)` constructs a finite-precision ball from an exact rational; `precision` is the exponent of the error term, not the requested significant digit count. Cancellation only proves a lower bound for the valuation unless the result is known to be exactly zero. Use `hensel_lift_root` with a seed satisfying the convergence criterion, `hensel_lift_factors` for coprime factors modulo $p$, or `teichmuller` for the multiplicative representative of a residue.

```pycon
>>> from fractions import Fraction
>>> from symrs import ant
>>> q7 = ant.Qp(7)
>>> x = q7(Fraction(3, 49), 6)
>>> assert x.valuation() == ("exact", -2) and (x - x).valuation() == ("at_least", 4)
>>> root = q7.hensel_lift_root([-2, 0, 1], 3, 6)
>>> residue = root.unit_residue
>>> assert residue is not None and residue % 7 == 3 and residue**2 % 7**6 == 2
>>> lift = q7.teichmuller(3, 6)
>>> assert lift.pow(7, 6) == lift and lift.truncate(1) == q7(3, 1)
```

### Separate group classification from field construction

`galois_group` classifies supported irreducible polynomials over $\mathbb Q$. `splitting_field` instead represents all roots in one exact field and can enumerate the permutations induced by automorphisms. Both operations are bounded; not every degree or group is supported. For supported polynomials, `radical_roots` returns roots and the ordered definitions recording radical choices.

```pycon
>>> from symrs import ant
>>> cubic = [-2, 0, 0, 1]  # t³ − 2
>>> group = ant.galois_group(cubic)
>>> assert (group.name, group.order, group.is_solvable) == ("S3", 6, True)
>>> splitting = ant.splitting_field(cubic)
>>> assert splitting.degree == group.order
>>> assert len(splitting.roots) == 3 and len(splitting.automorphism_permutations()) == 6
```

### Study curves over the rationals

Give the long Weierstrass coefficients $[a_1,a_2,a_3,a_4,a_6]$ and use `None` for the point at infinity. `torsion_subgroup()` returns rational torsion points and invariant factors. `canonical_height()` returns an estimate and a truncation bound (excluding floating-point rounding). `two_isogeny_descent()` works on integral models $y^2=x^3+ax^2+bx$ and certifies the rank when the lower and upper bounds agree. For local computations, `count_points()` requires good reduction; `a_p()` also gives the Euler coefficient at bad primes.

```pycon
>>> from symrs import ant
>>> curve = ant.EllipticCurveQ([0, 0, 0, -1, 0])
>>> assert curve.torsion_subgroup().invariant_factors == [2, 2]
>>> assert curve.canonical_height((1, 0)) == (0.0, 0.0)
>>> assert curve.conductor() == 32 and curve.a_p(2) == 0
>>> descent = ant.EllipticCurveQ([0, 0, 0, -2, 0]).two_isogeny_descent()
>>> assert descent.rank_bounds == (1, 1) and descent.exact_rank == 1
```

### Compare the analytic and arithmetic data

`l_value(s)` evaluates at a real rational argument, defaulting to $s=1$. The value and its certified absolute error are exact `Fraction` objects. `l_derivative_at_one(r)` returns the derivative, whereas `bsd_invariants()` reports the leading Taylor coefficient $L^{(r)}(E,1)/r!$. Increase `working_bits` or `max_terms` to request a tighter enclosure. `analytic_rank().rank` is `None` when a lower derivative could not be proved zero; numerical closeness alone does not establish vanishing.

```pycon
>>> from symrs import ant
>>> curve = ant.EllipticCurveQ([0, 0, 1, -1, 0])  # 37a1
>>> rank = curve.analytic_rank(max_order=1)
>>> assert rank.rank == 1 and rank.root_number == -1
>>> assert abs(float(rank.derivatives[1].value) - 0.3059997738340523) < 1e-14
>>> basis = curve.mordell_weil_basis()
>>> assert basis.is_rank_certified and basis.free_generators == [(0, 0)]
>>> bsd = curve.bsd_invariants(basis.free_generators, max_order=1)
>>> sha = bsd.predicted_sha
>>> assert sha is not None and abs(sha.value - 1) <= sha.error_bound
```

The comparison uses the full-logarithmic-height pairing for the regulator and the real period summed over real components:

$$
\frac{L^{(r)}(E,1)}{r!}
=\frac{\Omega_E R_E\bigl(\prod_p c_p\bigr)|\operatorname{Sha}(E/\mathbf Q)|}{|E(\mathbf Q)_{\mathrm{tors}}|^2}.
$$

A Sha prediction is conditional on the supplied points generating the free part and on BSD; it is not a computation of the Tate–Shafarevich group. The point search uses an x-coordinate height bound on the minimal model. The rank bounds rely on supported two-descent cases, and only primes with proved saturation are listed. `is_rank_certified` requires matching rank bounds; `is_saturated` requires excluding every possible index prime. Only when both are true do the reported free generators form a basis modulo torsion.

The L-function evaluator supports real $s$ from $-16$ to $16$ and a requested absolute accuracy of 16–512 bits. The two-descent upper bound covers integral models with rational 2-torsion and certain odd-conductor curves with irreducible 2-torsion polynomial. When descent cannot bound the rank, the upper bound is `None`. The regulator uses twice the point-height normalization of `canonical_height()`.

### Compute modular forms to finite precision

`ModularFormSpace` distinguishes full and cusp spaces for $\Gamma_0(N)$ with trivial character. It gives dimensions and Sturm bounds; explicit cusp bases are available at level one and in supported higher-level cases. `QExpansion` stores exact coefficients through $q^{m-1}$ at precision $m$. Applying $T_n$ consumes coefficients at indices up to $n$ times the output index; it does not certify modularity of arbitrary input.

$$
\Delta=\frac{E_4^3-E_6^2}{1728}=q-24q^2+252q^3+O(q^4),
\qquad T_2\Delta=-24\Delta.
$$

```pycon
>>> from symrs import ant
>>> space = ant.ModularFormSpace(12, cusp=True)
>>> delta = ant.delta(8)
>>> assert ant.ModularFormSpace(12).dimension == 2 and space.dimension == 1
>>> assert space.cusp_basis(8) == [delta]
>>> assert space.hecke(2, delta) == delta.scale(-24).truncate(4)
>>> e4, e6 = ant.eisenstein_series(4, 8), ant.eisenstein_series(6, 8)
>>> assert (e4 * e4 * e4).coefficients[1] - (e6 * e6).coefficients[1] == 1728
```

## Module Map & Reference

| Workflow | Python entry points | Rust in `symrs-ant` |
| --- | --- | --- |
| Maximal orders, ideals and units | `NumberField`, `NumberFieldElement`, `PrimeDecomposition` | `number_field` |
| Local arithmetic and lifting | `Qp`, `PadicNumber` | `padic` |
| Group and root computations | `galois_group`, `splitting_field`, `radical_roots`, `cyclotomic_radicals` | `galois` |
| Rational elliptic curves | `EllipticCurveQ`, `TorsionSubgroup`, `MordellWeilResult` | `elliptic` |
| Elliptic L-values and BSD | `LFunctionResult`, `AnalyticRankReport`, `BsdReport` | `elliptic::l_function` |
| Rank bounds and rational generators | `MordellWeilBasis` | `elliptic::mordell_weil` |
| Modular forms and Hecke operators | `ModularFormSpace`, `QExpansion`, `eisenstein_series`, `delta` | `modular` |

[Python API reference](../reference/ant/index.md) · [Documentation Index](../index.md)
