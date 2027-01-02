# Algebraic Number Theory

Use `symrs.ant` to compute in number fields and class fields, lift roots $p$-adically, find splitting fields, work with curves and modular forms, and solve Diophantine equations. Integer and rational results are exact; finite-precision objects and numerical estimates expose their precision separately.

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

`galois_group` classifies irreducible polynomials over $\mathbb Q$ through degree six and selected actions through degree twelve. `splitting_field` instead represents all roots in one exact field and can enumerate the permutations induced by automorphisms. A group classification does not require constructing the splitting field. For supported polynomials, `radical_roots` returns roots and the ordered definitions recording radical choices.

```pycon
>>> from symrs import ant
>>> cubic = [-2, 0, 0, 1]  # t³ − 2
>>> group = ant.galois_group(cubic)
>>> assert (group.name, group.order, group.is_solvable) == ("S3", 6, True)
>>> splitting = ant.splitting_field(cubic)
>>> assert splitting.degree == group.order
>>> assert len(splitting.roots) == 3 and len(splitting.automorphism_permutations()) == 6
```

For an irreducible sextic, the classifier distinguishes **all 16 transitive actions**. The order alone does not determine the action: `S4SexticEven` and `S4SexticOdd` both have order 24 but only the former acts by even permutations. Likewise `G36Even` and `G36Odd` distinguish the two groups of order 36. `A5Sextic` and `S5Sextic` denote the projective actions on six points, not the natural actions on five.

The classifier factors resolvents over $\mathbb Q$ for the 15 unordered pairs and, when needed, the 15 perfect matchings $M$ of the roots:

$$
P(T)=\prod_{i<j}(T-r_i-r_j), \qquad
R(T)=\prod_M\left(T-\sum_{\{i,j\}\in M}r_i r_j\right).
$$

For squarefree resolvents the factor degrees are orbit sizes. If values coincide, replacing each root by $1/(r_i-t)$ for successive integers $t$ separates them without changing the action. Discriminant square classes distinguish the remaining cases. For sextics even after translation, a cubic in the squared roots and a quartic on sign choices avoid the coincident sums of opposite pairs.

For example, $a$ and $a^2+a$ with $a^6=6$ give different polynomials with the same dihedral action:

```pycon
>>> from symrs import ant
>>> for coefficients in ([-6, 0, 0, 0, 0, 0, 1], [30, -36, -54, -12, 0, 0, 1]):
...     group = ant.galois_group(coefficients)
...     assert (group.name, group.order) == ("D6", 12)
>>> triples = ant.galois_group([4, -36, 36, 6, -12, 0, 1])
>>> assert (triples.name, triples.order, triples.is_solvable) == ("C3WreathC2", 18, True)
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

### Compute with modular symbols and rational newforms

`ModularSymbols` works with the exact Manin quotient for $\Gamma_0(N)$ in even weight and trivial character. Its `dimension` includes noncuspidal symbols. For the default `sign="plus"`, `cuspidal_dimension` agrees with the dimension of holomorphic cusp forms. Matrices act on row coordinates; `cuspidal=True` restricts the Hecke matrix to the basis returned by `cuspidal_basis()`.

```pycon
>>> from symrs import ant
>>> symbols = ant.ModularSymbols(11)
>>> assert symbols.cuspidal_dimension == 1
>>> assert [symbols.hecke_matrix(p, cuspidal=True)[0][0] for p in (2, 3, 5)] == [-2, -1, 1]
>>> [component] = ant.ModularSymbols(23).newform_decomposition([(2, 1)])
>>> assert component.eigenpolynomial == [-1, 1, 1]  # X² + X − 1
```

The separator lists `(prime, multiplier)` terms in a linear combination of Hecke operators. The decomposition concerns the **new** cuspidal subspace. It rejects a combination that does not distinguish the newforms and their Galois conjugates, and it requires a single reflection sign (`"plus"` or `"minus"`).

### Compute ray class groups and class polynomials

Give each finite-modulus ideal generator in the base field’s integral basis. Real places are indexed from zero by increasing real root of the defining polynomial. The conductor is the minimal modulus defining the same ray class field and may be smaller than the input modulus. Artin symbols have additive coordinates modulo the invariant factors; Frobenius and splitting queries only apply away from the conductor.

```pycon
>>> from symrs import ant
>>> rationals = ant.NumberField([0, 1])
>>> ray = ant.RayClassGroup(rationals, [[40]], real_places=[0])
>>> assert ray.order == 16 and ray.invariant_factors == [2, 2, 4]
>>> assert ray.conductor == ([[40]], [0])
>>> assert ray.frobenius(3) == ray.artin([[3]]) and ray.residue_degree(3) == 4
>>> assert ray.splits_completely(41)
```

`hilbert_class_polynomial(D)` returns exact integer coefficients in ascending degree order. Negative nonfundamental order discriminants are supported and give the corresponding ring class polynomial. For example,

$$
H_{-23}(X)=X^3+3491750 X^2-5151296875 X+12771880859375.
$$

```pycon
>>> assert ant.hilbert_class_polynomial(-23) == [12_771_880_859_375, -5_151_296_875, 3_491_750, 1]
```

### Count points on hyperelliptic curves with Kedlaya’s algorithm

Give the ascending coefficients of a squarefree polynomial $Q$ of degree at least three (both odd degree $2g+1$ and even degree $2g+2$). `HyperellipticCurve(p, coefficients)` works over the odd prime field; `over_extension(p, modulus, coefficients)` takes an irreducible monic modulus in ascending order and a list of ascending field power-basis coordinates for each coefficient of $Q$.

```pycon
>>> from symrs import ant
>>> curve = ant.HyperellipticCurve(5, [1, 0, 1, 0, 0, 1])  # y² = x⁵ + x² + 1
>>> assert curve.genus == 2 and ant.kedlaya_point_count(curve) == 5
>>> zeta = ant.kedlaya_zeta(curve)
>>> assert zeta.numerator == [1, -1, 0, -5, 25]
```

Over the field of size $q$, `numerator` gives the ascending coefficients of $P(T)$ in $Z(T)=P(T)/((1-T)(1-qT))$. The count includes the points at infinity (one for odd degree; zero, one, or two rational points for even degree, computed via Harrison's $(d-1)$-dimensional affine Monsky–Washnitzer cohomology and leading-coefficient character deflation). Frobenius data are scaled $p$-adic residues, not an exact matrix over the integers: `frobenius_residues` represents $p^s F_q$ modulo $p^n$ for `frobenius_scale` $s$ and `frobenius_precision` $n$.

### Solve Thue and rational S-unit equations

`solve_thue(coefficients, m)` solves $F(x,y)=m$ in integers for an irreducible binary form of degree at least three. Entry $i$ multiplies $x^iy^{d-i}$. `solve_s_unit(primes)` solves $u+v=1$ over nonzero rational numbers supported on the given primes and returns ordered pairs of `Fraction` values, including signs and both orderings. Both solvers return complete lists when certification succeeds and raise on unsupported inputs or exhausted limits.

```pycon
>>> from symrs import ant
>>> assert ant.solve_thue([-2, 0, 0, 1], 1) == [(-1, -1), (1, 0)]
>>> assert len(ant.solve_s_unit([2, 3])) == 21
```

## Module Map & Reference

| Workflow | Python entry points | Rust in `symrs-ant` |
| --- | --- | --- |
| Maximal orders, ideals and units | `NumberField`, `NumberFieldElement`, `PrimeDecomposition` | `number_field` |
| Local arithmetic and lifting | `Qp`, `PadicNumber` | `padic` |
| Group classification (including all sextics) and root computations | `galois_group`, `splitting_field`, `radical_roots`, `cyclotomic_radicals` | `galois` |
| Rational elliptic curves | `EllipticCurveQ`, `TorsionSubgroup`, `MordellWeilResult` | `elliptic` |
| Elliptic L-values and BSD | `LFunctionResult`, `AnalyticRankReport`, `BsdReport` | `elliptic::l_function` |
| Rank bounds and rational generators | `MordellWeilBasis` | `elliptic::mordell_weil` |
| Modular forms and Hecke operators | `ModularFormSpace`, `QExpansion`, `eisenstein_series`, `delta` | `modular` |
| Modular symbols and newforms | `ModularSymbols`, `NewformComponent` | `modular::symbols` |
| Ray class groups and CM class polynomials | `RayClassGroup`, `hilbert_class_polynomial` | `class_field` |
| Hyperelliptic point counts and zeta functions | `HyperellipticCurve`, `KedlayaZeta`, `kedlaya_point_count`, `kedlaya_zeta` | `kedlaya` |
| Thue and rational S-unit equations | `solve_thue`, `solve_s_unit` | `diophantine` |

[Python API reference](../reference/ant/index.md) · [Documentation Index](../index.md)
