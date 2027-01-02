# High-Energy Physics

`symrs.hep` connects scattering algebra with loop integration: simplify spin and color factors, compute
and integrate tree amplitudes, turn graphs into integral families, and reduce and evaluate their master
integrals.

## Quick Start

Construct a massless one-loop box and extract the Symanzik polynomials. $U$ encodes the graph
connectivity; $F$ also depends on masses and kinematic invariants.

```python
from symrs import S, hep

s, t = S("s", "t")
box = hep.FeynmanGraph.massless_box(s, t)
assert box.loop_number() == 1
polys = box.symanzik()
U, F = polys.u, polys.f
```

$$
U = x_1+x_2+x_3+x_4, \qquad F = -s x_1 x_3 - t x_2 x_4.
$$

To run the [full pipeline demo](../../demos/hep_full_pipeline.py) from the repository root:

```sh
uv run python demos/hep_full_pipeline.py
```

## Core Workflows

### Choose a Dirac scheme and a gauge group

Use `proj_l` for $(1-\gamma_5)/2$. Here `four_dim` uses physical four-dimensional gamma algebra. For color,
the closed generator pair sums to $T_F\,\dim(\mathrm{adj})$.

```python
from symrs import hep

assert hep.dirac_trace(["proj_l"], scheme="four_dim").scalar_value() == 2
pair = hep.Color.generator("a", "i", "j") * hep.Color.generator("a", "j", "i")
assert pair.contract_with_group(hep.GaugeGroup.so(6)).scalar_value() == hep.GaugeGroup.so(6).dim_adj() / 2
assert pair.contract_with_group(hep.GaugeGroup.sp(4)).scalar_value() == 5
```

### Build scattering kinematics and tree amplitudes

`MultiPointKinematics` builds the scalar products from on-shell masses and momentum conservation. For
helicity amplitudes, supply spinors instead. In this example a five-gluon Berends–Giele amplitude agrees
exactly with Parke–Taylor over a prime field.

```python
from symrs import hep

five = hep.MultiPointKinematics([0] * 5)
assert [str(s) for _, s in five.basis()] == ["s12", "s23", "s34", "s45", "s51"]
point = hep.SpinorKinematics.generate_modular(1_000_000_007, 5, seed=12345)
order = list(range(5))
pt = hep.parke_taylor(order, [0, 1])
assert hep.gluon_amplitude(point, order, [-1, -1, 1, 1, 1]) == point.evaluate_parke_taylor_reduced(pt)
```

### Reduce loop integrals and count masters

Give Laporta a family and a target propagator-power tuple. The massless bubble reduces $(2,1)$ to $(1,1)$
with coefficient $(3-d)/s$ in the chosen seed window. For a separate, geometric count at an exact
kinematic point, use the Lee–Pomeransky polynomial $G=U+F$ or the Baikov polynomial on a cut.

```python
from symrs import S, hep

s, t = S("s", "t")
family = hep.IntegralFamily.massless_bubble(s)
reduction = family.reduce_result([(2, 1)], bounds=(2, 0), modular=True)
assert reduction.masters == [(1, 1)]
coefficient = reduction.solutions[(2, 1)][(1, 1)]

box = hep.FeynmanGraph.massless_box(s, t)
polys = box.symanzik()
point = {"s": -1, "t": -2}
assert hep.CriticalPointSystem.from_lee_pomeransky(polys, 0b1111, point).count() == 1
assert hep.count_lee_pomeransky_masters(polys, point) == 3
```

### Evaluate a Euclidean integral

Use exact hyperlogs if the graph is linearly reducible in a supported chart. The vacuum bubble below gives
a finite period $\log 2$ at $D=2$; at $D=4$ the same API returns its logarithmic residue, $1$. For a
regulated Laurent expansion instead, sector decomposition isolates endpoint poles from the finite
integrals.

```python
from math import isclose
from symrs import hep

vacuum = hep.FeynmanGraph.from_edges(2, [(0, 1, 1), (0, 1, 2)], [])
assert vacuum.linear_reducibility().reducible
period = vacuum.integrate_period(dimension=2)

box = hep.FeynmanGraph.massless_box(-1, -2)
sectors = hep.SectorDecomposition.from_symanzik(box.symanzik(), [1] * 4)
coefficients = sectors.laurent(0).evaluate({}, quadrature_order=32)
assert set(coefficients) == {-2, -1, 0}
assert isclose(coefficients[-2], 2)
```

### Solve a canonical differential equation

Moser–Lee canonicalization can remove an apparent double pole and reduce the connection to $\epsilon$ times
constant residues. Supply canonical boundary values $J(1)=(0,1)$ and expand about the ordinary point
$x_0=1$. The first component at order $\epsilon^2$ is $\log^2 x$.

```python
from symrs import S, hep

x, eps = S("x", "eps")
system = hep.DifferentialEquationSystem.from_matrix(
    x, eps, [[eps / x, 1 / x**2 + eps / x], [0, eps / x]],
)
canonical = system.canonicalize()
assert canonical.dlog_letters() == [x]
expansion = canonical.expand_hyperlogs(1, [[0, 1]], 2)
weight_two = expansion[2][0].to_expr(x - 1)
```

If a canonical basis is unavailable, the numerical flow API can continue an original-basis boundary value
along a chosen path; it does not require an $\epsilon$-form.

### Keep parameters symbolic, then transport a certified matrix

A one-direction equation can depend on other kinematic symbols. It differentiates only the
flow coordinate; spectators are coefficients in $\mathbb Q(t_1,\ldots,t_k)$, not additional
equations. This applies to `from_matrix`, `from_family` and `multi.project(x)`. In contrast,
`multi.verify_integrability()` checks relations between the active directions.

`from_matrix`, `gauge_transform` and each element of `from_matrices` accept a native `Matrix`
or an iterable of rows. A flow matrix must be square. For example, the following system has
a moving pole at $x=t$ and needs no change of spectator coordinate.

```python
from symrs import M, S, hep

x, t, eps = S("x", "t", "eps")
system = hep.DifferentialEquationSystem.from_matrix(x, eps, M([[eps * t / (x - t)]]))
assert system.spectator_symbols == ["t"]
assert system.singular_points() == [t]
assert system.residue_matrix(t)[0][0] == eps * t
assert system.is_epsilon_form()
assert system.canonicalize().spectator_symbols == ["t"]

fixed = system.substitute({t: 1})
solver = hep.MpIntegralEvaluator(fixed, 96, hep.EvaluationOptions(epsilon_order=2))
first = solver.evaluate_frobenius_matrix("1", "1.5")
frame = solver.evaluate_matrix(first, "1.5", "2")
assert frame[0][0][0].contains(1)
assert frame[1][0][0].contains(0)
regular = solver.fundamental_matrix("1.5", "2")
assert regular[1][0][0].real.lower > 0
```

`substitute` acts simultaneously and does not change the original. Use `gauge_transform(T)`
for $I=TJ$. `singular_points()` reports exact finite roots when denominators split over the
coefficient field; `residue_matrix(a)` retains the regulator, whereas a canonical residue has
the overall $\epsilon$ removed. Specialize all remaining spectators before requesting numerical
poles or compiling either numerical evaluator.

When a quadratic factor in the flow coordinate is linear in an inert parameter,
`canonicalize()` can use one root as a new spectator and solve for the old parameter.
For instance, setting $4v^2+2tv+t=0$ gives $t=-4v^2/(2v+1)$ and splits
the denominator $4x^2+2tx+t$. `canonical.spectator_map` records these substitutions by
original name (an empty dictionary if none). Apply them alongside `canonical.variable_map`
when comparing the original system with the canonical one. The gauge certificate includes
the Jacobian of the flow coordinate; no derivative with respect to a spectator is taken.

Matrix methods return `ComplexBall` entries indexed by `[epsilon power][row][column]`, from
zero through `epsilon_order`. `fundamental_matrix(a, b)` gives $U(b,a)$ with $U(a,a)=I$.
`evaluate_matrix` accepts a complete jet in the same format, so continuation does not discard
previous uncertainty. The regular transition is computed once per step for all columns. These
two ordinary-point methods refer to the stored dyadic endpoints and the actual polygonal path.

For a fixed simple pole $q$, `evaluate_frobenius_matrix(q, x)` encloses

$$
\Phi_q(x)=H_q(z)\exp(R_q\log z),\qquad z=x-q,\quad H_q(0)=I,\quad R_q=\operatorname{Res}_q A.
$$

The initial argument lies in $(-\pi,\pi]$ plus `winding` full turns. At a positive
integer resonance, the coefficients of $H_q$ are polynomials in $\log z$. The solver
splits $n-\operatorname{ad}R_q(0)$ exactly and sets the free constant on its generalized
kernel to zero. The tail bound for each logarithmic power includes all omitted
degrees, and the logarithm and matrix exponential are enclosed too. This differs from the
single-vector `evaluate_frobenius`, whose mode extraction remains an estimate. To match two
principal-branch frames at an ordinary point $m$, `connection_matrix(a, b, m)` solves
$$
\Phi_b(m) C_{ab}=\Phi_a(m)
$$
before rounding the jet; it rejects a match if invertibility cannot be certified.

`evaluate_frobenius_matrix` and `connection_matrix` take **exact** coordinates: an integer,
`Fraction`, rational expression, decimal string, `"p/q"`, or a pair for real and imaginary
parts. A finite decimal denotes the decimal itself, not a nearby pole. The solver translates
the rational connection to the exact pole before generating local coefficients. In particular,
the two frames in a match use the same point even when the coordinates are not dyadic.

```python
from fractions import Fraction
from symrs import M, S, hep

x, eps = S("x", "eps")
q = Fraction(1, 36)
system = hep.DifferentialEquationSystem.from_matrix(x, eps, M([[eps / x + eps / (x - q)]]))
solver = hep.MpIntegralEvaluator(system, 128, hep.EvaluationOptions(epsilon_order=1))
match = ("0.01", "-0.01")
connection = solver.connection_matrix("0", "1/36", match)
assert connection[0][0][0].contains(1)
assert solver.evaluate_frobenius_matrix(q, match)[0][0][0].contains(1)
```

The width of a matched frame depends on the conditioning of the solve, not just the input
precision. Check both projections of every `ComplexBall` and increase `precision_bits` if
necessary. An approximate pole supplied as a decimal is not made exact by increasing precision.

### Subtract UV poles in a scalar graph

`feynman_coproduct` groups isomorphic contraction terms and returns the multiplicities with
both forest factors. An empty factor list means the unit. Each graph in a factor list carries
a map of contracted vertex IDs to insertion UV orders. `zimmermann_forests` instead preserves
the individual embeddings as lists of internal edge IDs.

Minimal subtraction uses the pole projector $R$, so the counterterm is $-R(B)$ for the
Bogoliubov preparation $B$. Supply the Laurent coefficients, including positive orders needed
when multiplying lower-loop poles. The callback receives the actual factor and its insertion
orders. It must supply UV rather than IR poles; the algebra does not evaluate diagrams or choose
tensor insertion channels.

```python
from symrs import E, hep

bubble = hep.FeynmanGraph.massless_bubble(E("p2"))
bare = {-1: 1, 0: E("2 - log(p2_over_mu2)")}
_, counterterm, renormalized, diagnostic = hep.graph_minimal_subtraction(
    bubble, lambda graph, insertions: bare,
)
assert counterterm == {-1: E(-1)}
assert renormalized == {0: bare[0]}
assert diagnostic is None
```

A `None` diagnostic certifies that the root counterterm is polynomial in the listed kinematic
symbols and that every pole coefficient meets the superficial UV-degree bound. For example,
`weights={"p2": 2}` admits the squared external momentum at weight two. By default weights
are empty, which certifies only constant poles. A diagnostic string explains why this test could
not certify locality; it is not itself a proof of nonlocality.

### Compute elliptic cut periods and local series

For the equal-mass sunrise use $s=p^2/m^2$ and $D=2-2\epsilon$. At $\epsilon=0$ the
homogeneous Picard–Fuchs operator is

$$
(s-3)+(3s^2-20s+9)\partial_s+s(s-1)(s-9)\partial_s^2.
$$

```python
from fractions import Fraction
from symrs import E, S, hep

s, eps, r = S("s", "eps", "r")
sunrise = hep.EqualMassSunrise(s, eps)
basis = sunrise.at_epsilon(0).frobenius(0, order=3)
assert basis.is_logarithmic
assert basis.first.coefficients == [1, Fraction(1, 3), Fraction(5, 27), Fraction(31, 243)]
cut = hep.EqualMassSunrise.periods_d2(r)  # r² = s
assert cut.wronskian_over_pi().subs(r, 4) == E("-1/140")
```

Use `None` for a Frobenius expansion at infinity. In a repeated-root basis the full second
solution is the reported second series plus the first times the local logarithm. Set
`order` to the final degree to retain. The regulated sunrise also exposes local series over
$\mathbb{Q}(\epsilon)$, without expanding in $\epsilon$. For another quartic family,
`QuarticPeriods(variable, roots)` takes four ordered rational-function roots and exposes
the cross ratio, complete periods, pulled-back operator, and Wronskian. These local
formulas do not choose a numerical continuation path or certify a global branch.

A general `PicardFuchsOperator` accepts exact algebraic constants in its rational functions
of the differentiation variable. Coefficients are listed in increasing derivative order.
For $D_s^2+\sqrt{3}$, zero is an ordinary point with indicial polynomial $r(r-1)$:

```python
from symrs import S, hep, sqrt

s = S("s")
operator = hep.PicardFuchsOperator(s, [sqrt(3), 0, 1])
assert operator.singular_points() == []
assert operator.indicial_polynomial(0) == [0, -1, 1]
assert len(operator.frobenius(0, order=6).solutions) == 2
```

`singular_points()` reports the finite poles after division by the leading derivative coefficient.
Local series require rational exponents. Specialize any remaining free parameters before
expanding; algebraic coefficients and centers do not need a numerical approximation.

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `dirac_trace`, `dirac_trace_with_scheme`, `Tensor`, `GaugeGroup`, `Color` | Trace chiral Dirac words, contract Lorentz tensors, or reduce SU/SO/Sp color factors. |
| `Kinematics`, `MultiPointKinematics`, `TensorReducer` | Reduce on-shell scalar products, inspect Gram constraints, or project loop numerators. |
| `SpinorKinematics`, `parke_taylor`, `gluon_amplitude`, `quark_gluon_amplitude`, `DdmColorMetric` | Evaluate helicity amplitudes and combine ordered gluon amplitudes with the color metric. |
| `Model`, `UfoModel`, `Process`, `tree_amplitude_squared` | Import a model, generate diagrams, and compute supported tree-level spin/color sums. |
| `Rambo`, `BreitWignerChannel`, `integrate_cross_section` | Integrate an averaged matrix element and optionally bin observables. |
| `FeynmanGraph`, `BaikovRepresentation`, `CriticalPointSystem`, `landau_singularities` | Route graphs, construct representations and cuts, count masters, and find candidate singularities. |
| `feynman_coproduct`, `zimmermann_forests`, `graph_minimal_subtraction` | Enumerate scalar UV contractions and forests, run minimal subtraction, and check pole locality. |
| `EqualMassSunrise`, `QuarticPeriods`, `PicardFuchsOperator` | Compute cut periods and Wronskians, or expand arbitrary-order operators with exact algebraic coefficients. |
| `IntegralFamily`, `ReconstructionOptions`, `SyzygyIbpGenerator`, `IbpReductionCache` | Reduce integral families with sparsity, line symmetries, pinched-sector alias discovery (`discover_sector_aliases`, `with_sector_alias`), tangent identities, and reusable reductions. |
| `HyperlogWord`, `HyperlogExpr`, `SymbolExpr`, `integrate_parametric_auto` | Work with multiple polylogarithms, symbols and coproducts, or integrate linearly reducible kernels. |
| `DifferentialEquationSystem`, `CanonicalSystem`, `MultiParameterDifferentialEquation` | Construct, project and specialize exact spectator-dependent connections; extract poles and residues or certify a canonical expansion. |
| `IntegralEvaluator`, `MpIntegralEvaluator`, `AuxiliaryMassFlow`, `PicardFuchsOperator` | Transport Laurent boundary data, enclose normalized MP matrix frames and match connections, or expand Picard–Fuchs operators at rational or algebraic centers. |
| `SectorDecomposition`, `SectorLaurent` | Factor endpoint singularities and evaluate Euclidean Laurent coefficients. |
| `FeynmanGraph.from_dot`, `Model.from_ufo_dir`, `Model.from_ufo_sources` | Import Feynman graphs and tree-level model declarations. |
| `IntegralFamily.to_kira_yaml`, `parse_kira_tables`, `parse_fire_tables` | Export Kira configuration and read external reductions. |
| `from_form_expr`, `to_form_expr`, `read_lhef`, `write_lhef` | Exchange supported FORM expressions and nominal event records. |

See [Interoperability & External Solvers](../compute/interoperability.md#high-energy-physics) for examples and the distinction between unchecked and verified table imports.

## Guarantees, Internals & Verification

[Documentation index](../index.md) · [Python bindings](../../crates/python/src/domains/physics/hep/mod.rs) · [Rust crate guide](https://github.com/juliandzzz/symrs/blob/main/crates/physics/hep/README.md)

The scalar UV graph algebra and local elliptic recurrences live in the Rust
[renormalization](../../crates/physics/hep/src/graph/renormalization/mod.rs) and
[elliptic flow](../../crates/physics/hep/src/flow/elliptic/mod.rs) modules. The new Python APIs
share the [HEP extension type contracts](../../python/symrs/_hep_posgeom_stubs.pyi).

??? info "Scattering conventions and projection domains"

    - The metric is mostly minus. Traces use $\{\gamma^\mu,\gamma^\nu\}=2g^{\mu\nu}$ and
      $\operatorname{tr}1=4$ even at symbolic $d$. `dirac_trace` defaults to `scheme="strict"` and
      rejects chiral input in that mode. With no dimension supplied, `four_dim` uses 4 and the other
      schemes use symbolic `d`.
    - `four_dim` requires exactly four dimensions. `ndr` anticommutes $\gamma_5$ and rejects ambiguous
      traces with an odd number of $\gamma_5$ and at least four ordinary gammas away from $d=4$. `larin`
      replaces axial currents and standalone $\gamma_5$ by Levi-Civita/Clifford products. `bmhv`
      anticommutes $\gamma_5$ with the four-dimensional part and commutes it with the evanescent part, of
      dimension $d-4$. The prescriptions need not agree at $O(\epsilon)$; trace reduction does not supply
      finite renormalization factors.
    - `Kinematics` is the $2\to2$ convenience interface. `MultiPointKinematics` takes at least three
      **squared** masses; signs $-1$ (incoming) and $+1$ (outgoing) give $\sum_i\sigma_i p_i=0$. The pair
      basis enforces only on-shell conditions and this linear conservation law. `check_gram_4d` can report
      `"satisfied"`, `"violated"`, or `"unresolved"`; for six or more legs extra Gram conditions are not
      imposed on the symbolic basis. A rank check is not a real Minkowski feasibility test.
    - Explicit `GaugeGroup.su`, `.so`, and `.sp` use $T_F=1/2$ with Hermitian generators. $N$ is the
      defining representation dimension, not the rank; for compact $\mathrm{Sp}(N)$ it must be even.
      `Color.contract()` without an explicit group retains the default SU convention.
    - `TensorReducer.reduce` projects simultaneously selected loop momenta at arbitrary tensor rank. The
      weight must be invariant under simultaneous orthogonal transformations fixing the external span (no
      parity-odd transverse tensor). Use a nonsingular Gram basis spanning the external dependence; scalar
      loop dots remain unevaluated. `reduce_dimension_shifted(expression, propagator_shifts, powers)`
      instead avoids a Gram inverse for **one** loop, with denominators $(q-r_i)^2-m_i^2+i0$, `None` for
      $r_i=0$, positive powers, and explicitly indexed loop numerators. It returns tensor coefficients and
      shifted scalar-integral dimensions and powers, not the values of those integrals.

??? info "Helicity, model import, and cross-section normalization"

    - Spinor kinematics use all-outgoing null momenta and validate momentum conservation. They can be
      constructed from spinor pairs or momentum twistors, or generated over complex, rational, or prime
      fields. Berends–Giele returns ordered massless trees with $i g^{n-2}$ removed; orders and reference
      spinors use zero-based leg labels, and helicities are indexed by leg. `DdmColorMetric` supplies the
      exact $(n-2)!\times(n-2)!$ half-ladder Gram matrix; `gluon_squared` sums colors at fixed helicity at
      a complex point, without coupling or initial-state averaging.
    - JSON model import validates its schema. `Model.from_ufo_dir(path)` and
      `Model.from_ufo_sources(name, files)` read supported declarative UFO files without importing or
      executing them. `UfoModel.unsupported_vertices()` lists rules not evaluable by the tree engine; a
      topology may still be generated. `tree_amplitude_squared` includes interference but returns an
      unaveraged spin/color sum, not a cross section.
    - RAMBO samples labeled final-state phase space, including massive daughters with weights.
      `integrate_cross_section` expects a spin/color-**averaged** squared matrix element; it supplies the
      incoming flux and divides by the supplied identical-particle `symmetry_factor`. Cuts can be imposed
      in the callback. With inputs in GeV and consistent amplitude normalization, the two-body QED demo
      returns $\mathrm{GeV}^{-2}$; the reported error is a Monte Carlo standard error.

??? info "Graph geometry and sparse IBP"

    - Graphs preserve labeled external legs. Internal edge order determines the Schwinger parameters and
      physical denominators. In DOT import, supplying `id` on an internal edge requires one on every
      internal edge; the IDs set their order. $U$ is the spanning-tree sum; $F$ adds masses and two-forest
      kinematics with a minus sign for Minkowski cut invariants. `to_ibp_family` validates the external
      Gram data, returns `None` for a scaleless graph, and places auxiliary completion lines last; those
      lines admit nonpositive powers only.
    - `BaikovRepresentation` returns the full Gram polynomial in independent denominator coordinates. The
      algebraic measure includes the Jacobian and Gram powers, not angular factors, phases, or contours.
      `loop_by_loop` gives ordered one-loop stages. `maximal_cut(mask)` sets selected independent
      coordinates to zero; it is not a higher-power residue. Sector and protection masks use bit $i$ for
      line or parameter $i$ in the relevant ordering.
    - Master counting computes the finite-dimensional critical algebra $\partial P=0$, $wP-1=0$ at the
      supplied **exact rational** kinematic point, with multiplicity. It excludes $P=0$, not zero-valued
      coordinates. A positive-dimensional ideal is an error, and a count at one sample does not prove
      genericity. The family count sums over nonempty Schwinger sectors, or their orbits with the
      invariant dimensions of stabilizers when valid polynomial-preserving symmetries are supplied.
    - Landau output gives proper algebraic loci, not a physical-sheet test. Finite pinches require
      $U\ne0$ on the selected support. For one loop the second-type system sets $U=F=0$ and requires
      proportional active gradients; beyond one loop it reports the raw $U=F=0,\ \partial F=0$
      candidate system, not a complete discriminant at infinity. Several equations in a
      `joint_zero_set` must vanish together.
    - Laporta uses finite seed windows and sparse sector blocks. `discover_symmetries()` returns
      line-permutation generators that preserve the family; enable them with
      `with_discovered_symmetries()` or use the default discovery in `reduce_result`.
      `SyzygyIbpGenerator(family, protected_mask, max_degree)` solves a bounded polynomial ansatz for
      $v\cdot\partial D_i=f_iD_i$ on selected physical lines. Its rows never raise protected propagator
      powers; it is not a complete module basis over all degrees.
    - In Rust, `ReductionStats.certification` records how the reduction was checked. Direct rational
      elimination and modular reconstruction with at most one remaining symbol give
      `CertificationKind::Exact` (exact row-space verification). For multivariate reconstruction,
      `CertificationKind::ModularProbes { probes }` counts independent finite-field solves at fresh
      primes. These checks do not prove equality over the rational-function field.
    - In Python, `family.reduce_result(...)` reports `certification_kind` (`"exact"` or
      `"modular_probes"`). Check `is_exact_certified` if you need a proof. `verification_probes`
      gives the number of independent probes, or `None` for exact verification.
    - `max_seeds` (unbounded by default, counted after zero-sector and applicable symmetry pruning) and
      `ReconstructionOptions` (default `max_line_degree=128` on a radial line) are work budgets, not fixed
      limits on dimension or variable count. Insufficient work or failed checks raise an error. A master
      of one finite seed window need not be globally irreducible. `IbpReductionCache` reuses solutions by
      family, canonical target and specialization, not seed window; descending recurrences recheck
      applicability when used.

??? info "Hyperlogs, canonical form, and numerical integration"

    - Hyperlogs use iterated kernels $dt/(t-a)$ and shuffle products. Symbol words factor nonzero rational
      letters into multiplicative factors; `SymbolExpr` supports shuffle, deconcatenation and
      integrability checks. A zero symbol does not prove an equality of functions: constants and other
      information discarded by the symbol require an independent argument.
    - HyperInt-style compatibility-graph reduction searches for a Fubini order with linear factors at each
      stage. Failure to find one is not proof of non-polylogarithmic behavior. An alphabet does not
      certify convergence or absence of contour poles. Explicit `integrate_parametric` and
      `integrate_parametric_auto` fix the last variable to one; use a homogeneous kernel for projective
      integration. These and `integrate_zero_to_infinity` accept `max_weight=` to set the active
      hyperlog-weight budget (default 10) and `rationalize=True` to try a supported contour-certified
      quadratic coordinate change. Endpoint divergence checks are on by default; disabling them asks for
      regularized finite parts, not a convergence guarantee.
    - Automated graph periods use scalar unit powers in positive even $D$ and $a=n-LD/2\ge0$, with $n$
      lines and $L$ loops. For $a>0$ the projective kernel is $\Gamma(a) U^{a-D/2}/F^a$; at $a=0$ the
      result is the logarithmic residue. Sector decomposition instead uses $d=D-2\epsilon$ with a
      Euclidean prefactor $e^{\gamma_E L\epsilon}\Gamma(\sum_i\nu_i-Ld/2)/\prod_i\Gamma(\nu_i)$ and no
      extra loop-measure factor. `laurent` isolates poles by endpoint subtraction; `evaluate` uses
      numerical quadrature at real Euclidean kinematics, not physical-region contour deformation.
    - `canonicalize` attempts exact Moser–Lee reduction of a real univariate rational connection with
      regulator-independent poles rational in the spectator chart. Success certifies $I=TJ$ against
      the original system after the reported changes of variables, with
      $dJ=\epsilon\sum_a R_a\,d\log(x-a)\,J$. Irreducibly irregular poles, unsupported pole locations, and
      failed balances or factorization are errors. `expand_hyperlogs(x0, boundary_at_x0, max_eps_order)`
      starts at a rational ordinary point with exact rational canonical boundary data, indexed by
      `[epsilon_order][component]` from order zero. Omitted boundary orders are zero; returned letters and
      argument are shifted by $x_0$.
    - Binary64 and multiprecision flow use Taylor and regular-singular Frobenius series, including
      resonant logarithms. An IBP-derived connection uses $d=4-2\epsilon$; use a regulator-regular basis
      for Laurent transport. `verify_integrability()` checks Pfaffian flatness exactly, but paths that
      cross or wind around poles can give different results. Boundary/branch choices and the physical
      interpretation of error estimates remain the caller’s responsibility.
      In Rust, `BoundarySeed::propagated_abs_error` returns `None` when the seed uncertainty is
      unknown, even on a zero-length path. A transport error estimate alone cannot bound the total.

### Tests, benchmarks, and demos

| Evidence | Where to check |
| --- | --- |
| Exact scattering algebra | [Chiral traces](../../crates/physics/hep/tests/physics_amplitudes/dirac_chiral.rs), [multipoint and tensor projections](../../crates/physics/hep/tests/physics_amplitudes/kinematics_pv.rs), [Parke–Taylor, BCFW and DDM comparisons](../../crates/physics/hep/tests/physics_amplitudes/spinor_color.rs). |
| Integral geometry and reduction | [Baikov, master counts and Landau loci](../../crates/physics/hep/tests/feynman_graphs/baikov_landau.rs), [four-variable sparse reconstruction](../../crates/physics/hep/tests/ibp/sparse_reconstruction.rs), [syzygy certificates](../../crates/physics/hep/tests/ibp/syzygy.rs). |
| Analytic and numerical comparisons | [Canonical gauges and box](../../crates/physics/hep/tests/loop_integration/flow_canonical.rs), [Abel’s five-term symbol](../../crates/physics/hep/tests/loop_integration/hyperlog_symbol.rs), [sector, UFO and RAMBO](../../crates/physics/hep/tests/loop_integration/sector_ufo_ps.rs). |
| Tests and timings | `cargo test -p symrs-hep`; [Laporta benchmark cases](../BENCHMARKS.md#24-high-energy-physics-laporta-ibp-cache-multi-loop-flows-cratesphysicshep). |
| Runnable Python | [Full pipeline](../../demos/hep_full_pipeline.py) (no SymPy), [IBP and numerical flow](../../demos/hep_ibp_flow.py), [complex contours](../../demos/hep_contour_eval.py). |