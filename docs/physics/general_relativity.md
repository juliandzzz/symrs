# General Relativity

A spacetime metric describes what clocks measure and how free-falling bodies move. SymRS computes curvature and equations of motion from a metric, classifies its Weyl tensor from a supplied null tetrad, and builds ADM constraints and vacuum field equations.

## Quick Start

On the Schwarzschild exterior, take $M>0$, $r>2M$, $0<\theta<\pi$, and a local azimuth interval. The Ricci tensor vanishes in vacuum, but the Kretschmann scalar detects the curvature that remains.

```pycon
>>> from symrs.diffgeom import MetricTensor
>>> schwarzschild = MetricTensor.schwarzschild("M")
>>> curvature = schwarzschild.curvature()
>>> curvature.ricci.is_zero(), curvature.einstein().is_zero()
(True, True)
>>> kretschmann = curvature.kretschmann()
```

$$
R_{ab}=G_{ab}=0,\qquad R_{abcd}R^{abcd}=\frac{48M^2}{r^6}.
$$

![Schwarzschild effective potentials with the photon sphere and ISCO, alongside a Flamm paraboloid](../assets/figures/diffgeom_gr.svg){ .domain-figure }

In geometrized units, the Schwarzschild innermost stable circular orbit (ISCO) for a massive test body is at $r=6M$. Flamm’s paraboloid embeds a constant-time equatorial spatial slice; it does not depict the full spacetime.

## Core Workflows

### Read the time–azimuth coupling in Kerr

In Boyer–Lindquist coordinates $(t,r,\theta,\phi)$, Kerr has an off-diagonal time–azimuth component. The `spin` argument is $a=J/M$, not the dimensionless spin $J/M^2$. Use a regular exterior chart; for a black hole with $|a|\le M$, take $r>M+\sqrt{M^2-a^2}$ and stay away from the polar axes.

```pycon
>>> kerr = MetricTensor.kerr("M", "a")
>>> time_azimuth = kerr.component(0, 3)
>>> time_azimuth == kerr.component(3, 0)
True
```

$$
g_{t\phi}=g_{\phi t}=-\frac{2Mar\sin^2\theta}{r^2+a^2\cos^2\theta}.
$$

The component uses a particular chart. To encode the symmetry of the metric before choosing a chart, use a symmetric head from `symrs.tensor` rather than the coordinate components.

```pycon
>>> from symrs.tensor import Index, SignedPermutation, TensorFactor, TensorHead
>>> from symrs.tensor import TensorProduct, TensorSum, Variance
>>> g = TensorHead("g", [Variance.Covariant] * 2, [SignedPermutation([1, 0])])
>>> b, c = Index.covariant("b"), Index.covariant("c")
>>> bc = TensorProduct([TensorFactor(g, [b, c])])
>>> cb = TensorProduct([TensorFactor(g, [c, b])])
>>> TensorSum([(1, bc), (-1, cb)]).canonicalize().is_zero()
True
```

$$
g_{bc}-g_{cb}=0.
$$

### Compute the Einstein tensor of an expanding universe

For spatially flat FLRW with scale factor $a(t)=t$, use $t>0$, $r>0$, and regular angular coordinates. The time–time component of the Einstein tensor gives the geometric side of the first Friedmann equation.

```pycon
>>> flrw = MetricTensor.flrw_with_scale_factor("t")
>>> einstein = flrw.einstein_tensor()
>>> time_time = einstein.component((0, 0))
```

$$
G_{tt}=3\left(\frac{a'(t)}{a(t)}\right)^2=\frac{3}{t^2}.
$$

### Set up equations for free fall

A geodesic residual is the left-hand side of the equation of motion. Set it to zero to obtain an ODE; the computation does not solve for a trajectory.

```pycon
>>> time_residual = flrw.geodesic_equations("s")[0]
```

$$
\ddot t + t\left(\dot r^2 + r^2\dot\theta^2 + r^2\sin^2\theta\,\dot\phi^2\right)=0.
$$

Dots denote derivatives with respect to the affine parameter $s$. If you already have velocity and acceleration values in chart order, pass them to `flrw.connection().geodesic_equations(velocity, acceleration)` instead. To evaluate the residuals on a supplied curve, use `geodesic_equations(flrw.connection(), "s", coord_funcs)` from `symrs.diffgeom`.

## API at a Glance

| Python entry point | Use it to… |
| --- | --- |
| `symrs.diffgeom.MetricTensor.schwarzschild(mass)`, `.kerr(mass, spin)` | Construct static or spinning black-hole metrics. |
| `MetricTensor.flrw(scale_factor, spatial_curvature=0)`, `.flrw_with_scale_factor(scale_factor, spatial_curvature=0)` | Use a named formal scale factor or a differentiable expression in cosmic time. |
| `MetricTensor.minkowski(dimension=4)`, `.ads(radius)`, `.ds(radius)` | Build flat, anti-de Sitter, or de Sitter comparison spacetimes. |
| `metric.curvature()`, `.einstein_tensor()`, `.kretschmann_scalar()` | Inspect the curvature, the Einstein tensor or a scalar invariant. |
| `metric.geodesic_equations(parameter)` | Set up the geodesic equations in chart order. |
| `NullTetrad(metric, l, n, m, m_bar)`, `.weyl_scalars(curvature)` | Validate a supplied Newman–Penrose tetrad and contract the Weyl tensor of the same metric. |
| `WeylScalars(scalars)`, `.components`, `.invariants()`, `.petrov_type()` | Inspect $\Psi_0,\ldots,\Psi_4$ and $(I,J)$, or classify the Weyl tensor as `PetrovType.O`, `.N`, `.III`, `.D`, `.II`, or `.I`. |
| `AdmDecomposition(metric, time_index)` | Read `.lapse`, `.shift`, `.spatial_metric`, and `.extrinsic_curvature`; compute `.hamiltonian_constraint()` and `.momentum_constraint()`. |
| `einstein_hilbert(metric, lambda_)`, `f_r(metric, f, curvature_symbol)`, `brans_dicke(metric, phi, omega, potential, field_symbol)` | Construct left-hand sides of the supported vacuum field equations. |
| `covariant_divergence(metric, tensor)` | Contract the first slot of a covariant rank-two tensor with the covariant derivative. |
| `symrs.tensor.TensorHead`, `TensorSum.canonicalize()` | Work with algebraic tensor symmetries independently of a chart. |

## Guarantees, Internals & Verification

??? info "Conventions and regular domains"

    Both FLRW constructors use $(t,r,\theta,\phi)$ and $k\in\{-1,0,1\}$; use a regular region
    with $1-kr^2>0$. `flrw` takes the name of a formal scale factor; `flrw_with_scale_factor`
    differentiates an explicit expression in cosmic time `t`. Schwarzschild and static AdS/dS use
    the same coordinate order away from chart singularities. Kerr uses Boyer–Lindquist coordinates
    with `spin` equal to $J/M$.

    The named Lorentzian metrics above use the mostly-positive convention. The declared signature does not prove that the chart is regular. Check the physical chart restrictions along with `metric.determinant.conditions`, and do not strip guards to evaluate a singular point. See [Differential Geometry](../math/differential_geometry.md) for the precise Ricci, Riemann and geodesic conventions and [Tensor Algebra](../math/tensor_algebra.md) for abstract-index reduction.

    The direct metric contractions recompute curvature. Call `metric.curvature()` once for several
    invariants, or `connection.curvature()` if you already have the connection. `Curvature.ricci_scalar`
    is a property in Python and an accessor method in Rust; `MetricTensor.ricci_scalar()` is a
    method in both languages.

    - **Newman–Penrose and Petrov.** Supply four contravariant components per vector in chart order.
      `l` and `n` are real; each component of `m` and `m_bar` is a `(real, imaginary)` pair.
      The tetrad must certify conjugation, the full Gram matrix, and completeness in four Lorentzian
      dimensions. In mostly-plus signature the nonzero pairings are $l\cdot n=-1$ and
      $m\cdot\bar m=1$ and their transposes; mostly-minus reverses both signs. The API does not
      construct a tetrad from the metric. Petrov classification is generic in symbolic parameters,
      not a classification of special parameter loci. Reduce identities between opaque functions
      before classification if they are outside the scalar normalizer.
    - **ADM slices.** `time_index` is zero-based; spatial axes keep their chart order. The spatial
      metric is taken positive definite (in $1+1$ dimensions only the time-negative convention
      is supported). The extrinsic curvature uses $K=(\mathcal L_\beta\gamma-\partial_t\gamma)/(2N)$.
      A known non-spacelike slice is rejected; undecidable lapse positivity is carried as a
      strict $N^2>0$ guard, visible in Python through `adm.lapse.conditions`. Retain the ADM domain
      conditions when using its fields separately. The constraints are vacuum residuals, not an
      evolution or constraint solver.
    - **Action equations.** These helpers implement the specified vacuum formulas, not arbitrary
      action variation, boundary terms, or matter sources. `lambda_` and `omega` must be chart-independent;
      `f` and `potential` may use their formal argument and chart-independent parameters. Brans–Dicke
      requires $\phi\ne0$ and returns `.metric_lhs` and the untraced `.scalar_lhs`. Its `.metric_divergence()`
      need not vanish off shell; `.noether_residual()` computes $\nabla^\mu E_{\mu\nu}+E_\phi\partial_\nu\phi/2$
      for the caller to check with `.is_zero()`.

??? info "Rust entry points and verification"

    Use the Python [`symrs.diffgeom`](../../python/symrs/diffgeom.py) and [`symrs.tensor`](../../python/symrs/tensor.py) modules. The Rust [metric constructors](../../crates/math/diffgeom/src/metric/named.rs) include `reissner_nordstrom`, `godel`, and `pp_wave`, which are not exposed in Python; `anti_de_sitter` and `de_sitter` appear there as `ads` and `ds`. See [`MetricTensor` geometry methods](../../crates/math/diffgeom/src/metric/mod.rs#L212), [`Connection`](../../crates/math/diffgeom/src/metric/mod.rs#L396), and [`Curvature`](../../crates/math/diffgeom/src/metric/mod.rs#L630).

    The Rust [Petrov API](../../crates/math/diffgeom/src/petrov.rs) uses `ComplexExpr` rather than Python pairs. Rust [`AdmDecomposition`](../../crates/math/diffgeom/src/adm.rs) has `time_index()`, `spatial_indices()`, and `domain_conditions()` accessors not exposed in Python. The [action-variation functions](../../crates/math/diffgeom/src/variation.rs) are exported by `symrs_diffgeom` and `symrs.diffgeom`.

    - [Metric tests](../../crates/math/diffgeom/src/metric/mod.rs) check domain and signature handling. The [curvature tests](../../crates/math/diffgeom/src/curvature.rs) verify Schwarzschild vacuum and $48M^2/r^6$, FLRW Friedmann components, and opposite AdS/dS scalar curvatures.
    - [Python GR tests](../../python/tests/test_diffgeom.py) cover the public metrics, invariants, and geodesics. The [extended binding regressions](../../python/tests/test_dom_geom_stats.py) exercise all Petrov types, a non-leading ADM time axis with variable shift, linear $f(R)$ versus Einstein–Hilbert, and the Brans–Dicke Noether residual. The [physics and GR demo](../../demos/physics_gr_quantum.py) computes Schwarzschild invariants. These tests use analytical references; there is no dedicated geometry benchmark or external oracle harness.

[Documentation Index](../index.md)
