# Differential Geometry

A metric tells you how to measure lengths and angles in a coordinate chart. From those local measurements, SymRS computes how vectors change along a curve, how the space curves, and how differential forms behave.

## Quick Start

On the unit two-sphere, use the usual polar angle $0<\theta<\pi$ and a local interval for azimuth $\phi$. Build the metric, reuse its connection, and contract the curvature to get the Ricci scalar.

```pycon
>>> from symrs.diffgeom import Chart, CoordinateTensor, MetricTensor
>>> sphere = MetricTensor.sphere2()
>>> connection = sphere.connection()
>>> curvature = connection.curvature()
>>> scalar = curvature.ricci_scalar
>>> scalar.as_rational()
(2, 1)
```

$$
g=d\theta^2+\sin^2\theta\,d\phi^2,\qquad R=2.
$$

![Curvature and geodesics on a two-sphere in a local coordinate chart](../assets/figures/differential_geometry.svg){ .domain-figure }

## Core Workflows

### Build a negatively curved metric

On the upper half-plane $y>0$, divide the Euclidean metric by $y^2$. In two dimensions the Ricci scalar is twice the Gaussian curvature.

```pycon
>>> chart = Chart(["x", "y"])
>>> hyperbolic = MetricTensor(chart, [["1/y^2", 0], [0, "1/y^2"]], signature=(2, 0))
>>> hyperbolic_scalar = hyperbolic.ricci_scalar()
```

$$
g=\frac{dx^2+dy^2}{y^2},\qquad R=-2,\qquad K=-1.
$$

### Find a geodesic residual and a metric symmetry

A geodesic satisfies one differential equation per coordinate. The sphere’s metric does not depend on $\phi$, so its azimuthal coordinate vector is a Killing vector: moving along that vector preserves the metric.

```pycon
>>> theta_residual = sphere.geodesic_equations("s")[0]
>>> azimuthal = CoordinateTensor.vector(sphere.chart, [0, 1])
>>> sphere.is_killing(azimuthal)
True
```

$$
\ddot\theta-\sin\theta\cos\theta\,\dot\phi^2=0,\qquad \mathcal L_{\partial_\phi}g=0.
$$

Alternatively, pass one differentiable coordinate expression per axis in chart order to the module-level
`geodesic_equations(connection, affine_param, coord_funcs)` to evaluate the residuals along that curve.
For a supplied Killing vector, `killing_conserved_quantity(metric, vector, affine_param, coord_funcs)`
evaluates its contraction with the curve velocity.

### Work with forms and an orthonormal coframe

A coframe gives a local unit basis of one-forms. Its spin connection measures how that basis varies; the Gaussian curvature follows from the curvature form.

```pycon
>>> from symrs.diffgeom import Chart, DifferentialForm, MetricTensor, OrthonormalFrame
>>> chart = Chart(["theta", "phi"])
>>> metric = MetricTensor(chart, [[1, 0], [0, "sin(theta)^2"]], signature=(2, 0))
>>> e_theta = DifferentialForm(chart, 1, {(0,): 1})
>>> e_phi = DifferentialForm(chart, 1, {(1,): "sin(theta)"})
>>> frame = OrthonormalFrame(metric, [(1, e_theta), (1, e_phi)])
>>> omega_phi = frame.spin_connection(0, 1).coefficient((1,))
>>> gaussian = frame.gaussian_curvature()
```

$$
(\omega^{0}{}_{1})_{\phi}=-\cos\theta,\qquad K=1.
$$

For spacetime metrics and their physical interpretation, see [General Relativity](../physics/general_relativity.md).

## API at a Glance

| `symrs.diffgeom` entry point | Use it to… |
| --- | --- |
| `Chart`, `CoordinateTensor` | Set coordinate order and build vectors or tensors with explicit components. |
| `MetricTensor`, `MetricTensor.sphere2(radius=None)`, `metric.signature_at(coordinates)` | Build a metric (unit radius by default for the sphere) or check its inertia at an exact point. |
| `connection.covariant_derivative(tensor)`, `connection.geodesic_equations(velocity, acceleration)` | Differentiate tensors or assemble affine geodesic residuals from chart derivatives. |
| `metric.geodesic_equations(parameter)`, `geodesic_equations(connection, affine_param, coord_funcs)` | Form residuals for formal jets or evaluate them along an explicit curve. |
| `killing_equations(metric, vector)`, `is_killing_vector(metric, vector)`, `is_conformal_killing_vector(metric, vector)` | Test a supplied vector field; the conformal check returns its factor or `None`. |
| `killing_conserved_quantity(metric, vector, affine_param, coord_funcs)` | Compute the metric pairing with the velocity along a curve. |
| `Curvature`, `.riemann`, `.ricci`, `.ricci_scalar`, `.weyl()` | Inspect curvature components and contractions. |
| `DifferentialForm`, `.wedge()`, `.exterior_derivative()`, `.hodge_star()` | Compute with alternating forms and the metric. |
| `OrthonormalFrame`, `.spin_connection()`, `.curvature_form()`, `.gaussian_curvature()` | Use a signed coframe to compute connection and curvature forms. |

## Guarantees, Internals & Verification

??? info "Chart, metric, and curvature contracts"

    - **Chart and components.** A `Chart` is an ordered list of 1–6 distinct coordinate symbols.
      Order fixes the coordinate orientation and the meaning of zero-based component axes.
      A dense `CoordinateTensor` of variance $(p,q)$ has the upper slots first and the lower
      slots last; its final slot varies fastest in the flat component list.
    - **Metric domain and signature.** A metric is a symmetric matrix of exact expressions with
      an exact inverse on its regular locus. The determinant carries the entry-domain conditions
      and, for a symbolic determinant, a nonzero guard. Read these via `metric.domain_conditions()`
      in Rust. `signature()` returns a supplied declaration or attempts exact inertia inference;
      a declaration $(n_+,n_-)$ is checked for dimension and decidable contradictions, not proved
      throughout a chart. `signature_at` recomputes inertia after exact substitution, independently
      of the declaration. It rejects singular points and proven nonzero-guard violations;
      opaque or unproved predicates and any chart inequalities remain caller obligations.
      In Python, `metric.determinant.conditions` exposes the recorded guards.
      [`expr.without_conditions()`](../../python/symrs/_symrs.pyi) returns the bare value with
      its guards removed. It neither checks chart inequalities nor extends a local formula to singular
      points; use it for display or comparison only once you have established the relevant restrictions.

    **Connection and contractions.** The connection is torsion-free and metric-compatible.
    Christoffel symbols use slot order $(\rho,\mu,\nu)$ but are not tensors under chart changes.
    The mixed curvature convention is

    $$
    R^\rho{}_{\sigma\mu\nu}=\partial_\mu\Gamma^\rho_{\nu\sigma}-\partial_\nu\Gamma^\rho_{\mu\sigma}
    +\Gamma^\rho_{\mu\lambda}\Gamma^\lambda_{\nu\sigma}-\Gamma^\rho_{\nu\lambda}\Gamma^\lambda_{\mu\sigma}.
    $$

    Ricci contracts the first and third slots. The fully covariant Weyl tensor is zero in dimension
    three and is not provided below dimension three. `metric.geodesic_equations(parameter)` returns
    the residuals $\ddot{x}^\rho+\Gamma^\rho_{\mu\nu}\dot{x}^\mu\dot{x}^\nu$ in chart order. The formal jet
    `Derivative(n, x, parameter)` denotes the coordinate function $x(\lambda)$ for $n=0$
    and its $n$th derivative otherwise; the Christoffel coefficients are evaluated on the
    order-zero jets. Set each residual equal to zero; the method neither solves the ODE nor
    checks a trajectory against the chart domain. On a `Connection`, supply velocity and
    acceleration components directly instead when you already know the chart jets.

    **Killing tests and first integrals.** Supply a contravariant vector on the metric's chart; the API
    computes $\mathcal L_Xg$ rather than solving for unknown Killing fields. A conformal test returns
    $\psi$ only when $\mathcal L_Xg=2\psi g$ normalizes exactly, with $\psi=0$ for an ordinary Killing
    vector. `None` means the residual was not certified to vanish. The first-integral helper verifies
    the Killing condition, then returns $g(X,\dot x)$; it does not verify that the supplied curve
    is an affine geodesic or stays on the regular chart.

    **Forms and work limits**

    - **Forms and coframes.** A `DifferentialForm` stores nonzero coefficients of increasing
      wedge axes, with permutation signs and canceled-term domain restrictions preserved.
      The scalar basis has empty axes; degrees below zero or above chart dimension admit only zero.
      The Hodge star uses the chosen orientation and metric volume density $\sqrt{|\det g|}$.
      `OrthonormalFrame` accepts a supplied signed coframe only if each residual of
      $g=\sum_a\epsilon_a\theta^a\otimes\theta^a$ normalizes to exact zero. It computes the
      torsion-free connection forms $\omega^a{}_b$ and uses $\Omega=d\omega+\omega\wedge\omega$.

    - **Failure boundaries.** Geometry reports invalid shapes, unsupported differentiation and
      exhausted exact-work bounds as errors. Coordinate tensors are capped at rank 12 and 131,072
      components; scalar normalization and derivatives have separate bounds. A false `is_zero()`
      or `is_killing()` is not a proof of nonvanishing when the scalar normalizer cannot prove zero.

??? info "Python and Rust entry points"

    Use [`symrs.diffgeom`](../../python/symrs/diffgeom.py) and the [type stubs](../../python/symrs/_domain_stubs.pyi) for accepted argument types. Geometry accepts exact values (expressions, integers, `Fraction` values, or parseable expression strings), not floats. Geometry and form errors normally become `ValueError`; invalid component indices map to `IndexError`, and unsupported scalar types to `TypeError`.

    The [Rust crate](../../crates/math/diffgeom/Cargo.toml) exports coordinate geometry through [`symrs_diffgeom`](../../crates/math/diffgeom/src/lib.rs) and uses the [shared expression API](../../crates/symrs/src/lib.rs). See the [Python binding](../../crates/python/src/math/diffgeom/mod.rs) and its [chart](../../crates/python/src/math/diffgeom/mod.rs#L36), [geometry methods](../../crates/python/src/math/diffgeom/mod.rs#L313), and [forms](../../crates/python/src/math/diffgeom/forms.rs) entry points.

    The module-level curve and Killing helpers also have [Rust entry points](../../crates/math/diffgeom/src/symmetry/mod.rs).
    For null tetrads, ADM data, and vacuum field equations, see the [General Relativity API](../physics/general_relativity.md#api-at-a-glance).

    | Rust type | Constructors | Key methods |
    | --- | --- | --- |
    | [`Chart`](../../crates/math/diffgeom/src/chart.rs) | `Chart::new(coordinates: Vec<Symbol>)` | `.dimension()`, `.coordinates()`, `.coordinate(index)`. |
    | [`CoordinateTensor`](../../crates/math/diffgeom/src/tensor.rs) | `CoordinateTensor::from_components(chart, upper, lower, components)`, `CoordinateTensor::from_fn(chart, upper, lower, function)`, `CoordinateTensor::vector(chart, components)` | `.chart()`, `.variance()`, `.component(indices)`, `.is_zero()`, `.lie_derivative(vector)`. |
    | [`MetricTensor`](../../crates/math/diffgeom/src/metric/mod.rs) | `new(chart, rows)`, `with_signature(chart, rows, signature)`; [`sphere2(radius)` and `sphere3(radius)`](../../crates/math/diffgeom/src/metric/named.rs). | `.chart()`, `.dimension()`, `.component(row, column)`, `.inverse_component(row, column)`, `.determinant()`, `.domain_conditions()`, `.signature()`, `.signature_at(coordinates)`, `.volume_density()`, `.covariant_tensor()`, `.killing_equations(vector)`, `.is_killing(vector)` and [curvature and geodesic shortcuts](../../crates/math/diffgeom/src/metric/mod.rs#L212). |
    | `Signature` | `Signature::new(positive, negative)` | `.positive()`, `.negative()`. |
    | [`Connection`](../../crates/math/diffgeom/src/metric/mod.rs#L396) | `Connection::new(&metric)` or `metric.connection()` | `.metric()`, `.christoffel_first()`, `.christoffel_second()`, `.covariant_derivative(tensor)`, `.geodesic_equations(velocity, acceleration)`, `.geodesic_equations_along(parameter)`, `.curvature()`. |
    | [`Curvature`](../../crates/math/diffgeom/src/metric/mod.rs#L630) | `Curvature::new(&metric)`, `Curvature::from_connection(&connection)`, `metric.curvature()`, or `connection.curvature()` | `.riemann()`, `.riemann_covariant()`, `.ricci()`, `.ricci_scalar()`, `.einstein()`, `.weyl()`, `.kretschmann()`. |
    | [`DifferentialForm`](../../crates/math/diffgeom/src/forms/mod.rs) | `DifferentialForm::new(chart, degree, terms)`, `DifferentialForm::zero(chart, degree)` | `.chart()`, `.degree()`, `.is_zero()`, `.coefficient(axes)`, `.add(other)`, `.wedge(other)`, `.exterior_derivative()`, `.interior_product(vector)`, `.lie_derivative(vector)`, `.hodge_star(metric, orientation)`, `.codifferential(metric)`, `.laplace_de_rham(metric)`. |
    | `Orientation` | `Orientation::ChartOrder`, `Orientation::Reversed` | Hodge-star orientation. |
    | [`OrthonormalFrame`](../../crates/math/diffgeom/src/forms/frame.rs) | `OrthonormalFrame::new(&metric, coframe)` with `(FrameSign, DifferentialForm)` pairs | `.coframe(index)`, `.spin_connection(a, b)`, `.curvature_form(a, b)`, `.gaussian_curvature()` (2D). |
    | `FrameSign` | `FrameSign::Positive`, `FrameSign::Negative` | Squared norm of each coframe member. |
    | `GeometryError` | Returned by fallible coordinate and metric operations. | Invalid inputs, undecidable symbolic checks, and exhausted work bounds. |
    | `FormError` | Returned by fallible exterior and frame operations. | Includes `FormError::Geometry` for a wrapped `GeometryError`. |

    The direct metric contractions recompute curvature. Call `metric.curvature()` once for several
    invariants, or `connection.curvature()` if you already have the connection. `Curvature.ricci_scalar`
    is a property in Python and an accessor method in Rust; `MetricTensor.ricci_scalar()` is a
    method in both languages.

??? info "Tests and demos"

    - [Metric tests](../../crates/math/diffgeom/src/metric/mod.rs) check exact inversion, symmetry, signature and domain validation. [Curvature tests](../../crates/math/diffgeom/src/curvature.rs) compare with analytical results such as the two-sphere.
    - [Exterior and frame tests](../../crates/math/diffgeom/src/forms/tests.rs) check $d^2=0$, Hodge signs and orientation, codifferential signs, and the Cartan structure equations.
    - [Python geometry tests](../../python/tests/test_diffgeom.py) cover metrics, curvature, geodesics, and forms. The [extended binding regressions](../../python/tests/test_dom_geom_stats.py) compare translations, dilation, and shear and check residuals and the Killing contraction on a parametrized curve. The [physics and GR demo](../../demos/physics_gr_quantum.py) computes round-sphere invariants and exterior derivatives. There is no dedicated geometry benchmark or external oracle harness.

[Documentation Index](../index.md)
