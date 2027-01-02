"""Exact identities and input boundaries for the differential geometry bindings."""

from __future__ import annotations

from fractions import Fraction

import pytest
from symrs import E, Expr, sqrt, symbols
from symrs.diffgeom import (
    Chart,
    Connection,
    CoordinateTensor,
    Curvature,
    DifferentialForm,
    MetricTensor,
    OrthonormalFrame,
)


def test_custom_metric_keeps_exact_components_and_an_ordered_chart() -> None:
    chart = Chart(["t", E("x")])
    diagonal = Fraction(2, 3)
    off_diagonal = Fraction(1, 2)
    metric = MetricTensor(chart, [[diagonal, off_diagonal], [off_diagonal, -diagonal]])

    assert metric.chart == chart
    assert chart.coordinates == [E("t"), E("x")]
    assert chart.dimension == metric.dimension == 2
    assert isinstance(metric.determinant, Expr)
    assert metric.determinant.as_rational() == Fraction(-25, 36)
    assert metric.inverse_component(0, 1).as_rational() == Fraction(18, 25)
    assert metric.component(1, 1).as_rational() == Fraction(-2, 3)
    assert metric.signature() == (1, 1)
    assert metric.volume_density().as_rational() == Fraction(5, 6)


def test_signature_at_checks_exact_points_independently_of_declaration() -> None:
    chart = Chart(["x", "y"])
    metric = MetricTensor(chart, [["x", 0], [0, 1]], signature=(2, 0))

    assert metric.signature() == (2, 0)
    assert metric.signature_at([Fraction(-1, 3), 0]) == (1, 1)
    with pytest.raises(ValueError, match="singular"):
        metric.signature_at([0, 0])


def test_chart_and_metric_reject_invalid_python_inputs() -> None:
    with pytest.raises(TypeError, match="non-text iterable"):
        Chart("xy")
    with pytest.raises(TypeError, match="symbol expression"):
        Chart([E("x + y")])
    with pytest.raises(ValueError, match="duplicate coordinate"):
        Chart(["x", E("x")])

    chart = Chart(["x", "y"])
    with pytest.raises(ValueError, match="expected 2 components"):
        MetricTensor(chart, [[1], [1]])
    with pytest.raises(ValueError, match="do not agree"):
        MetricTensor(chart, [[1, 0], [1, 1]])
    with pytest.raises(ValueError, match="signature is inconsistent"):
        MetricTensor(chart, [[1, 0], [0, 1]], signature=(1, 1))
    with pytest.raises(TypeError):
        MetricTensor(chart, [[1.0, 0], [0, 1]])  # ty: ignore[invalid-argument-type]
    with pytest.raises(IndexError, match="outside chart dimension"):
        MetricTensor.minkowski(2).component(2, 0)


def test_sphere_connection_geodesics_and_metric_compatibility() -> None:
    metric = MetricTensor.sphere2()
    connection = Connection(metric)
    expected = E("-sin(theta)*cos(theta)")

    assert connection.christoffel_first.variance == (0, 3)
    assert connection.christoffel_second.variance == (1, 2)
    gamma = connection.christoffel_second.component((0, 1, 1))
    assert (gamma - expected).simplify().as_rational() == 0
    theta, phi = connection.geodesic_equations([0, 1], [0, 0])
    assert (theta - expected).simplify().as_rational() == 0
    assert phi.as_rational() == 0
    assert connection.covariant_derivative(metric.covariant_tensor()).is_zero()
    with pytest.raises(ValueError, match="expected 2 components"):
        connection.geodesic_equations([0], [0, 0])


def test_sphere_curvature_contracts_to_exact_rational_scalars() -> None:
    connection = Connection(MetricTensor.sphere2(Fraction(3, 2)))
    curvature = connection.curvature()

    assert isinstance(curvature.riemann, CoordinateTensor)
    assert curvature.riemann.variance == (1, 3)
    assert curvature.riemann_covariant().variance == (0, 4)
    assert curvature.ricci.variance == (0, 2)
    assert curvature.ricci_scalar.as_rational() == Fraction(8, 9)
    assert curvature.kretschmann().as_rational() == Fraction(64, 81)
    assert curvature.einstein().is_zero()
    with pytest.raises(ValueError, match="at least three coordinates"):
        curvature.weyl()


def test_metric_connection_and_curvature_methods_on_unit_sphere() -> None:
    metric = MetricTensor.sphere2()

    connection = metric.connection()
    assert isinstance(connection, Connection)
    gamma = connection.christoffel_second.component((0, 1, 1))
    assert (gamma + E("sin(theta)*cos(theta)")).simplify().as_rational() == 0

    curvature = metric.curvature()
    assert isinstance(curvature, Curvature)
    assert curvature.ricci_scalar.as_rational() == 2
    ricci = metric.ricci_tensor()
    assert ricci.variance == (0, 2)
    assert not ricci.is_zero()
    assert metric.ricci_scalar().as_rational() == 2
    assert metric.einstein_tensor().is_zero()
    assert metric.kretschmann_scalar().simplify().as_rational() == 4


@pytest.mark.parametrize("parameter", ["s", E("s")])
def test_metric_geodesics_use_formal_chart_jets(parameter: Expr | str) -> None:
    metric = MetricTensor(Chart(["x", "y"]), [[1, 0], [0, 1]])

    assert metric.geodesic_equations(parameter=parameter) == [
        E("Derivative(2, x, s)"),
        E("Derivative(2, y, s)"),
    ]


def test_metric_geodesics_reject_non_symbol_parameter() -> None:
    metric = MetricTensor.minkowski(2)

    with pytest.raises(TypeError, match="symbol expression"):
        metric.geodesic_equations(E("s + 1"))


def test_rank_generic_derivatives_and_killing_equations() -> None:
    metric = MetricTensor.minkowski(2)
    x = E("x")
    tensor = CoordinateTensor(metric.chart, 1, 1, [0, x, 0, 0])
    dilatation = CoordinateTensor.vector(metric.chart, [0, x])
    translation = CoordinateTensor.vector(metric.chart, [0, 1])

    assert tensor.lie_derivative(dilatation).component((0, 1)) == 2 * x
    derivative = Connection(metric).covariant_derivative(tensor)
    assert derivative.variance == (1, 2)
    assert derivative.component((0, 1, 1)).as_rational() == 1
    assert not metric.is_killing(dilatation)
    assert metric.is_killing(translation)
    assert metric.killing_equations(translation).is_zero()
    with pytest.raises(ValueError, match="same coordinate chart"):
        tensor.lie_derivative(CoordinateTensor.vector(Chart(["x", "t"]), [0, 1]))


def test_schwarzschild_vacuum_has_nonzero_exact_kretschmann_scalar() -> None:
    curvature = Curvature(MetricTensor.schwarzschild(2))

    assert curvature.ricci.is_zero()
    assert curvature.kretschmann().subs({"r": 8}).as_rational() == Fraction(3, 4096)


def test_boulware_deser_gauss_bonnet_from_symbolic_radical() -> None:
    t, r, u, v, phi, alpha, mass, cosmological = symbols("t r u v phi alpha M Lambda")
    root = sqrt(1 + 8 * alpha * mass / r**4 + 4 * alpha * cosmological / 3)
    f = 1 + r**2 / (4 * alpha) * (1 - root)
    diagonal = [
        -f,
        1 / f,
        r**2 / (1 - u**2),
        r**2 * (1 - u**2) / (1 - v**2),
        r**2 * (1 - u**2) * (1 - v**2),
    ]
    rows = [[entry if i == j else 0 for j in range(5)] for i, entry in enumerate(diagonal)]
    metric = MetricTensor(Chart([t, r, u, v, phi]), rows, signature=(4, 1))
    curvature = metric.curvature()
    scalar = curvature.ricci_scalar.without_conditions()
    ricci = curvature.ricci
    raised = ricci.raise_index(0, metric).raise_index(1, metric)
    square = ricci.contract_with(raised, [(0, 0), (1, 1)]).component([]).without_conditions()
    k = curvature.kretschmann().without_conditions()
    gb = (scalar**2 - 4 * square + k).cancel(conditions=False)

    # Trace of the five-dimensional vacuum Einstein-Gauss-Bonnet equation.
    assert (alpha * gb + 3 * scalar - 10 * cosmological).cancel(conditions=False).is_zero()


def test_flrw_supports_formal_and_explicit_scale_factors() -> None:
    formal = MetricTensor.flrw("a", spatial_curvature=1)
    assert [symbol.name for symbol in formal.chart.coordinates] == ["t", "r", "theta", "phi"]
    expected_radial = E("Derivative(0, a, t)^2/(1 - r^2)")
    assert (formal.component(1, 1) - expected_radial).simplify().as_rational() == 0

    explicit = Curvature(MetricTensor.flrw_with_scale_factor(E("t")))
    assert explicit.einstein().component((0, 0)).subs({"t": 2}).as_rational() == Fraction(3, 4)
    assert explicit.weyl().is_zero()
    with pytest.raises(ValueError, match="spatial curvature must be"):
        MetricTensor.flrw("a", spatial_curvature=2)


def test_ads_and_ds_have_opposite_scalar_curvatures_and_kerr_is_off_diagonal() -> None:
    assert Curvature(MetricTensor.ads(2)).ricci_scalar.as_rational() == -3
    assert Curvature(MetricTensor.ds(2)).ricci_scalar.as_rational() == 3
    kerr = MetricTensor.kerr("M", Fraction(1, 2))
    assert kerr.signature() == (3, 1)
    assert kerr.component(0, 3) == kerr.component(3, 0)
    assert kerr.component(0, 3).as_rational() is None


def test_forms_preserve_wedge_order_and_cartan_identities() -> None:
    chart = Chart(["x", "y"])
    x, y = chart.coordinates
    dx = DifferentialForm(chart, 1, {(0,): 1})
    dy = DifferentialForm(chart, 1, [((1,), 1)])
    xy_dy = DifferentialForm(chart, 1, {(1,): x * y})

    assert dx.wedge(dy).coefficient((0, 1)).as_rational() == 1
    assert dy.wedge(dx).coefficient((0, 1)).as_rational() == -1
    assert dy.wedge(dy).is_zero()
    derivative = xy_dy.exterior_derivative()
    assert derivative.coefficient((0, 1)) == y
    assert derivative.exterior_derivative().is_zero()
    assert xy_dy.interior_product([0, 1]).coefficient(()) == x * y
    assert xy_dy.lie_derivative([1, 0]).coefficient((1,)) == y


def test_hodge_star_tracks_orientation_and_indefinite_signature() -> None:
    metric = MetricTensor.minkowski(2)
    dt = DifferentialForm(metric.chart, 1, {(0,): 1})

    star_dt = dt.hodge_star(metric)
    assert star_dt.coefficient((1,)).as_rational() == -1
    assert dt.hodge_star(metric, reversed=True).coefficient((1,)).as_rational() == 1
    assert star_dt.hodge_star(metric) == dt
    with pytest.raises(ValueError, match="basis element"):
        dt.coefficient((0, 1))


def test_orthonormal_sphere_frame_gives_spin_connection_and_gaussian_curvature() -> None:
    metric = MetricTensor.sphere2()
    theta = DifferentialForm(metric.chart, 1, {(0,): 1})
    phi = DifferentialForm(metric.chart, 1, {(1,): "sin(theta)"})
    frame = OrthonormalFrame(metric, [(1, theta), (1, phi)])

    assert frame.coframe(1) == phi
    connection = frame.spin_connection(0, 1).coefficient((1,))
    curvature = frame.curvature_form(0, 1).coefficient((0, 1))
    assert (connection + E("cos(theta)")).simplify().as_rational() == 0
    assert (curvature - E("sin(theta)")).simplify().as_rational() == 0
    assert (frame.gaussian_curvature() - 1).simplify().as_rational() == 0
    with pytest.raises(ValueError, match="coframe sign"):
        OrthonormalFrame(metric, [(0, theta), (1, phi)])
