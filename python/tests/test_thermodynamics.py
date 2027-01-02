"""Exact chemical thermodynamics and certified phase stability."""

from fractions import Fraction as F
from importlib import import_module

import pytest
from symrs import E, RealRoot, S, exp, log, sqrt, symbols
from symrs.numerics import RealBall, evaluate_ball
from symrs.statmech import thermodynamics as th


def assert_tightly_encloses_zero(expression):
    # The test supplies a physical state; enclose the exact value without its guards.
    enclosure = evaluate_ball(expression.without_conditions(), precision=96)
    assert enclosure.contains(0)
    assert enclosure.width < F(1, 10**20)


def bracket(lower, upper, denominator=100):
    return RealBall.from_bounds(F(lower, denominator), F(upper, denominator), precision=96)


def test_thermodynamics_import():
    assert import_module("symrs.statmech.thermodynamics") is th
    assert th.CubicEos.__module__ == th.__name__


@pytest.mark.parametrize(
    ("eos", "shape", "z_bounds"),
    [
        (th.CubicEos.VanDerWaals, (0, 0), (F(3, 8), F(3, 8))),
        (th.CubicEos.RedlichKwong, (1, 0), (F(1, 3), F(1, 3))),
        (th.CubicEos.SoaveRedlichKwong, (1, 0), (F(1, 3), F(1, 3))),
        (th.CubicEos.PengRobinson, (2, -1), (F(3074, 10000), F(3075, 10000))),
    ],
)
def test_cubic_exact_critical_constants(eos, shape, z_bounds):
    constants = eos.critical_constants()
    parameters = eos.pure_parameters(1, 1, 1, F(1, 4), 1)
    assert eos.shape == shape
    assert parameters.a == constants.omega_a
    assert parameters.b == constants.omega_b

    volume = constants.volume_over_b * parameters.b
    for residual in (
        eos.pressure(parameters, volume, 1) - 1,
        eos.pressure_derivative(parameters, volume, 1),
        eos.pressure_second_derivative(parameters, volume, 1),
        eos.spinodal(parameters, volume, 1),
        eos.compressibility_polynomial(constants.z, parameters.a, parameters.b),
        volume - constants.z,
    ):
        assert_tightly_encloses_zero(residual)
    lo, hi = z_bounds
    if lo == hi:
        assert_tightly_encloses_zero(constants.z - lo)
    else:
        z = evaluate_ball(constants.z)
        assert lo < z.lower <= z.upper < hi

    if eos == th.CubicEos.VanDerWaals:
        assert constants.omega_a == E(F(27, 64))
        assert constants.omega_b == E(F(1, 8))
    assert "RT" in eos._repr_latex_()
    assert r"\Omega" in constants._repr_latex_()
    assert "a =" in parameters._repr_latex_()


@pytest.mark.parametrize(
    ("eos", "z", "integral"),
    [
        (th.CubicEos.VanDerWaals, F(77, 90), E(F(1, 5))),
        (th.CubicEos.RedlichKwong, F(61, 60), F(3, 5) * log(F(4, 3))),
        (th.CubicEos.SoaveRedlichKwong, F(61, 60), F(3, 5) * log(F(4, 3))),
        (
            th.CubicEos.PengRobinson,
            F(38, 35),
            log((4 + sqrt(2)) / (4 - sqrt(2))) / (F(10, 3) * sqrt(2)),
        ),
    ],
)
def test_cubic_mixture_fugacities(eos, z, integral):
    mixture = th.CubicMixture(
        [th.CubicParameters(4, 1), th.CubicParameters(9, 2)],
        [F(1, 3), F(2, 3)],
        kij=[[0, F(1, 4)], [F(1, 4), 0]],
    )
    assert mixture.parameters.a == E(F(58, 9))
    assert mixture.parameters.b == E(F(5, 3))
    assert "b =" in mixture._repr_latex_()
    assert_tightly_encloses_zero(eos.attraction_integral(5, F(5, 3)) - integral)
    actual = eos.ln_fugacity_coefficients(mixture, 5, 2)
    departures = eos.residual_chemical_potentials(mixture, 5, 2)
    for ln_phi, mu, ratio, slope in zip(
        actual, departures, (F(3, 5), F(6, 5)), (F(12, 5), F(109, 30)), strict=True
    ):
        expected = ratio * (z - 1) - log(F(2, 3) * z) - slope * integral
        assert_tightly_encloses_zero(ln_phi - expected)
        assert_tightly_encloses_zero(mu / 2 - log(z) - ln_phi)
    helmholtz = eos.residual_helmholtz_over_rt(mixture.parameters, 5, 2)
    assert_tightly_encloses_zero(helmholtz + log(F(2, 3)) + F(29, 9) * integral)


def test_cubic_rejects_nonphysical_inputs():
    eos = th.CubicEos.PengRobinson
    params = th.CubicParameters(1, 1)
    with pytest.raises(ValueError, match="physical domain"):
        eos.pressure(params, 1, 1)
    with pytest.raises(ValueError, match="physical domain"):
        eos.pure_parameters(0, 1, 1, 0, 1)
    with pytest.raises(ValueError, match="sum to one"):
        th.CubicMixture([params], [F(1, 2)])
    with pytest.raises(ValueError, match="kij symmetry"):
        th.CubicMixture([params, params], [F(1, 2)] * 2, [[0, 1], [0, 0]])
    with pytest.raises(ValueError, match="incompatible dimensions"):
        th.CubicMixture([params, params], [1])
    with pytest.raises(ValueError, match="Z"):
        mix = th.CubicMixture([th.CubicParameters(100, 1)], [1])
        eos.ln_fugacity_coefficients(mix, 2, 1)


def test_root_isolation_and_gibbs_ordering():
    eos = th.CubicEos.VanDerWaals
    a, b = F(686, 2025), F(4, 45)
    expected = [F(n, 45) for n in (7, 14, 28)]
    roots = th.isolate_compressibility_roots(eos, a, b)
    assert len(roots) == 3
    for root, exact in zip(roots, expected, strict=True):
        assert isinstance(root, RealRoot)
        assert root.multiplicity == 1
        assert root.interval[0] < exact < root.interval[1]
        assert eos.compressibility_polynomial(exact, a, b).is_zero()

    result = th.select_minimum_gibbs_root(eos, a, b, precision_bits=96, max_refinements=128)
    minimum = result.minimum
    assert minimum.root.interval[0] < expected[0] < minimum.root.interval[1]
    assert len(result.alternatives) == 2
    assert all(minimum.gibbs_over_rt.upper < r.gibbs_over_rt.lower for r in result.alternatives)
    assert "<table>" in result._repr_html_() and "Minimum" in result._repr_html_()
    assert "Gibbs / RT" in minimum._repr_html_()


def test_root_multiplicity_physical_filter_and_error_paths():
    [critical] = th.isolate_compressibility_roots(th.CubicEos.VanDerWaals, F(27, 64), F(1, 8))
    assert critical.multiplicity == 3
    assert critical.interval[0] < F(3, 8) < critical.interval[1]
    assert "RootOf" in critical._repr_latex_()

    eos = th.CubicEos.PengRobinson
    zero, ideal = th.isolate_compressibility_roots(eos, 0, 0)
    assert zero.multiplicity == 2 and zero.interval[0] < 0 < zero.interval[1]
    assert ideal.multiplicity == 1 and ideal.interval[0] < 1 < ideal.interval[1]
    result = th.select_minimum_gibbs_root(eos, 0, 0)
    assert result.alternatives == []
    assert result.minimum.root.interval[0] < 1 < result.minimum.root.interval[1]
    assert result.minimum.gibbs_over_rt.contains(0)
    with pytest.raises(ValueError, match="closed exact expressions"):
        th.isolate_compressibility_roots(eos, "A", 0)
    with pytest.raises(ValueError, match="nonnegative"):
        th.select_minimum_gibbs_root(eos, -1, 0)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (th.ActivityModel.ideal(), (0, 0)),
        (th.ActivityModel.margules_two_suffix(3), (F(4, 3), F(1, 3))),
        (th.ActivityModel.margules_three_suffix(2, 3), (F(32, 27), F(5, 27))),
        (th.ActivityModel.van_laar(2, 3), (F(9, 8), F(3, 16))),
    ],
)
def test_binary_closed_form_activities_and_gibbs_duhem(model, expected):
    x, y = symbols("x y")
    excess = model.excess_gibbs_over_rt([x, y])
    coefficients = th.ln_activity_coefficients(excess, [x, y])
    assert th.verify_gibbs_duhem(coefficients, ["x", "y"])
    for value, exact in zip(coefficients, expected, strict=True):
        assert_tightly_encloses_zero(value.subs({x: F(1, 3), y: F(2, 3)}) - exact)
    assert model._repr_latex_().startswith("$")


@pytest.mark.parametrize(
    ("model", "composition", "expected"),
    [
        (
            th.ActivityModel.wilson([[1, 4, 1], [1, 1, 1], [2, 1, 1]]),
            [F(1, 3)] * 3,
            -F(1, 3) * (log(2) + log(F(4, 3))),
        ),
        (
            th.ActivityModel.nrtl([[0, 2], [3, 0]], [[0, 0], [1, 0]]),
            [F(1, 3), F(2, 3)],
            2 * exp(-3) / (1 + 2 * exp(-3)) + F(4, 9),
        ),
        (
            th.ActivityModel.uniquac([1, 2], [2, 1], [[1, 4], [2, 1]], 10),
            [F(1, 3), F(2, 3)],
            F(1, 3) * log(F(3, 5))
            + F(2, 3) * log(F(6, 5))
            + F(10, 3) * (log(F(5, 2)) + log(F(5, 8)))
            - F(2, 3) * (log(F(3, 2)) + log(F(5, 2))),
        ),
    ],
)
def test_local_composition_models_and_gibbs_duhem(model, composition, expected):
    ambient = symbols("x", "y", "z")[: len(composition)]
    excess = model.excess_gibbs_over_rt(ambient)
    coefficients = th.ln_activity_coefficients(excess, ambient)
    assert len(coefficients) == len(ambient)
    assert th.verify_gibbs_duhem(coefficients, ambient)
    assert_tightly_encloses_zero(model.excess_gibbs_over_rt(composition) - expected)
    assert r"\begin{bmatrix}" in model._repr_latex_()


def test_activity_invalid_inputs_are_not_certificates():
    x, y = symbols("x y")
    assert not th.verify_gibbs_duhem([x, 0], [x, y])
    with pytest.raises(ValueError, match="expected 2"):
        th.verify_gibbs_duhem([0], [x, y])
    with pytest.raises(ValueError, match="is repeated"):
        th.ln_activity_coefficients(x, [x, x])
    with pytest.raises(ValueError, match="two components"):
        th.ActivityModel.van_laar(1, 2).excess_gibbs_over_rt([1])
    with pytest.raises(ValueError, match="parameter lambda"):
        th.ActivityModel.wilson([[1]]).excess_gibbs_over_rt([x, y])


def test_binary_tpd_stability_and_instability():
    x = S("x")
    regular = x * (1 - x)
    stable = th.certify_binary_tpd(2 * regular, x, F(1, 2))
    assert stable.is_stable and stable.certified_cells == 1
    assert stable.composition is None and stable.tpd is None
    assert "Stable on the closed simplex" in stable._repr_html_()

    dilute = th.certify_binary_tpd(3 * regular, x, F(1, 40))
    assert dilute.is_stable and dilute.certified_cells is not None and dilute.certified_cells > 1
    unstable = th.certify_binary_tpd(3 * regular, x, F(1, 2))
    assert not unstable.is_stable and unstable.certified_cells is None
    assert unstable.composition is not None and unstable.tpd is not None
    w, v = unstable.composition
    assert w != F(1, 2) and w + v == 1
    assert unstable.tpd.upper < 0
    assert "strict negative witness" in unstable._repr_html_()

    with pytest.raises(ValueError, match="within the limits"):
        th.certify_binary_tpd(3 * regular, x, F(1, 2), limits=th.TpdLimits(max_cells=1))
    with pytest.raises(ValueError, match="positive normalized composition"):
        th.certify_binary_tpd(regular, x, 0)


def test_ternary_tpd_certificate_and_witness():
    x, y = symbols("x y")
    reference = [F(1, 3)] * 3
    stable = th.certify_tangent_plane_distance(0, [x, y], reference)
    assert stable.is_stable and stable.certified_cells == 1

    excess = -10 * (x + y - F(2, 3)) ** 2
    unstable = th.certify_tangent_plane_distance(excess, [x, y], reference)
    assert not unstable.is_stable
    assert unstable.composition is not None and unstable.tpd is not None
    w = unstable.composition
    assert len(w) == 3 and sum(w) == 1 and all(fraction >= 0 for fraction in w)
    entropy = sum(fraction * log(3 * fraction) for fraction in w if fraction > 0)
    expected = entropy - 10 * (w[0] + w[1] - F(2, 3)) ** 2
    assert unstable.tpd.upper < 0
    assert unstable.tpd.intersect(evaluate_ball(expected)) is not None
    with pytest.raises(ValueError, match="component limit"):
        th.certify_tangent_plane_distance(0, [x, y], reference, limits=th.TpdLimits(max_components=2))
    with pytest.raises(ValueError, match="distinct coordinates"):
        th.certify_tangent_plane_distance(0, [x, x], reference)


def test_binary_solid_liquid_exact_equations():
    x = S("x")
    component = th.FusionProperties(500, 900)
    fusion = (component, component)
    f = x * (1 - x)
    equations = th.binary_solid_liquid_equilibrium(fusion, x, 400, f)
    assert component.melting_temperature == 500
    assert component.fusion_enthalpy_over_r == 900
    for activity in equations.log_activities:
        assert_tightly_encloses_zero(activity.subs(x, F(1, 2)) + log(2) - F(1, 4))
    for residual in equations.residuals:
        assert_tightly_encloses_zero(residual.subs(x, F(1, 2)) + log(2) - F(7, 10))
    assert "gathered" in equations._repr_latex_()
    assert r"\Delta" in component._repr_latex_()
    with pytest.raises(ValueError, match="independent of the composition"):
        th.binary_solid_liquid_equilibrium(fusion, x, 400 + x, f)
    with pytest.raises(ValueError, match="positive rationals"):
        th.FusionProperties(500, 0)


@pytest.mark.parametrize("interaction", [0, 1])
def test_binary_eutectic_certificate(interaction):
    x = S("x")
    component = th.FusionProperties(500, 1200)
    isolator = bracket(49, 51)
    result = th.certify_binary_eutectic((component, component), x, interaction * x * (1 - x), isolator)
    exact_temperature = 1 / (F(1, 500) + (log(2) - F(interaction, 4)) / 1200)
    assert result.isolator == isolator
    assert result.mole_fraction.contains(F(1, 2))
    assert result.temperature.intersect(evaluate_ball(exact_temperature)) is not None
    assert 0 < result.temperature.lower < result.temperature.upper < 500
    assert result.temperature.width < F(1, 10**6)
    left, right = result.endpoint_residuals
    assert left.upper < 0 < right.lower
    assert result.residual_derivative.lower > 0
    assert result.liquid_curvature_lower_bound == 4 - 2 * interaction
    assert "Binary eutectic" in result._repr_html_()


def test_binary_eutectic_requires_physical_crossing_and_stable_liquid():
    x = S("x")
    component = th.FusionProperties(500, 1200)
    fusion = (component, component)
    with pytest.raises(ValueError, match="distinct endpoints"):
        th.certify_binary_eutectic(fusion, x, 0, bracket(50, 50))
    with pytest.raises(ValueError, match="saturation crossing"):
        th.certify_binary_eutectic(fusion, x, 0, bracket(1, 2, 10))
    with pytest.raises(ValueError, match="unbound excess Gibbs parameter"):
        th.certify_binary_eutectic(fusion, x, "T", bracket(49, 51))
    with pytest.raises(ValueError, match="strict liquid convexity"):
        th.certify_binary_eutectic(fusion, x, 3 * x * (1 - x), bracket(65, 80, 1000))


@pytest.mark.parametrize(
    ("endmember", "numerator"), [(th.BinaryEndmember.First, 3), (th.BinaryEndmember.Second, 1)]
)
def test_cocrystal_eutectic_certificate(endmember, numerator):
    x = S("x")
    component = th.FusionProperties(400, 1200)
    intercept = 3 + log(F(1, 4)) + F(9, 16)
    cocrystal = th.CocrystalProperties((1, 1), intercept, 1200)
    excess = x * (1 - x)
    exact_x = F(numerator, 4)
    isolator = bracket(10 * numerator - 1, 10 * numerator + 1, 40)
    result = th.certify_cocrystal_eutectic((component, component), cocrystal, endmember, x, excess, isolator)
    assert result.endmember == endmember
    assert result.mole_fraction.contains(exact_x)
    assert 0 < result.temperature.lower <= result.temperature.upper < 400
    assert result.other_solid_residual.upper < 0
    assert result.oriented_derivative.lower > 0
    left, right = result.endpoint_residuals
    assert left.upper < 0 < right.lower
    assert result.liquid_curvature_lower_bound > 0
    assert cocrystal.stoichiometry == (1, 1)
    assert cocrystal.log_k_intercept == intercept
    assert cocrystal.dissolution_enthalpy_over_r == 1200
    assert "K_" in cocrystal._repr_latex_()
    assert "x_1" in endmember._repr_latex_()
    assert "undersaturated" in result._repr_html_()

    exact_temperature = 1200 / (3 - log(F(3, 4)) - F(1, 16))
    assert result.temperature.intersect(evaluate_ball(exact_temperature)) is not None
    residual = th.cocrystal_saturation_residual(cocrystal, x, exact_temperature, excess)
    assert_tightly_encloses_zero(residual.subs(x, exact_x))


def test_cocrystal_rejects_bad_properties_and_wrong_stoichiometric_side():
    x = S("x")
    with pytest.raises(ValueError, match="stoichiometric counts"):
        th.CocrystalProperties((0, 1), 0, 1)
    with pytest.raises(ValueError, match="intercept closed"):
        th.CocrystalProperties((1, 1), x, 1)
    cocrystal = th.CocrystalProperties((1, 1), 0, 1)
    component = th.FusionProperties(400, 1200)
    with pytest.raises(ValueError, match="strictly between the cocrystal and endmember"):
        th.certify_cocrystal_eutectic(
            (component, component), cocrystal, th.BinaryEndmember.First, x, 0, bracket(20, 30)
        )
