"""Physical examples for the native dimensional-analysis API."""

from fractions import Fraction

import pytest
from symrs import Eq, pi, sin, sqrt, symbols, units
from symrs.units import LENGTH, MASS, SPEED, TEMPERATURE, TIME, VISCOSITY


def test_si_dimension_constants() -> None:
    assert units.Dimension.dimensionless() == units.DIMENSIONLESS
    assert units.Dimension.base(units.BaseDimension.Length) == units.LENGTH
    assert units.Dimension.base(units.BaseDimension.Mass) == units.MASS
    assert units.Dimension.base(units.BaseDimension.Time) == units.TIME
    assert units.Dimension.base(units.BaseDimension.ElectricCurrent) == units.CURRENT
    assert units.Dimension.base(units.BaseDimension.Temperature) == units.TEMPERATURE
    assert units.Dimension.base(units.BaseDimension.AmountOfSubstance) == units.AMOUNT
    assert units.Dimension.base(units.BaseDimension.LuminousIntensity) == units.LUMINOUS_INTENSITY
    assert units.AREA == LENGTH**2
    assert units.VOLUME == LENGTH**3
    assert SPEED == LENGTH / TIME
    assert units.ACCELERATION == SPEED / TIME
    assert units.FORCE == MASS * units.ACCELERATION
    assert units.ENERGY == units.FORCE * LENGTH
    assert units.POWER == units.ENERGY / TIME
    assert units.PRESSURE == units.FORCE / units.AREA
    assert units.FREQUENCY == TIME**-1
    assert VISCOSITY == units.PRESSURE * TIME
    with pytest.raises(AttributeError):
        LENGTH.exponents = [0] * 7  # ty: ignore[invalid-assignment]


def test_exact_si_and_named_dimensions() -> None:
    half = Fraction(1, 2)
    root = units.Dimension([half, 0, 0, 0, 0, 0, 0])
    assert root == LENGTH**half
    assert root.exponents == [half, 0, 0, 0, 0, 0, 0]
    photons = units.Dimension.custom("photon")
    assert (root / photons**2).custom_exponents == {"photon": -2}
    assert root**2 == LENGTH
    assert r"\frac" in root._repr_latex_()
    assert r"\mathrm{m}" in units.BaseDimension.Length._repr_latex_()


def test_quantity_conversion_and_arithmetic() -> None:
    metre = units.Unit("m", LENGTH)
    cm = units.Unit("cm", LENGTH, 1, 100)
    distance = units.Quantity.from_unit(150, cm)
    duration = units.Quantity.from_si(3, TIME)
    assert cm.scale == Fraction(1, 100)
    assert distance.in_unit(metre) == Fraction(3, 2)
    assert (distance + units.Quantity(1, metre)).in_unit(cm) == 250
    assert (distance / duration).dimension == SPEED
    assert (distance / duration).si_value == Fraction(1, 2)
    assert (distance**2).dimension == LENGTH**2
    assert "cm" in cm._repr_latex_()
    assert r"\mathrm{m}" in distance._repr_latex_()
    with pytest.raises(ValueError, match="incompatible dimensions"):
        distance.in_unit(units.Unit("s", TIME))
    with pytest.raises(ValueError, match="incompatible dimensions"):
        distance.sin()
    degree = units.Unit.from_expr("deg", units.DIMENSIONLESS, pi / 180)
    assert units.Quantity(90, degree).si_value == pi / 2
    with pytest.raises(ValueError, match="positive"):
        units.Unit("bad", LENGTH, 0)


def test_infer_dimension_and_unify_free_parameters() -> None:
    x, t, a, b = symbols("x t a b")
    env = units.DimensionEnv({"x": LENGTH})
    env.insert("t", TIME)
    assert units.infer_dimension(x / t, env).resolved() == SPEED
    result = units.check_equation(a * t**2 + sqrt(b), x, env)
    assert result.resolved() == LENGTH
    assert result.inferred["a"].resolved() == LENGTH / TIME**2
    assert result.inferred["b"].resolved() == LENGTH**2
    assert env.get("a") is None
    assert "Dimension inference" in result._repr_html_()
    env.insert_unknown("a", "u")
    env.insert_unknown("b", "u")
    free = units.infer_dimension(a + b, env)
    assert free.dimension.constant == units.DIMENSIONLESS
    assert free.dimension.parameters == {"u": 1}
    assert free.dimension.resolved() is None
    assert "u" in free.dimension._repr_latex_()
    with pytest.raises(ValueError, match="not uniquely determined"):
        free.resolved()
    env.insert("<name>", TIME)
    assert "&lt;name&gt;" in env._repr_html_()


def test_dimension_mismatch_identifies_the_invalid_operand() -> None:
    x, t = symbols("x t")
    env = units.DimensionEnv({"x": LENGTH, "t": TIME})
    with pytest.raises(units.DimensionMismatch, match="dimension mismatch") as error:
        units.infer_dimension(sin(x * t), env)
    assert error.value.expression == x * t
    assert error.value.expected.resolved() == units.DIMENSIONLESS
    assert error.value.actual.resolved() == LENGTH * TIME
    assert "expected" in error.value._repr_html_()
    with pytest.raises(units.DimensionMismatch):
        units.check_equation(x, t, env)


@pytest.mark.parametrize(
    ("names", "dimensions", "powers"),
    [
        ("rho v L mu", [MASS / LENGTH**3, SPEED, LENGTH, VISCOSITY], [1, 1, 1, -1]),
        ("v c", [SPEED, SPEED], [1, -1]),
        (
            "mu cp k",
            [VISCOSITY, SPEED**2 / TEMPERATURE, MASS * LENGTH / (TIME**3 * TEMPERATURE)],
            [1, 1, -1],
        ),
    ],
    ids=["Reynolds", "Mach", "Prandtl"],
)
def test_buckingham_recovers_similarity_groups(
    names: str, dimensions: list[units.Dimension], powers: list[int]
) -> None:
    variables = symbols(names)
    (group,) = units.buckingham_pi(list(zip(variables, dimensions)))
    assert group.exponents == powers
    expected = variables[0] ** powers[0]
    for variable, power in zip(variables[1:], powers[1:]):
        expected *= variable**power
    assert group.expression.without_conditions() == expected.without_conditions()
    env = units.DimensionEnv(dict(zip(names.split(), dimensions)))
    assert units.infer_dimension(group.expression, env).resolved() == units.DIMENSIONLESS
    assert group._repr_latex_().startswith("$")


def test_dimensionless_residuals_preserve_nonzero_guards() -> None:
    x, t, length, duration, y, s = symbols("x t X tau y s")
    env = units.DimensionEnv({"x": LENGTH, "X": LENGTH, "t": TIME, "tau": TIME})
    scales = [
        units.CharacteristicScale("x", "y", length),
        units.CharacteristicScale("t", "s", duration),
    ]
    assert "y" in scales[0]._repr_latex_()
    normalized = units.nondimensionalize(x, scales, env, length)
    assert normalized.without_conditions() == y
    assert normalized.conditions
    equation = units.nondimensionalize(Eq(x, length), scales, env, length)
    assert equation.without_conditions().equals(y - 1)
    system = units.nondimensionalize([(Eq(x), length), (t, duration)], scales, env)
    assert [row.without_conditions() for row in system] == [y, s]
    with pytest.raises(units.DimensionMismatch):
        units.nondimensionalize(x, scales, env, duration)


def test_system_scaling_shares_dimension_constraints() -> None:
    x, length, duration, y = symbols("x X tau y")
    env = units.DimensionEnv({"X": LENGTH, "tau": TIME})
    scales = [units.CharacteristicScale("x", "y", length)]
    rows = units.nondimensionalize([Eq(x), 2 * x], scales, env, residual_scale=length)
    assert [row.without_conditions() for row in rows] == [y, 2 * y]
    with pytest.raises(units.DimensionMismatch):
        units.nondimensionalize([("z", length), ("z", duration)], [], env)
    with pytest.raises(TypeError, match="residual_scale"):
        units.nondimensionalize(x, scales, env)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="residual_scale"):
        units.nondimensionalize([Eq(x)], scales, env)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="per-row"):
        units.nondimensionalize([(x, length)], scales, env, length)  # ty: ignore[no-matching-overload]


def test_codata_central_values_and_uncertainty() -> None:
    c = units.codata("c")
    assert c is not None and c.dimension == SPEED and c.si_value == 299792458
    dc = units.codata("c", uncertainty=True)
    assert dc is not None and dc.dimension == SPEED and dc.si_value == 0
    dg = units.codata("G", uncertainty=True)
    assert dg is not None and dg.si_value != 0
    assert units.codata("not_a_constant") is None
    assert units.codata("not_a_constant", uncertainty=True) is None
    with pytest.raises(TypeError):
        units.codata("c", True)  # ty: ignore[too-many-positional-arguments]


def test_restore_schwarzschild_radius_and_hawking_temperature() -> None:
    mass, gravity, c, hbar, boltzmann = symbols("M G c hbar k_B")
    constants = ["hbar", "c", "G", "k_B"]
    env = units.DimensionEnv({"M": MASS})
    radius = units.restore_natural_units(2 * mass, LENGTH, env, constants)
    temperature = units.restore_natural_units(1 / (8 * pi * mass), TEMPERATURE, env, constants)
    assert radius.without_conditions().equals((2 * gravity * mass / c**2).without_conditions())
    expected = hbar * c**3 / (8 * pi * gravity * boltzmann * mass)
    assert temperature.without_conditions().equals(expected.without_conditions())
    for name in constants:
        value = units.codata(name)
        assert value is not None
        env.insert(name, value.dimension)
    assert units.infer_dimension(radius, env).resolved() == LENGTH
    assert units.infer_dimension(temperature, env).resolved() == TEMPERATURE
