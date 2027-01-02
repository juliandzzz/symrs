"""Python bridge: certified integration, exact matrix algebra, roots, simplification, limits."""

from __future__ import annotations

import math

import pytest
import symrs

sympy = pytest.importorskip("sympy")

x = symrs.S("x")
y = symrs.S("y")
real_x = symrs.Symbol("xr", real=True)


def assert_sympy_zero(expression) -> None:
    """Assert that a SymPy expression is identically zero for generic symbols."""
    candidates = [expression]
    if expression.has(sympy.tan, sympy.sec, sympy.cot, sympy.csc):
        candidates.extend(
            [expression.rewrite(sympy.sin), expression.rewrite(sympy.cos)]
        )
    if expression.has(sympy.sinh, sympy.cosh, sympy.tanh):
        candidates.append(expression.rewrite(sympy.exp))
    for candidate in candidates:
        simplified = sympy.simplify(
            sympy.trigsimp(sympy.radsimp(sympy.expand(candidate)))
        )
        if simplified == 0 or sympy.fu(candidate) == 0:
            return
    raise AssertionError(expression)


def _unwrap_sympy_guards(expr):
    return expr.args[0].expr if isinstance(expr, sympy.Piecewise) else expr


def assert_equivalent(actual, reference) -> None:
    if isinstance(reference, symrs.Expr):
        expected = _unwrap_sympy_guards(symrs.to_sympy(reference))
    else:
        expected = sympy.sympify(reference)
    assert_sympy_zero(_unwrap_sympy_guards(symrs.to_sympy(actual)) - expected)


def _formal_log_abs(expression):
    return expression.replace(
        lambda node: (
            node.func is sympy.log
            and len(node.args) == 1
            and node.args[0].func is sympy.Abs
        ),
        lambda node: sympy.log(node.args[0].args[0]),
    )


def assert_primitive(integrand, primitive) -> None:
    replacements = {sympy.Symbol("x"): sympy.Symbol("x", real=True)}
    sx = sympy.Symbol("x", real=True)
    primitive = _formal_log_abs(_unwrap_sympy_guards(symrs.to_sympy(primitive)).xreplace(replacements))
    expected = _formal_log_abs(_unwrap_sympy_guards(symrs.to_sympy(integrand)).xreplace(replacements))
    assert_sympy_zero(sympy.diff(primitive, sx) - expected)


def assert_matrix_equal(actual, expected) -> None:
    converted = actual.to_sympy()
    assert converted.shape == expected.shape
    for value, reference in zip(converted, expected):
        assert_sympy_zero(value - reference)


# --------------------------------------------------------------------------
# Certified integration
# --------------------------------------------------------------------------

INTEGRATION_CASES = [
    ("algebraic-affine-reciprocal", "1/(5-2*x)"),
    ("algebraic-affine-cube", "(5-2*x)^(-3)"),
    ("algebraic-power-times-square", "x^3*(5-2*x)^2"),
    ("rational-three-poles", "1/(x^3-x)"),
    ("rational-two-quadratics", "1/(x^4+5*x^2+4)"),
    ("exponential", "exp(x)"),
    ("exponential-polynomial", "x^4*exp(2*x-1)"),
    ("exponential-sine", "exp(2*x-1)*sin(3-x)"),
    ("logarithm", "log(x)"),
    ("logarithm-monomial", "x^2*log(x)"),
    ("logarithm-affine", "log(5+x)"),
    ("trig-sine-affine", "sin(2*x+1)"),
    ("trig-sine-odd-power", "sin(2*x+1)^5"),
    ("trig-secant-squared", "sec(2*x+1)^2"),
    ("hyperbolic-sine", "sinh(x)"),
    ("hyperbolic-cosine-affine", "cosh(-2*x+1)"),
    ("hyperbolic-tangent-affine", "tanh(-2*x+1)"),
    ("inverse-tangent", "ArcTan(x)"),
    ("inverse-hyperbolic-sine", "ArcSinh(x)"),
    ("inverse-circular-sine", "ArcSin(1/4 + x/8)"),
]


@pytest.mark.parametrize(
    "name,source", INTEGRATION_CASES, ids=[case[0] for case in INTEGRATION_CASES]
)
def test_certified_integration_covers_elementary_families(name, source) -> None:
    integrand = symrs.E(source)
    decision = symrs.risch(integrand, x, special=True)
    assert decision.status == "elementary", (name, decision.unsupported_reason)
    assert isinstance(decision.antiderivative, symrs.Expr)
    assert_primitive(integrand, decision.antiderivative)


def test_derivation_matches_the_certified_primitive() -> None:
    integrand = symrs.E("2 + x")
    primitive, overview, steps = integrand.integrate_with_steps(x)
    assert steps and steps == overview.steps
    assert primitive == symrs.integrate(integrand, x)
    assert_primitive(integrand, primitive)


def test_special_primitive_does_not_invalidate_elementary_obstruction() -> None:
    integrand = symrs.exp(x**2)
    decision = symrs.risch(integrand, x)
    assert decision.status == "non_elementary"
    assert decision.certificate is not None and decision.certificate.verify()
    extended = symrs.risch(integrand, x, special=True)
    assert extended.status == "special"
    assert extended.antiderivative is not None
    assert symrs.integrate(integrand, x) == extended.antiderivative
    assert symrs.diff(extended.antiderivative, x).equals(integrand)


def test_unsupported_is_not_a_proof_of_non_elementarity() -> None:
    unknown = symrs.risch(symrs.E("f(x)"), x, special=True)
    assert unknown.status == "unsupported"
    assert unknown.unsupported_reason and unknown.certificate is None
    assert unknown.antiderivative is None
    obstruction = symrs.risch(symrs.exp(x**3 + x), x, special=True)
    assert obstruction.status == "non_elementary"
    assert obstruction.antiderivative is None
    assert obstruction.certificate is not None and obstruction.certificate.verify()


def test_batch_integrate_preserves_order_and_matches_sympy_derivatives() -> None:
    integrands = [symrs.E(f"x^{power}") for power in range(40)]
    results = symrs.batch_integrate(integrands, x)
    assert len(results) == len(integrands)
    for integrand, result in zip(integrands, results):
        assert result.status == "elementary"
        assert isinstance(result.antiderivative, symrs.Expr)
        assert_primitive(integrand, result.antiderivative)
    repeated = symrs.batch_integrate(iter(integrands), x)
    assert [r.antiderivative for r in repeated] == [r.antiderivative for r in results]
    assert symrs.batch_integrate([], x) == []


# --------------------------------------------------------------------------
# Exact matrices
# --------------------------------------------------------------------------


def test_matrix_rref_rank_and_nullspace_match_sympy() -> None:
    matrix = symrs.Matrix([[1, 2, 3], [2, 4, 6], [1, 1, 1]])
    reference = sympy.Matrix([[1, 2, 3], [2, 4, 6], [1, 1, 1]])

    reduced, pivots = matrix.rref()
    assert isinstance(reduced, symrs.Matrix)
    assert isinstance(pivots, tuple)
    expected_reduced, expected_pivots = reference.rref()
    assert pivots == tuple(expected_pivots)
    assert_matrix_equal(reduced, expected_reduced)

    assert matrix.rank() == reference.rank() == 2
    basis = matrix.nullspace()
    assert len(basis) == len(reference.nullspace()) == 1
    for vector in basis:
        assert vector.shape == (3, 1)
        residual = reference * vector.to_sympy()
        for value in residual:
            assert_sympy_zero(value)


def test_matrix_symbolic_rref_rank_and_nullspace() -> None:
    sx = symrs.to_sympy(x)
    matrix = symrs.Matrix([[x, 1], [0, 0]])
    reference = sympy.Matrix([[sx, 1], [0, 0]])

    reduced, pivots = matrix.rref()
    expected_reduced, expected_pivots = reference.rref()
    assert pivots == tuple(expected_pivots) == (0,)
    assert_matrix_equal(reduced, expected_reduced)
    assert matrix.rank() == reference.rank() == 1

    basis = matrix.nullspace()
    assert len(basis) == 1
    residual = reference * basis[0].to_sympy()
    for value in residual:
        assert_sympy_zero(value)

    full_rank = symrs.Matrix([[1, x], [0, x + 1]])
    assert full_rank.rank() == sympy.Matrix([[1, sx], [0, sx + 1]]).rank() == 2


def test_matrix_inverse_adjugate_and_singular_errors() -> None:
    matrix = symrs.Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
    reference = sympy.Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
    assert reference.det() == 1

    assert_matrix_equal(matrix.inverse(), reference.inv())
    assert_matrix_equal(matrix.adjugate(), reference.adjugate())
    assert_matrix_equal(matrix.inverse() @ matrix, sympy.eye(3))

    sx = symrs.to_sympy(x)
    symbolic = symrs.Matrix([[x, 1], [x + 1, 1]])
    symbolic_reference = sympy.Matrix([[sx, 1], [sx + 1, 1]])
    assert symbolic_reference.det() == -1
    assert_matrix_equal(symbolic.inverse(), symbolic_reference.inv())
    assert_matrix_equal(symbolic.adjugate(), symbolic_reference.adjugate())

    with pytest.raises(ValueError):
        symrs.Matrix([[1, 2], [2, 4]]).inverse()
    with pytest.raises(ValueError):
        symrs.Matrix([[1, 2]]).inverse()


def test_matrix_solve_consistent_singular_and_inconsistent() -> None:
    coefficients = symrs.Matrix([[1, 0], [1, 1], [0, 1]])
    known = symrs.Matrix([[2, 3], [-1, 5]])
    right_hand_side = coefficients @ known

    solution = coefficients.solve(right_hand_side)
    assert_matrix_equal(solution, sympy.Matrix([[2, 3], [-1, 5]]))

    with pytest.raises(ValueError):
        coefficients.solve(symrs.Matrix([[1], [2], [4]]))
    with pytest.raises(ValueError):
        coefficients.solve(symrs.Matrix([[1], [2]]))
    with pytest.raises(ValueError):
        symrs.Matrix([[1, 2], [2, 4]]).solve(symrs.Matrix([[1], [2]]))


def test_matrix_eigenvalues_match_sympy() -> None:
    matrix = symrs.Matrix([[1, 4, 2], [0, 2, 3], [0, 0, 1]])
    reference = sympy.Matrix([[1, 4, 2], [0, 2, 3], [0, 0, 1]])

    actual = {
        sympy.simplify(symrs.to_sympy(root)): multiplicity
        for root, multiplicity in matrix.eigenvalues().items()
    }
    assert actual == reference.eigenvals()
    assert sum(actual.values()) == 3

    sx = symrs.to_sympy(x)
    symbolic = symrs.Matrix([[x, 0], [0, x + 1]])
    symbolic_reference = sympy.Matrix([[sx, 0], [0, sx + 1]])
    symbolic_values = {
        sympy.simplify(symrs.to_sympy(root)): multiplicity
        for root, multiplicity in symbolic.eigenvalues().items()
    }
    assert symbolic_values == symbolic_reference.eigenvals()

    with pytest.raises(ValueError):
        symrs.Matrix([[x]]).eigenvalues(x)


def test_matrix_empty_and_zero_rref() -> None:
    empty = symrs.Matrix.zeros(0, 3)
    reduced, pivots = empty.rref()
    assert reduced.shape == (0, 3)
    assert pivots == ()
    assert empty.rank() == 0

    zeros = symrs.Matrix.zeros(2, 3).rref()
    assert_matrix_equal(zeros[0], sympy.zeros(2, 3))
    assert zeros[1] == ()


# --------------------------------------------------------------------------
# Radical roots
# --------------------------------------------------------------------------


def radical_map(result) -> dict:
    assert result is not None
    values = {}
    for root, multiplicity in result:
        values[sympy.simplify(symrs.to_sympy(root))] = multiplicity
    return values


def test_radical_roots_degree_one_and_two() -> None:
    assert symrs.radical_roots([2, -3]) == [(symrs.rational(2, 3), 1)]
    assert symrs.radical_roots([8, -8, 2]) == [(symrs.integer(2), 2)]

    roots = radical_map(symrs.radical_roots(symrs.E("x^2 - 3"), x))
    assert roots == {sympy.sqrt(3): 1, -sympy.sqrt(3): 1}

    assert symrs.radical_roots(real_x**2 - 1, real_x) is not None
    parameterized = symrs.radical_roots(x - real_x, x)
    assert parameterized == [(real_x, 1)]


def test_radical_roots_cubic_including_real_negative_cube_root() -> None:
    result = symrs.radical_roots([2, 0, 0, 1])
    assert result is not None
    assert len(result) == 3
    assert all(multiplicity == 1 for _, multiplicity in result)

    real_values = []
    for root, _ in result:
        value = sympy.N(symrs.to_sympy(root), 40)
        assert abs(complex(sympy.N(value**3 + 2, 40))) < 1e-25
        if abs(float(sympy.im(value))) < 1e-20:
            real_values.append(symrs.to_sympy(root))
    assert len(real_values) == 1
    assert_sympy_zero(real_values[0] + sympy.cbrt(2))

    casus = symrs.radical_roots([1, -3, 0, 1])
    assert casus is not None and len(casus) == 3
    for root, multiplicity in casus:
        assert multiplicity == 1
        value = sympy.N(symrs.to_sympy(root), 40)
        assert abs(float(sympy.im(value))) < 1e-20
        residual = sympy.N(value**3 - 3 * value + 1, 40)
        assert abs(complex(residual)) < 1e-25


def test_radical_roots_quartic_multiplicities() -> None:
    roots = radical_map(symrs.radical_roots([4, 0, -4, 0, 1]))
    assert roots == {sympy.sqrt(2): 2, -sympy.sqrt(2): 2}

    expression_roots = radical_map(symrs.radical_roots(symrs.E("x^4 - 4"), x))
    assert expression_roots == {
        sympy.sqrt(2): 1,
        -sympy.sqrt(2): 1,
        sympy.I * sympy.sqrt(2): 1,
        -sympy.I * sympy.sqrt(2): 1,
    }


def test_radical_roots_reject_unsupported_shapes() -> None:
    assert symrs.radical_roots([1, 0, 0, 0, 0, 1]) is None
    assert symrs.radical_roots(symrs.E("x^5 + 1"), x) is None
    assert symrs.radical_roots([5]) is None
    assert symrs.radical_roots([0, 0, 0]) is None

    with pytest.raises(TypeError):
        symrs.radical_roots(symrs.E("x^2 - 3"))
    with pytest.raises(ValueError):
        symrs.radical_roots(symrs.E("sin(x)"), x)


# --------------------------------------------------------------------------
# Scalar simplification and complex projections
# --------------------------------------------------------------------------


def test_trigsimp_reduces_trigonometric_and_hyperbolic_forms() -> None:
    cases = [
        ("sin(x)^2 + cos(x)^2", 1),
        ("cosh(x)^2 - sinh(x)^2", 1),
        ("2*sin(x)*cos(x)", "sin(2*x)"),
        ("cos(x)^2 - sin(x)^2", "cos(2*x)"),
        ("1 + tan(x)^2", "sec(x)**2"),
    ]
    for source, expected in cases:
        assert_equivalent(symrs.trigsimp(symrs.E(source)), expected)


def test_radsimp_and_sqrtdenest() -> None:
    rad_sum = symrs.radsimp(symrs.E("1/(sqrt(2) + sqrt(3))"))
    assert_equivalent(rad_sum, "sqrt(3) - sqrt(2)")
    assert rad_sum.conditions == []
    assert_equivalent(symrs.radsimp(symrs.E("1/sqrt(3)")), "sqrt(3)/3")
    rad_sq = symrs.radsimp(symrs.E("1/(1 + sqrt(2))^2"))
    assert_equivalent(rad_sq, "(sqrt(2) - 1)**2")
    assert rad_sq.conditions == []
    denest_plus = symrs.sqrtdenest(symrs.E("sqrt(3 + 2*sqrt(2))"))
    assert_equivalent(denest_plus, "1 + sqrt(2)")
    assert denest_plus.conditions == []
    denest_minus = symrs.sqrtdenest(symrs.E("sqrt(3 - 2*sqrt(2))"))
    assert_equivalent(denest_minus, "sqrt(2) - 1")
    assert denest_minus.conditions == []
    assert symrs.trigsimp(1 / (symrs.sin(x) ** 2 + symrs.cos(x) ** 2)).conditions == []
    assert symrs.cancel((symrs.sqrt(2) + 1) / (symrs.sqrt(2) + 1)).conditions == []


def test_logcombine_uses_positive_assumptions() -> None:
    facts = symrs.Assumptions()
    facts.positive(x)
    facts.positive(y)

    combined = symrs.logcombine(symrs.log(x) + symrs.log(y), assumptions=facts)
    assert_equivalent(combined, symrs.log(x * y))

    weighted = symrs.logcombine(2 * symrs.log(x), assumptions=facts)
    assert_equivalent(weighted, symrs.log(x**2))

    quotient = symrs.logcombine(symrs.log(x) - symrs.log(y), assumptions=facts)
    assert_equivalent(quotient, symrs.log(x / y))


def test_full_simplification_cancels_rationals_and_projects_complex_forms() -> None:
    assert_equivalent(symrs.simplify(symrs.E("(x^2 - 1)/(x - 1)"), full=True), "x + 1")
    assert_equivalent(
        symrs.simplify(symrs.E("1/(sqrt(2) + sqrt(3))"), full=True), "sqrt(3) - sqrt(2)"
    )

    facts = symrs.Assumptions()
    facts.positive(real_x)
    sx = symrs.to_sympy(real_x)
    result = symrs.simplify(symrs.exp(symrs.I * real_x), assumptions=facts, full=True)
    assert_sympy_zero(
        symrs.to_sympy(result) - (sympy.cos(sx) + sympy.I * sympy.sin(sx))
    )


def test_complex_expand_and_projections_with_real_symbols_and_facts() -> None:
    assert_equivalent(
        symrs.complex_expand((1 + 2 * symrs.I) * (3 - 4 * symrs.I)), 11 + 2 * sympy.I
    )
    sx = symrs.to_sympy(real_x)
    assert_equivalent(
        symrs.complex_expand((1 + symrs.I * real_x) ** 2),
        1 - sx**2 + 2 * sympy.I * sx,
    )

    assert symrs.re(2 + 3 * symrs.I) == 2
    assert symrs.im(2 + 3 * symrs.I) == 3
    assert symrs.conjugate(2 + 3 * symrs.I) == 2 - 3 * symrs.I

    assert symrs.re(real_x) == real_x
    assert symrs.im(real_x) == 0
    assert symrs.conjugate(real_x) == real_x

    facts = symrs.Assumptions()
    facts.positive(real_x)
    assert symrs.re(real_x, assumptions=facts) == real_x
    assert symrs.im(real_x, assumptions=facts) == 0
    assert symrs.conjugate(real_x, assumptions=facts) == real_x

    equality = symrs.Assumptions()
    equality.equal(y, symrs.re(y))
    assert symrs.re(y, assumptions=equality) == y
    assert symrs.im(y, assumptions=equality) == 0

    assert symrs.conjugate(symrs.conjugate(y)) == y
    assert_equivalent(symrs.re(symrs.I * y), -symrs.im(y))
    assert_equivalent(symrs.im(symrs.I * y), symrs.re(y))


def test_complex_expand_euler_form_with_assumptions() -> None:
    facts = symrs.Assumptions()
    facts.positive(real_x)
    sx = symrs.to_sympy(real_x)

    expanded = symrs.complex_expand(symrs.exp(symrs.I * real_x), assumptions=facts)
    assert_sympy_zero(
        symrs.to_sympy(expanded) - (sympy.cos(sx) + sympy.I * sympy.sin(sx))
    )

    real_part = symrs.re(symrs.exp(symrs.I * real_x), assumptions=facts)
    assert_sympy_zero(symrs.to_sympy(real_part) - sympy.cos(sx))


def test_supplied_positive_facts_prove_realness_without_declarations() -> None:
    plain = symrs.S("z")
    facts = symrs.Assumptions()
    facts.positive(plain)

    assert symrs.re(plain, assumptions=facts) == plain
    assert_equivalent(symrs.im(plain, assumptions=facts), 0)
    assert symrs.conjugate(plain, assumptions=facts) == plain

    sz = symrs.to_sympy(plain)
    expanded = symrs.complex_expand(symrs.exp(symrs.I * plain), assumptions=facts)
    assert_sympy_zero(
        symrs.to_sympy(expanded) - (sympy.cos(sz) + sympy.I * sympy.sin(sz))
    )


# --------------------------------------------------------------------------
# Asymptotic limits
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source,target,expected",
    [
        ("x^3*exp(-x)", "oo", 0),
        ("x^3*exp(-x)", "-oo", -math.inf),
        ("(exp(x) + x^5)/(exp(x) - x^3)", "oo", 1),
        ("(exp(x) + x^5)/(exp(x) - x^3)", "-oo", -math.inf),
        ("(1 + 1/x)^x", "oo", sympy.E),
        ("(1 + 1/x)^x", "-oo", sympy.E),
    ],
)
def test_gruntz_limits_at_both_infinities(source, target, expected) -> None:
    value = symrs.E(source).limit(x, target)
    if isinstance(expected, float) and math.isinf(expected):
        assert isinstance(value, symrs.LimitResult)
        assert value.is_infinite
        assert value == expected
    else:
        assert_equivalent(value.value, expected)


def test_limit_target_aliases_cover_signed_infinity() -> None:
    for target in ("inf", "+inf", "oo", "+oo", "infinity", "+infinity"):
        assert symrs.E("1/x").limit(x, target) == 0
    for target in ("-inf", "-oo", "-infinity"):
        assert symrs.E("exp(x)").limit(x, target) == 0
    assert symrs.E("exp(x)").limit(x, float("-inf")) == 0
    with pytest.raises(ValueError, match="unsupported limit target"):
        symrs.E("x").limit(x, "nowhere")  # ty: ignore[invalid-argument-type]


def test_scalar_and_batch_decisions_match_across_tower_outcomes() -> None:
    expressions = [x**2, symrs.exp(x**2), symrs.exp(x**3 + x), symrs.E("f(x)")]
    batch = symrs.batch_integrate(expressions, x)
    assert [d.status for d in batch] == ["elementary", "special", "non_elementary", "unsupported"]
    for source, decision in zip(expressions, batch):
        single = symrs.risch(source, x, special=True)
        assert single.status == decision.status
        assert single.antiderivative == decision.antiderivative
        assert single.unsupported_reason == decision.unsupported_reason


def test_chebyshev_binomial_indefinite_and_definite_integrals() -> None:
    t, s, c = symrs.symbols("t s c", positive=True)
    w = 3 * t / c**2 * (1 + t**2 / c**2) ** symrs.rational(-5, 2)

    f1 = symrs.integrate(w, t)
    assert all(
        isinstance(match["expression"], symrs.Expr) and match["expression"].function_name() != "Hypergeometric2F1"
        for match in f1.match_all(symrs.Symbol("integral_term_"))
    )
    assert f1.equals(-((1 + t**2 / c**2) ** symrs.rational(-3, 2)))

    f2 = symrs.integrate(t * w, t)
    assert f2.equals(t**3 / (c**2 * (1 + t**2 / c**2) ** symrs.rational(3, 2)))

    i1 = symrs.integrate(w, (t, c, symrs.oo))
    assert i1.equals(symrs.E(2) ** symrs.rational(-3, 2))

    i2 = symrs.integrate(t * w, (t, 0, s))
    assert i2.equals(s**3 / (c**2 * (1 + s**2 / c**2) ** symrs.rational(3, 2)))

    i3 = symrs.integrate(3 * t * (1 + t**2) ** symrs.rational(-5, 2), (t, 0, symrs.oo))
    assert i3.equals(1)


def test_symbolic_real_power_simplification_and_domain_guarded_factor() -> None:
    s, c, p, r = symrs.symbols("s c p r", positive=True)
    h = s * (1 + (s / c) ** p) ** (-1 / p)
    hp = (1 + (s / c) ** p) ** (-1 - 1 / p)
    assert symrs.simplify(symrs.diff(h, s) - hp).equals(0)

    f = r**2 * (1 + r ** (-p)) ** (2 + 2 / p)
    df = symrs.simplify(symrs.diff(f, r))
    assert symrs.simplify(df.subs(r, p ** (1 / p))).equals(0)

    z, beta, mu, delta, v_sym = symrs.symbols("z beta mu delta V", positive=True)
    lhs = (1 - 2 * beta * mu) * z + beta * mu * z + beta * delta**2 / mu + beta**2 * (2 * z + v_sym)
    rhs = (1 - beta * mu / 2) * z + beta * delta**2 / mu + beta**2 * v_sym
    diff = symrs.simplify(rhs - lhs)
    factored = symrs.factor(diff)
    assert factored.equals(diff)


def test_fractional_power_definite_integral_and_equals() -> None:
    t, v = symrs.symbols("t v", positive=True)
    for b in (symrs.Q(3, 10), symrs.Q(3, 5)):
        integral = symrs.integrate(b * t ** (-b), (t, 1, 1 / v))
        assert integral.equals(b / (1 - b) * (v ** (b - 1) - 1))
        assert ((v ** (-1)) ** (1 - b)).equals(v ** (b - 1))
        phi = (v**b - b * v) / (1 - b)
        from_int = v + v / (1 - b) * ((1 / v) ** (1 - b) - 1)
        assert from_int.equals(phi)
