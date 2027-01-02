"""Python API regressions for control, nonlinear optimization, and ODE integrators."""

from fractions import Fraction
from math import prod

import pytest
from symrs import E
from symrs import control as ctrl
from symrs import sparse_ad as sad


def test_feedback_linearization_certifies_nonlinear_cancellation():
    x, y = E("x"), E("y")
    drift_y = x * y + y**2
    gain = x + x**3
    feedback = ctrl.feedback_linearize([x, y], [y, drift_y], [0, gain], x, "v")

    assert isinstance(feedback, ctrl.FeedbackLinearization)
    assert ctrl.lie_derivative(x, [0, gain], [x, y]) == E(0)
    assert ctrl.lie_derivative(y, [y, drift_y], [x, y]) == drift_y
    assert feedback.relative_degree == 2
    assert feedback.drift_lie_derivatives == [x, y, drift_y]
    assert feedback.decoupling_coefficient == gain

    residual = feedback.closed_loop_residual(feedback.control_law)
    assert residual.without_conditions() == E(0)
    assert residual.conditions  # Cancellation is valid only where the gain is nonzero.
    biased_residual = feedback.closed_loop_residual(feedback.control_law + 1)
    assert biased_residual.without_conditions() == gain


def test_feedback_linearization_rejects_missing_relative_degree():
    with pytest.raises(ValueError, match="no finite relative degree"):
        ctrl.feedback_linearize(["x", "y"], ["y", 0], [0, 0], "x", "v")


def test_exact_hinf_feedback_stabilizes_unstable_scalar_plant():
    solution = ctrl.solve_hinf([[1]], [[1]], [[1]], [[4]], gamma=2)

    assert isinstance(solution, ctrl.HinfSolution)
    assert solution.riccati_matrix == [[E(4)]]
    assert solution.feedback_gain == [[E(4)]]


def test_hinf_hamiltonian_inspects_boundary_rejected_by_bounded_real_solver():
    a, b, q = [[-2]], [[1]], [[1]]
    boundary = Fraction(1, 2)
    hamiltonian = ctrl.hinf_hamiltonian(a, [[]], b, q, boundary)

    assert isinstance(hamiltonian, ctrl.HinfHamiltonian)
    assert hamiltonian.matrix == [[E(-2), E(4)], [E(-1), E(2)]]
    assert hamiltonian.has_imaginary_axis_eigenvalue()
    assert not ctrl.hinf_hamiltonian(a, [[]], b, q, gamma=1).has_imaginary_axis_eigenvalue()
    with pytest.raises(ValueError, match="imaginary axis"):
        ctrl.solve_bounded_real(a, b, q, boundary)
    assert ctrl.solve_bounded_real(a, b, q, Fraction(5, 8)) == [[E(Fraction(5, 16))]]


def test_hinf_family_certifies_strict_symbolic_attenuation_region():
    family = ctrl.hinf_family([[-1]], [[]], [[1]], [[1]], "gamma")
    region = family.attenuation_region(max_sylvester_dimension=32)

    assert isinstance(family, ctrl.HinfFamily)
    candidate = family.candidate()
    assert isinstance(candidate, ctrl.HinfSolution)
    assert candidate.feedback_gain == []
    assert candidate.riccati_matrix[0][0].free_symbols() == [E("gamma")]
    gamma = Fraction(5, 4)
    assert region.evaluate({"gamma": gamma})
    # At this certified point the principal radical specializes to an exact rational.
    specialized = candidate.riccati_matrix[0][0].subs({E("gamma"): gamma})
    assert specialized.without_conditions() == E(Fraction(5, 8))
    assert not region.evaluate({"gamma": 1})
    assert not region.evaluate({"gamma": Fraction(1, 2)})
    assert not region.evaluate({"gamma": -2})


@pytest.mark.parametrize(
    ("cubic", "criticality"), [(-1, "supercritical"), (0, "degenerate"), (1, "subcritical")]
)
def test_hopf_derivatives_for_stuart_landau_normal_form(cubic, criticality):
    x, y = E("x"), E("y")
    radial = cubic * (x**2 + y**2)
    jet = ctrl.HopfDerivatives([x, y], [-y + x * radial, x + y * radial], [0, 0])
    mode = [(Fraction(1, 2), 0), (0, Fraction(-1, 2))]
    e_x, e_y = [1, 0], [0, 1]

    assert jet.jacobian() == [[E(0), E(-1)], [E(1), E(0)]]
    assert jet.bilinear(e_x, e_y) == [E(0), E(0)]
    assert jet.trilinear(e_x, e_y, e_y) == [E(2 * cubic), E(0)]
    result = jet.first_lyapunov_coefficient(1, mode)
    assert isinstance(result, ctrl.HopfResult)
    assert result.coefficient == E(cubic)
    assert result.criticality == criticality


def test_constraint_jacobian_uses_only_primal_columns_in_constraint_order():
    problem = sad.NlpProblem(["x", "y"], "y**2", ["x*y - 1"], ["y**2 - 4"])
    system = problem.kkt_system(["lam"], ["mu"])
    jacobian = system.constraint_jacobian()

    assert jacobian.pattern.shape == (2, 2)
    assert jacobian.pattern.row_offsets == [0, 2, 3]
    assert jacobian.pattern.column_indices == [0, 1, 1]
    assert jacobian.values == [E("y"), E("x"), E("2*y")]


def test_solve_nlp_parameterized_constrained_rosenbrock():
    problem = sad.NlpProblem(["x", "y"], "(1-x)**2 + 100*(y-x**2)**2", ["x+y-1"], ["x-limit"])
    options = sad.NlpOptions(tolerance=1e-8, max_iterations=120)
    solution = sad.solve_nlp(problem, [0.2, 1.1], parameters={E("limit"): 0.55}, options=options)

    assert isinstance(solution, sad.NlpSolution)
    assert solution.status == "converged"
    assert solution.primal == pytest.approx([0.55, 0.45], abs=1e-8)
    assert solution.objective == pytest.approx(2.378125, abs=1e-7)
    assert 0 < solution.iterations <= options.max_iterations
    x, y = solution.primal
    (lam,) = solution.equality_multipliers
    (mu,) = solution.inequality_multipliers
    (slack,) = solution.slacks
    assert lam == pytest.approx(-200 * (y - x**2), abs=1e-7)
    assert mu > 0 and slack > 0
    assert x - 0.55 + slack == pytest.approx(0, abs=options.tolerance)
    residuals = solution.residuals
    assert isinstance(residuals, sad.KktResiduals)
    assert (
        max(
            residuals.stationarity,
            residuals.equality,
            residuals.inequality,
            residuals.complementarity,
        )
        <= options.tolerance
    )


def test_solve_nlp_hs71_with_bounds_and_equality():
    variables = ["x1", "x2", "x3", "x4"]
    bounds = [residual for name in variables for residual in (f"1-{name}", f"{name}-5")]
    problem = sad.NlpProblem(
        variables,
        "x1*x4*(x1+x2+x3) + x3",
        ["x1**2+x2**2+x3**2+x4**2-40"],
        ["25-x1*x2*x3*x4", *bounds],
    )
    solution = sad.solve_nlp(problem, [1.0, 5.0, 5.0, 1.0])

    assert solution.status == "converged"
    assert solution.objective == pytest.approx(17.0140173, abs=1e-6)
    assert prod(solution.primal) == pytest.approx(25, abs=1e-7)
    assert sum(x * x for x in solution.primal) == pytest.approx(40, abs=1e-7)
    assert all(1 - 1e-8 <= x <= 5 + 1e-8 for x in solution.primal)


def test_solve_nlp_distinguishes_iteration_limit_from_invalid_input():
    problem = sad.NlpProblem(["x"], "(x-a)**2")
    with pytest.raises(ValueError, match="missing numerical value for parameter"):
        sad.solve_nlp(problem, [0.0])

    solution = sad.solve_nlp(
        problem, [0.0], parameters={"a": 2.0}, options=sad.NlpOptions(max_iterations=0)
    )
    assert solution.status == "iteration_limit"
    assert solution.iterations == 0
    assert solution.primal == [0.0]
    assert solution.residuals.stationarity == pytest.approx(4)


@pytest.mark.parametrize(("method", "step"), [("stormer_verlet", 0.0005), ("yoshida4", 0.02)])
def test_symplectic_integrators_bound_quartic_oscillator_energy(method, step):
    model = sad.SeparableHamiltonian.compile(["q"], ["p"], "p**2/2", "q**2/2 + q**4/4")
    q0, p0 = [1.0], [0.25]
    energy = model.energy(q0, p0)

    assert model.dimension == 1
    assert energy == pytest.approx(0.78125)
    q, p = model.step(q0, p0, step, method=method)
    assert (q, p) != (q0, p0)
    for _ in range(10):
        q, p = model.integrate(q, p, step, 999, method=method)
        assert model.energy(q, p) == pytest.approx(energy, abs=1e-7, rel=0)
    q, p = model.integrate(q, p, -step, 9991, method=method)
    assert q == pytest.approx(q0, abs=1e-9, rel=0)
    assert p == pytest.approx(p0, abs=1e-9, rel=0)


def test_hamiltonian_rejects_unknown_integration_method():
    model = sad.SeparableHamiltonian.compile(["q"], ["p"], "p**2/2", "q**2/2")
    with pytest.raises(ValueError, match="method must be"):
        model.step([1.0], [0.0], 0.1, method="euler")  # ty: ignore[invalid-argument-type]


def test_gauss_legendre_matches_stiff_ode_pade_amplification():
    model = sad.GaussLegendre4.compile(["y"], ["-3000*y"])

    assert model.dimension == 1
    assert model.evaluate(0.0, [1.0]) == [-3000.0]
    # The [2/2] Padé approximation at hλ = -30 is stable, unlike explicit RK4.
    assert model.step(
        0.0, [1.0], 0.01, absolute_tolerance=1e-13, relative_tolerance=0.0, max_iterations=1
    ) == pytest.approx([61 / 91], abs=2e-14, rel=0)


def test_gauss_legendre_integrates_time_dependent_cubic_forcing_backwards():
    model = sad.GaussLegendre4.compile(["y"], ["t**3"], time_variable="t")

    assert model.evaluate(2.0, [4.0]) == [8.0]
    assert model.step(2.0, [4.0], -1.0) == pytest.approx([0.25])
