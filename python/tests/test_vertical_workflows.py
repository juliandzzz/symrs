"""Scientific workflows that pass native results across domain boundaries."""

from fractions import Fraction
from itertools import chain

import pytest
import symrs as sr
from symrs import control, hep, sparse_ad, verify
from symrs.ml import matrix_calc as mc
from symrs.real_geometry import cad


def test_improper_tail_mass_crosses_a_cad_boundary_and_realizes_its_matrix_frechet_map() -> None:
    mp = pytest.importorskip("mpmath")
    t, amplitude = sr.symbols("t amplitude")
    profile = 3 * amplitude / (1 + t**2) ** sr.Q(5, 2)
    mass = sr.integrate(profile, (t, 0, sr.oo))

    # The rank-one update can move only one eigenvalue above the threshold 3.
    direction = sr.Matrix([[1], [2]])
    identity = sr.Matrix.identity(2)
    perturbed = identity + (direction @ direction.T) * mass
    crossing = (perturbed - 3 * identity).determinant()
    cells = cad([crossing], [amplitude]).cells_at(1)
    assert [cell.signs for cell in cells] == [[1], [0], [-1]]

    section = cells[1]
    assert section.kind == "section"
    [(name, root)] = section.sample
    assert name == "amplitude"
    polynomial = root.defining_polynomial
    [root_var] = polynomial.free_symbols()
    [solution] = sr.solve(sr.Eq(polynomial, 0), root_var, domain=sr.Reals)
    critical_amplitude = solution[root_var]
    assert isinstance(critical_amplitude, sr.Expr)
    assert critical_amplitude.as_rational() == Fraction(1, 5)
    at_crossing = perturbed.subs(amplitude, critical_amplitude)
    assert at_crossing @ direction == 3 * direction
    assert (at_crossing - identity).rank() == 1

    n = mc.Dimension.named("n")
    a = mc.MatrixSymbol("A", n, n)
    axis = mc.MatrixSymbol("V", n, mc.Dimension.one())
    mass_slope = sr.diff(mass, amplitude).subs(amplitude, critical_amplitude)
    tangent = sr.D(a @ a, a, (axis @ axis.T) * mass_slope)

    bindings = mc.MatrixBindings()
    bindings.define_dimension("n", at_crossing.shape[0])
    bindings.bind(a, at_crossing.to_list())
    bindings.bind(axis, direction.to_list())
    derivative = sr.Matrix(bindings.evaluate(tangent))
    assert derivative == 12 * (direction @ direction.T)

    at_section = profile.subs(amplitude, critical_amplitude)
    with mp.workdps(40):
        area = mp.quad(sr.lambdify(t, at_section, modules="mpmath"), [0, mp.inf])
        assert mp.almosteq(area, mp.mpf(2) / 5)
        assert mass.eval_f64({amplitude: root.to_float()}) == pytest.approx(float(area), rel=1e-12)


def test_qed_trace_reduces_to_a_compiled_angular_distribution() -> None:
    lepton = hep.dirac_trace(
        [("gamma", "mu", "up"), ("slash", "p1"), ("gamma", "nu", "up"), ("slash", "p2")],
        dimension=4,
    )
    muon = hep.dirac_trace(
        [("gamma", "mu", "down"), ("slash", "p3"), ("gamma", "nu", "down"), ("slash", "p4")],
        dimension=4,
    )
    contracted = (lepton * muon).contract().scalar_value()
    s, t, u = sr.symbols("s t u")
    # Spin average and photon propagator, with the overall coupling stripped.
    squared_amplitude = hep.Kinematics().reduce(contracted) / (4 * s**2)
    program = squared_amplitude.compile([s, t, u])

    cosines = [-0.75, -0.5, 0.0, 0.5, 0.75]
    points = [[16.0, -8 * (1 - c), -8 * (1 + c)] for c in cosines]
    chunks = program.eval_stream_rows(points, chunk_size=2)
    assert list(chain.from_iterable(chunks)) == pytest.approx(
        [1 + c**2 for c in cosines], rel=1e-12
    )
    assert squared_amplitude.subs({s: 16, t: -4, u: -12}).as_rational() == Fraction(5, 4)


def test_feedback_law_sparse_lyapunov_derivative_is_certified_by_verify() -> None:
    x, y, v = sr.symbols("x y v")
    state = [x, y]
    drift_y = x * y + y**2
    gain = 1 + x**2
    feedback = control.feedback_linearize(state, [y, drift_y], [0, gain], x, v)
    assert feedback.relative_degree == 2

    command = -x - 2 * y
    law = feedback.control_law.subs(v, command)
    closed_loop = [y, drift_y + gain * law]
    energy = 2 * x**2 + 2 * x * y + y**2
    gradient = sparse_ad.sparse_jacobian([energy], state)
    energy_rate = sr.simplify(
        sum(
            derivative * closed_loop[column]
            for column, derivative in zip(gradient.pattern.column_indices, gradient.values)
        )
    )

    nonzero = sr.Ne(x, 0) | sr.Ne(y, 0)
    assert verify.smt_solve(feedback.decoupling_coefficient <= 0).is_unsat
    assert verify.smt_solve(nonzero & (energy <= 0)).is_unsat
    assert not energy_rate.conditions
    assert verify.smt_solve(nonzero & (energy_rate >= 0)).is_unsat
    assert energy_rate.eval_f64({x: 1.0, y: -2.0}) == pytest.approx(-6.0, rel=1e-12)
