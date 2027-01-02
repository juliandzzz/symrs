"""SymRS demo: engineering models, stochastic systems, and exact verification."""

from __future__ import annotations

from fractions import Fraction
from math import isclose, prod

from symrs import E, Eq, control, sde, sparse_ad, stats, symbols, verify
from symrs.circuits import Component, Netlist, Probe
from symrs.crnt import ReactionNetwork
from symrs.dsp import CausalSequence, DigitalFilter, inverse_z_transform
from symrs.mechanics import (
    KinematicChain,
    LagrangianSystem,
    RigidTransform,
    Rotation,
    ScrewAxis,
    pantelides_reduce,
    planar_2r_ik,
)


def main() -> None:
    _mechanics()
    _feedback_control()
    _optimization_and_integration()
    _probability_and_diffusions()
    _signals_and_circuits()
    _reaction_networks()
    _program_verification()
    _polynomial_certificates()


def _mechanics() -> None:
    print("Mechanics: rigid-body kinematics and DAE reduction")
    osc = LagrangianSystem("m*dq**2/2 - k*q**2/2", [("q", "dq", "ddq")], "t")
    mass, coriolis, gravity = osc.manipulator_equations()
    print(f"  Euler-Lagrange M(q)={mass[0][0]}, C={coriolis[0][0]}, g(q)={gravity[0][0]}")
    chain = KinematicChain(
        [ScrewAxis.revolute((0, 0, 1), (0, 0, 0))],
        RigidTransform(Rotation.identity(), (1, 0, 0)),
    )
    print(f"  Revolute PoE FK tip: {chain.forward(['theta']).apply_point((0, 0, 0))}")
    ik_angles = planar_2r_ik((1, 1), (1, 1))
    print(f"  Planar 2R IK for (1, 1): {[round(a.eval_f64({}), 4) for a in ik_angles]} rad")

    reduced = pantelides_reduce(
        ["ddx + lambda*x", "ddy + lambda*y + g", "x**2 + y**2 - l**2"],
        [["x", "dx", "ddx"], ["y", "dy", "ddy"], ["lambda"]],
        "t",
    )
    print(
        f"  Cartesian pendulum Pantelides index: {reduced.structural_index} -> {reduced.reduced_index}"
    )
    constraints = reduced.consistency_residuals(2)
    assert constraints is not None
    print(f"  Hidden velocity constraint: {constraints[1]} = 0")


def _feedback_control() -> None:
    print("\nControl: feedback design, attenuation, and Hopf criticality")
    ss = control.StateSpace([[0, 1], [0, 0]], [[0], [1]], [[1, 0]], [[0]])
    print(f"  Double-integrator Ackermann gain for (s+1)(s+2): K = {ss.ackermann_gain([1, 3, 2])}")
    routh = control.RouthTable([1, 3, "k", 2])
    print(f"  Routh-Hurwitz margins for s^3 + 3s^2 + k*s + 2: {routh.stability_inequalities()}")
    p_ric, k_lqr = control.solve_lqr([[0]], [[1]], [[4]], [[1]])
    print(f"  Exact scalar LQR: P={p_ric[0][0]}, K={k_lqr[0][0]}")

    x, y = symbols("x y")
    feedback = control.feedback_linearize([x, y], [y, x * y + y**2], [0, x + x**3], x, "v")
    residual = feedback.closed_loop_residual(feedback.control_law)
    assert feedback.relative_degree == 2
    assert residual.without_conditions() == E(0) and residual.conditions
    print(f"  Feedback linearization gives x'' = v with u = {feedback.control_law}")

    a, disturbance, penalty = [[-2]], [[1]], [[1]]
    boundary = control.hinf_hamiltonian(a, [[]], disturbance, penalty, Fraction(1, 2))
    attenuation = control.solve_bounded_real(a, disturbance, penalty, Fraction(5, 8))
    assert boundary.has_imaginary_axis_eigenvalue() and attenuation == [[E("5/16")]]
    print(
        f"  H-infinity for G(s)=1/(s+2): gamma=1/2 is the boundary; at 5/8, P={attenuation[0][0]}"
    )

    radius_sq = x**2 + y**2
    jet = control.HopfDerivatives([x, y], [-y - x * radius_sq, x - y * radius_sq], [0, 0])
    mode = [(Fraction(1, 2), 0), (0, Fraction(-1, 2))]  # (real, imaginary) pairs for the +i mode
    hopf = jet.first_lyapunov_coefficient(1, mode)
    assert hopf.coefficient == E(-1) and hopf.criticality == "supercritical"
    print(f"  Stuart-Landau Hopf: l1={hopf.coefficient} ({hopf.criticality})")


def _optimization_and_integration() -> None:
    print("\nNumerical engineering: sparse optimization and Hamiltonian integration")
    vars_12 = [f"x{i}" for i in range(12)]
    chain_energy = " + ".join(f"(x{i + 1} - x{i})**2 + x{i}**4" for i in range(11))
    hess = sparse_ad.sparse_hessian(chain_energy, vars_12)
    colors = hess.pattern.star_color()
    c_kernel = hess.emit_kernel(vars_12, "chain_hess", language="c99")
    print(
        f"  12-var tridiagonal Hessian: nnz={len(hess.values)}, "
        f"{len(set(colors))} star colors, C99 kernel={len(c_kernel)} bytes"
    )

    variables = ["x1", "x2", "x3", "x4"]
    bounds = [residual for name in variables for residual in (f"1-{name}", f"{name}-5")]
    hs71 = sparse_ad.NlpProblem(
        variables,
        "x1*x4*(x1+x2+x3) + x3",
        ["x1**2+x2**2+x3**2+x4**2-40"],
        ["25-x1*x2*x3*x4", *bounds],
    )
    solution = sparse_ad.solve_nlp(hs71, [1.0, 5.0, 5.0, 1.0])
    assert solution.status == "converged"
    assert isclose(solution.objective, 17.0140173, rel_tol=0, abs_tol=1e-6)
    assert isclose(prod(solution.primal), 25, rel_tol=0, abs_tol=1e-7)
    assert isclose(sum(x * x for x in solution.primal), 40, rel_tol=0, abs_tol=1e-7)
    assert all(1 - 1e-8 <= x <= 5 + 1e-8 for x in solution.primal)
    print(f"  HS71 interior point: {solution.status}, objective={solution.objective:.7f}")

    oscillator = sparse_ad.SeparableHamiltonian.compile(["q"], ["p"], "p**2/2", "q**2/2+q**4/4")
    q, p = [1.0], [0.25]
    initial_energy = oscillator.energy(q, p)
    max_energy_error = 0.0
    for _ in range(20):
        q, p = oscillator.integrate(q, p, 0.02, 50, method="yoshida4")
        max_energy_error = max(max_energy_error, abs(oscillator.energy(q, p) - initial_energy))
    assert max_energy_error < 1e-7
    print(f"  Yoshida4 quartic: max energy error at t=1,...,20: {max_energy_error:.2g}")


def _probability_and_diffusions() -> None:
    print("\nProbability and diffusions: exact inference and stochastic steps")
    post = stats.beta_binomial(2, 2, 7, 10)
    fisher = stats.Distribution.normal(0, 1).fisher_information()
    print(f"  Beta(2,2)+Binomial(7/10) mean={post.mean()}, Normal(0,1) Fisher={fisher}")

    gaussian = stats.MultivariateNormal([1, 2, 3], [[5, 2, 1], [2, 3, 0], [1, 0, 2]])
    conditional = gaussian.condition([2, 1], [7, 5])
    assert conditional.mean == [E(5)] and conditional.covariance == [[E("19/6")]]
    print(
        f"  Gaussian Schur conditioning: mean={conditional.mean[0]}, "
        f"variance={conditional.covariance[0][0]}"
    )

    graph = stats.FactorGraph(
        [
            stats.Factor([(0, 2)], [3, 1]),
            stats.Factor([(0, 2), (1, 2)], [2, 1, 1, 4]),
        ]
    )
    marginal, weight = graph.eliminate([0], [], [1])
    assert marginal.values == [E("9/14"), E("5/14")] and weight == E(14)
    print(f"  Factor graph: eliminated X1, X0 marginal={marginal.values}, total weight={weight}")

    gbm = sde.SdeSystem.scalar("S", "t", "r*S", "sigma*S")
    ito_drift, ito_diff = gbm.ito_lemma("S**2")
    bs_lhs, bs_rhs = gbm.feynman_kac("r").symbolic_equation("V")
    print(f"  GBM Ito lemma d(S^2): drift={ito_drift}, diffusion={ito_diff[0]}")
    print(f"  Feynman-Kac Black-Scholes PDE: {bs_lhs} = {bs_rhs}")

    variation = sde.malliavin_variation(gbm)
    assert variation.jump == [[E("sigma*S")]] and variation.diffusion_jacobians == [[[E("sigma")]]]
    milstein = sde.SymbolicStep(gbm, sde.SdeScheme.Milstein, "dt", ["dw"])
    next_state = milstein.expressions[0].subs(
        {"S": 2, "r": 1, "sigma": 2, "dt": Fraction(1, 8), "dw": Fraction(1, 2)}
    )
    assert next_state == E("19/4")
    print(
        f"  GBM Malliavin jump={variation.jump[0][0]}, "
        f"Milstein step at dt=1/8, dW=1/2: {next_state}"
    )


def _signals_and_circuits() -> None:
    print("\nSignals and circuits: discrete transforms and nodal analysis")
    zt = CausalSequence.geometric("1/2").z_transform()
    inv_z = inverse_z_transform(zt.expression)
    filt = DigitalFilter([1], [1, "-1/2"])
    impulse = [inv_z.sample(i) for i in range(4)]
    print(
        f"  Z-transform (1/2)^n -> {zt.expression}, impulse={impulse}, "
        f"Jury stable={filt.is_strictly_stable()}"
    )

    rc = Netlist(
        [
            ("Vin", Component.voltage_source((1, 0), 1)),
            ("R", Component.resistor((1, 2), "R")),
            ("C", Component.capacitor((2, 0), "C")),
        ]
    )
    print(f"  RC low-pass MNA transfer H(s) = {rc.transfer_function('Vin', Probe.voltage(2))}")


def _reaction_networks() -> None:
    print("\nChemical reaction networks: spectral Hopf and siphons")
    brusselator = ReactionNetwork(
        [("0 -> X", "A"), ("X -> Y", "B"), ("2X+Y -> 3X", 1), ("X -> 0", 1)]
    )
    hopf = brusselator.hurwitz_hopf_analysis()
    assert hopf.is_spectral_hopf({"A": 2, "B": 5, "X": 2, "Y": "5/2"})
    print(f"  Brusselator CRNT spectral Hopf at A=2, B=1+A^2=5: Hurwitz dets={hopf.determinants}")
    siphon_net = ReactionNetwork([("A + B -> 2B", "k1"), ("B -> A", "k2")])
    print(
        f"  Autocatalytic CRNT minimal siphons = {siphon_net.minimal_siphons()}, "
        f"deficiency = {siphon_net.deficiency()}"
    )


def _program_verification() -> None:
    print("\nProgram verification: real arithmetic, loop invariants, and termination")
    x, y, q, r = symbols("x y q r")
    circle = Eq(x**2 + y**2, 1)
    circle_hyp = circle & Eq(2 * x * y, 1) & (x > 0)
    res = circle_hyp.solve()
    assert res.is_sat and res.model is not None and res.model.satisfies(circle_hyp)
    x_wit = res.model.real("x")
    assert x_wit is not None
    print(
        f"  SMT-NRA circle on 2xy=1: {res.status}, x poly={x_wit.polynomial}, "
        f"interval={x_wit.isolating_interval}"
    )

    violation = verify.NlsatSolver().solve(circle & (x + y > Fraction(3, 2)))
    assert violation.is_unsat
    print(f"  NLSAT: x + y > 3/2 on the unit circle is {violation.status}")

    div_step = verify.Transition(
        ["q", "r", "x", "y"], [("q", "q + 1"), ("r", "r - y"), ("x", "x"), ("y", "y")]
    )
    invs = div_step.synthesize_invariants(["q", "r - x"], max_degree=2)
    print(f"  Synthesized Euclidean-division loop invariants (deg<=2): {invs}")

    step = verify.Stmt.sequence(
        [verify.Stmt.assign("q", "q + 1"), verify.Stmt.assign("r", "r - y")]
    )
    loop_prog = verify.Stmt.sequence(
        [
            verify.Stmt.assign("q", "0"),
            verify.Stmt.assign("r", "x"),
            verify.Stmt.while_loop(r >= y, Eq(q * y + r, x), step),
        ]
    )
    report = loop_prog.verify(y > 0, Eq(q * y + r, x) & (r < y))
    assert report.is_verified
    countdown = verify.Transition(["r", "y"], [("r", "r - 1"), ("y", "y")])
    rank = countdown.synthesize_linear_ranking((r >= 1) & (y >= 1))
    print(f"  Hoare triple verified={report.is_verified}, termination ranking R={rank}")


def _polynomial_certificates() -> None:
    print("\nPolynomial verification: global SOS, constrained Putinar, and Lyapunov stability")
    polynomial = "(2/3)*(x**2 + x*y - y**2)**2"
    sos = verify.decompose_sos(polynomial)
    assert sos is not None and sos.verify(polynomial)
    terms = " + ".join(f"{weight} * ({square})^2" for weight, square in sos.weighted_squares)
    print(f"  Exact SOS: {terms}")

    target = "1 - x**2 - y**2 + x*y"
    disk, axis = ["1 - x**2 - y**2"], ["y"]
    putinar = verify.putinar_certificate(target, disk, axis, max_degree=2)
    assert putinar is not None and putinar.verify(target, disk, axis)
    print(f"  Putinar degree {putinar.degree_bound}: {target} >= 0 on the unit disk with y=0")

    variables, dynamics = ["x", "y"], ["-x + y**2", "-y - x*y"]
    margin = Fraction(1, 2)
    lyapunov = verify.synthesize_lyapunov(variables, dynamics, degree_bound=2, epsilon=margin)
    assert lyapunov is not None and lyapunov.verify(variables, dynamics, margin)
    print(
        f"  Nonlinear flow ({', '.join(dynamics)}): verified Lyapunov stability with V={lyapunov.function}"
    )


if __name__ == "__main__":
    main()
