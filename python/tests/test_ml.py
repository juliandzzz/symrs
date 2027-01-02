"""End-to-end tests for the exact symbolic machine-learning APIs."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module

import pytest
from symrs import Expr, func, simplify, symbols
from symrs.ml import (
    causal,
    equivariance,
    generative,
    info_geom,
    matrix_calc,
    optim,
    rl,
    rmt,
    scaling,
)


def test_ml_namespaces_are_importable() -> None:
    for name, namespace in (
        ("causal", causal),
        ("equivariance", equivariance),
        ("generative", generative),
        ("info_geom", info_geom),
        ("matrix_calc", matrix_calc),
        ("optim", optim),
        ("rl", rl),
        ("rmt", rmt),
        ("scaling", scaling),
    ):
        assert import_module(f"symrs.ml.{name}") is namespace


def test_ml_causal_backdoor_estimand_evaluates_exactly() -> None:
    graph = causal.Admg(["y", "x", "z"], [("z", "x"), ("z", "y"), ("x", "y")])
    masses = [Fraction(n, 200) for n in (36, 4, 3, 7, 21, 9, 12, 108)]
    law = causal.ObservationalLaw([("z", 2), ("x", 2), ("y", 2)], masses)
    estimand = causal.identify(graph, ["y"], ["x"])

    assert isinstance(estimand, causal.Estimand)
    assert estimand.kernel.variables == ["z"]
    assert estimand.kernel.integrand is not None
    assert estimand.evaluate(law, [("y", 1), ("x", 1)]) == Fraction(17, 20)
    with pytest.raises(ValueError, match="exactly one state"):
        estimand.evaluate(law, [("y", 1)])


def test_ml_causal_nonidentification_returns_the_bow_hedge() -> None:
    graph = causal.Admg(["z", "x", "y"], [("z", "x"), ("x", "y")], [("x", "y")])
    hedge = causal.identify(graph, ["y"], ["x"])

    assert isinstance(hedge, causal.Hedge)
    assert hedge.larger.directed_edges == [("x", "y")]
    assert hedge.larger.bidirected_edges == [("x", "y")]
    assert hedge.smaller.vertices == hedge.roots == ["y"]
    assert not graph.m_separated(["x"], ["y"])
    with pytest.raises(ValueError, match="requires a graph without bidirected edges"):
        graph.d_separated(["x"], ["y"])


def test_ml_causal_structural_abduction_and_counterfactual_share_noise() -> None:
    x = Expr("x")
    model = causal.StructuralCausalModel(
        {x: "ux + 1/2", "m": "x**2 + um", "y": "2*m + x + uy"}, ["ux", "um", "uy"]
    )
    noise = {"ux": 1, "um": Fraction(-1, 4), "uy": Fraction(1, 3)}
    factual, counterfactual = model.counterfactual(noise, {x: Fraction(1, 2)})

    assert factual == {"x": Fraction(3, 2), "m": 2, "y": Fraction(35, 6)}
    assert counterfactual == {"x": Fraction(1, 2), "m": 0, "y": Fraction(5, 6)}
    assert model.abduce_additive(factual) == noise
    assert model.evaluate(noise) == factual
    with pytest.raises(ValueError, match="duplicate target"):
        model.intervene(noise, {x: 1, "x": 1})


def test_ml_causal_path_intervention_leaves_shortcut_at_baseline() -> None:
    model = causal.StructuralCausalModel({"x": "u", "m": "x**2", "y": "x*m + 3*m + 5*x + u"}, ["u"])
    noise = {"u": Fraction(1, 2)}

    assert model.path_intervene(noise, ["x", "m", "y"], 1, 2) == (Fraction(19, 2), Fraction(43, 2))
    assert model.intervene(noise, {"x": 2})["y"] == Fraction(61, 2)
    assert model.edge_intervene(noise, {("x", "m"): 2})["m"] == 4


def test_ml_causal_point_contamination_derivative_in_atom_order() -> None:
    p0, p1 = symbols("p0 p1")
    gradient = causal.finite_support_eif(2 * p1, [p0, p1])
    at_law = {p0: Fraction(2, 3), p1: Fraction(1, 3)}

    assert [entry.subs(at_law).as_rational() for entry in gradient] == [Fraction(-2, 3), Fraction(4, 3)]
    with pytest.raises(ValueError, match="occurs more than once"):
        causal.finite_support_eif(p0, [p0, p0])


def test_ml_causal_ate_influence_matches_aipw_pointwise() -> None:
    atoms = [
        causal.AteAtom(7, False, 1, Fraction(1, 2)),
        causal.AteAtom(7, True, 2, Fraction(1, 4)),
        causal.AteAtom(7, True, 4, Fraction(1, 4)),
    ]
    law = causal.AteLaw(atoms)
    target = law.ate()
    nuisance = law.true_nuisances()[7]
    scores = [causal.aipw_score(a.treated, a.outcome, nuisance, target) for a in atoms]

    assert isinstance(target, Fraction)
    assert target == 2
    assert nuisance == causal.AipwNuisance(Fraction(1, 2), 1, 3)
    assert scores == [0, -2, 2]
    assert [eif.as_rational() for eif in law.efficient_influence()] == [0, -2, 2]
    assert law.aipw_nuisance_derivative({7: (Expr("h"), 2, -3)}).is_zero()
    with pytest.raises(ValueError, match="lacks one of the treatment arms"):
        causal.AteLaw([causal.AteAtom(7, True, 1, 1)])


def test_ml_so3_channels_and_recoupling() -> None:
    scalar, vector, quadrupole = (equivariance.So3Irrep(degree) for degree in range(3))
    basis = equivariance.TensorProductBasis(vector, vector)
    assert list(basis.channels()) == [scalar, vector, quadrupole]
    assert sum(irrep.dimension for irrep in basis.channels()) == 9
    assert basis.coupled_state(quadrupole, 2) == [((1, 1), Expr(1))]
    assert equivariance.wigner_3j((vector, vector, scalar), (2, 0, 0)) == Expr(0)
    assert equivariance.wigner_6j(((vector,) * 3,) * 2) == Expr(Fraction(1, 6))
    assert equivariance.recoupling_coefficient((vector,) * 3, (vector,) * 2, vector) == Expr(
        Fraction(1, 2)
    )
    with pytest.raises(ValueError, match="outside degree"):
        basis.coupled_state(scalar, 1)


def test_ml_permutation_basis_separates_index_orbits() -> None:
    basis = equivariance.PermutationBasis(nodes=2, input_rank=1, output_rank=1)
    assert basis.dimension == equivariance.bell_number(2) == 2
    diagonal, off_diagonal = basis.tensors()
    assert diagonal.partition.labels == [0, 0]
    assert off_diagonal.partition.labels == [0, 1]
    assert diagonal.contains([1], [1])
    assert not off_diagonal.contains([1], [1])
    assert off_diagonal == basis.tensor(equivariance.SetPartition([0, 1]))
    signal = [Fraction(1, 3), Fraction(4, 5)]
    assert diagonal.apply(signal) == signal
    assert off_diagonal.apply(signal) == signal[::-1]
    with pytest.raises(ValueError, match="next block"):
        equivariance.SetPartition([0, 2])


def test_ml_graph_oversmoothing_keeps_component_means() -> None:
    graph = equivariance.WeightedGraph.from_edges(
        5, [(0, 1, Fraction(3, 2)), (2, 3, Fraction(1, 2)), (1, 2, 0)]
    )
    signal = [1, 5, 0, 2, 8]
    coefficients = [1, Fraction(-1, 2)]
    projection = graph.project_onto_kernel(signal)
    assert projection == [Fraction(value) for value in (3, 3, 1, 1, 8)]
    assert graph.apply_filter(coefficients, projection) == projection
    smoothing = graph.certify_oversmoothing(coefficients, Fraction(1, 2), signal, 1)
    assert smoothing.contraction_radius == Fraction(1, 2)
    assert smoothing.signal == [
        Fraction(4),
        Fraction(2),
        Fraction(1, 2),
        Fraction(3, 2),
        Fraction(8),
    ]
    assert smoothing.squared_error_bound == Fraction(5, 2)
    with pytest.raises(ValueError, match="exceeds the claimed contraction radius"):
        graph.certify_oversmoothing(coefficients, Fraction(1, 4), signal, 1)


def test_ml_relu_exact_verification_recovers_dependency() -> None:
    layer = equivariance.Layer([[1], [1]], [0, 0], equivariance.Activation.Relu)
    network = equivariance.Network([layer])
    assert network.evaluate([Fraction(1, 2)]) == [Fraction(1, 2)] * 2
    equality = equivariance.Halfspace([1, -1], 0)
    certified, enclosure = network.certify_box([equivariance.Interval(-1, 1)], equality)
    assert not certified
    assert enclosure.endpoints() == (Fraction(-1), Fraction(1))
    domain = [equivariance.Halfspace([1], 1), equivariance.Halfspace([-1], 1)]
    assert network.verify_polytope(domain, equality) == ("certified", None)


def test_ml_relu_verification_returns_exact_algebraic_witness() -> None:
    network = equivariance.Network([equivariance.Layer([[1]], [0], equivariance.Activation.Relu)])
    domain = [equivariance.Halfspace([1], -1), equivariance.Halfspace([-1], 1)]
    result = network.verify_polytope(domain, equivariance.Halfspace([-1], -1), backend="nlsat")
    assert result[0] == "counterexample"
    point = result[1]
    assert isinstance(point, list)
    assert len(point) == 1
    lower, upper = point[0].interval
    assert lower < Fraction(-1) < upper
    assert point[0].multiplicity is None


def test_ml_generative_transition_score_and_tweedie_mean() -> None:
    path = generative.DiffusionPath.edm("t")
    kernel = path.transition(0, Fraction(1, 2))
    x = Expr("x")
    initial = [Fraction(1, 2)]
    score = kernel.conditional_score([x], initial)[0]

    assert kernel.coefficients() == (1, Fraction(1, 4))
    assert kernel.signal_to_noise() == 4
    assert (kernel.log_density([x], initial).diff(x) - score).expand().is_zero()
    assert kernel.tweedie_mean([x], [score])[0].expand() == Fraction(1, 2)
    assert generative.denoising_score_loss(kernel, [Fraction(3, 2)], initial, [-3]) == 1
    assert generative.standard_normal_terminal_kl(path.transition(0, 1), [2]).evalf({}) == 2.0
    with pytest.raises(ValueError, match="variance must be strictly positive"):
        path.transition(0, 0).log_density([x], initial)


def test_ml_generative_sde_flow_and_reverse_clock() -> None:
    x, t, u = symbols("x t u")
    vp = generative.DiffusionPath.vp(t, 2, 2)
    edm = generative.DiffusionPath.edm(t)

    assert vp.forward_sde([x]).drift == [-x]
    assert vp.forward_sde([x]).covariance() == [[2]]
    assert vp.probability_flow([x], [-x]).drift == [0]
    reverse = edm.reverse_sde([x], [-x * t], 2, u)
    assert reverse.drift[0].subs({x: 2, u: Fraction(1, 2)}) == -9
    assert reverse.covariance()[0][0].subs({u: Fraction(1, 2)}).without_conditions() == 3
    with pytest.raises(ValueError, match="times must be ordered"):
        edm.transition(2, 1)


def test_ml_generative_local_score_matching_integrands() -> None:
    x = Expr("x")
    model_score = [-x]

    implicit = generative.implicit_score_loss([x], model_score)
    assert implicit.subs({x: 3}) == Fraction(7, 2)
    assert generative.sliced_score_loss([x], model_score, [1]) == implicit
    with pytest.raises(ValueError, match="probes independent of spatial coordinates"):
        generative.sliced_score_loss([x], model_score, [x])


def test_ml_generative_interpolant_reuses_one_noise_draw() -> None:
    t, x = symbols("t x")
    interpolant = generative.StochasticInterpolant.linear(t, [0], [2], t * (1 - t))
    sample, velocity = interpolant.sample_and_velocity([4])
    at_quarter = {t: Fraction(1, 4)}

    assert sample[0].subs(at_quarter) == Fraction(5, 4)
    assert velocity[0].subs(at_quarter) == 4
    assert interpolant.conditional_velocity(sample)[0].subs(at_quarter).as_rational() == 4
    dynamics = interpolant.marginal_dynamics([x], [2], [-x], Fraction(1, 2))
    assert dynamics.drift[0].subs({x: 2}) == 1
    assert dynamics.covariance() == [[1]]


def test_ml_generative_gaussian_transport_exact_pushforward_and_cost() -> None:
    source = generative.Gaussian([1, -2], [[2, 1], [1, 1]])
    target = generative.Gaussian([3, 4], [[5, 7], [7, 10]])
    transport = source.transport_to(target)

    assert transport.linear == [[1, 1], [1, 2]]
    assert transport.offset == [4, 7]
    assert transport.apply([1, -2]) == [3, 4]
    assert transport.squared_cost == 46
    assert source.transport_to_with_witness(target, transport.linear).squared_cost == 46
    with pytest.raises(ValueError, match="does not push the source covariance"):
        source.transport_to_with_witness(target, [[1, 0], [0, 1]])


def test_ml_generative_sinkhorn_scaling_has_exact_residuals_and_certificate() -> None:
    problem = generative.EntropicTransport(
        [[Fraction(1, 6), Fraction(1, 3)]], [1], [Fraction(1, 3), Fraction(2, 3)]
    )
    initial = problem.sinkhorn(0)
    scaled = problem.sinkhorn(1)
    del problem

    assert initial.marginal_residuals().rows == [Fraction(-1, 2)]
    assert initial.marginal_residuals().columns == [Fraction(-1, 6), Fraction(-1, 3)]
    with pytest.raises(ValueError, match="does not have the prescribed marginals"):
        initial.certify_optimality()
    assert scaled.scales() == ([Fraction(2)], [Fraction(1), Fraction(1)])
    assert scaled.coupling() == [[Fraction(1, 3), Fraction(2, 3)]]
    assert scaled.marginal_residuals().is_zero()
    assert scaled.certify_optimality() == Expr("log(2) - 1/2")


def test_ml_generative_mala_reversal_and_ou_stationary_bias() -> None:
    model = generative.OverdampedLangevin(["x"], "t", "x**4/4", 2)
    step = Fraction(1, 2)
    forward = model.mala_transition(from_point=[1], to_point=[2], step=step)
    reverse = model.mala_transition([2], [1], step)

    assert model.diffusion.covariance() == [[4]]
    assert forward.log_hastings_ratio() == Fraction(-57, 16)
    assert reverse.log_hastings_ratio() == Fraction(57, 16)
    assert forward.log_acceptance() == Fraction(-57, 16)
    assert reverse.log_acceptance() == 0
    assert forward.unnormalized_accepted_flux() == reverse.unnormalized_accepted_flux()

    stationarity = generative.OuUlaStationarity(3, Fraction(5, 2), step)
    assert stationarity.target_variance == Fraction(5, 6)
    assert stationarity.stationary_variance == Fraction(10, 3)
    assert stationarity.variance_bias() == Fraction(5, 2)
    with pytest.raises(ValueError, match="stationarity requires"):
        generative.OuUlaStationarity(3, 1, Fraction(2, 3))


def test_ml_finite_laws_exact_losses_and_support() -> None:
    p = info_geom.FiniteLaw(iter([1, 0]))
    q = info_geom.FiniteLaw([Fraction(3, 4), "1/4"])
    assert q.masses == [Fraction(3, 4), Fraction(1, 4)]
    assert p.divergence(q, info_geom.Divergence.CHI_SQUARED) == Expr(Fraction(1, 3))
    assert q.divergence(p, info_geom.Divergence.KULLBACK_LEIBLER) == "positive_infinity"
    assert p.divergence(q, info_geom.Divergence.renyi(1)) == p.divergence(
        q, info_geom.Divergence.KULLBACK_LEIBLER
    )
    assert q.loss(info_geom.ScoringRule.Brier, 0) == Expr(Fraction(1, 8))
    assert p.expected_loss(q, info_geom.ScoringRule.Logarithmic) == "positive_infinity"
    assert p.fisher_rao_distance(p) == Expr(0)
    with pytest.raises(ValueError, match="sum to one"):
        info_geom.FiniteLaw([Fraction(1, 2), Fraction(1, 4)])


def test_ml_minimal_exponential_family_and_natural_gradient() -> None:
    theta = Expr("theta")
    family = info_geom.ExponentialFamily([theta], [(1, [0]), (1, [1])])
    origin = family.at([0])
    half = Expr(Fraction(1, 2))
    assert origin.probabilities() == [half, half]
    assert origin.expectation() == [half]
    assert origin.dual_potential() == -origin.log_partition()
    assert family.natural_gradient([0], [Fraction(3, 2)]) == [Expr(6)]
    assert family.bregman([2], [2]).without_conditions() == Expr(0)
    assert theta in family.fisher_rao_metric()[0][0].free_symbols()
    with pytest.raises(ValueError, match="affinely span"):
        info_geom.ExponentialFamily([theta], [(1, [0]), (1, [0])])


def test_ml_exact_gaussian_privacy_composition() -> None:
    model = info_geom.GaussianDp.from_gaussian_noise(Fraction(3, 5), Fraction(6, 5))
    order = Fraction(5, 2)
    first = model.rdp(order)
    second = info_geom.RdpBound.from_assumed_guarantee(order, Fraction(7, 16))
    assert model.mu_squared == Fraction(1, 4)
    assert first.parameters() == (order, Fraction(5, 16))
    assert first.compose_adaptive(second).parameters() == (order, Fraction(3, 4))
    assert model.tradeoff("-inf") == (Expr(0), Expr(1))
    assert model.tradeoff("+inf") == (Expr(1), Expr(0))
    assert model.poisson_mixture_forward_rdp(2, 0) == Expr(0)
    zero = info_geom.GaussianDp(0).rdp(order)
    amplified = zero.to_approximate_dp(Fraction(1, 10)).amplify_poisson_add_remove(Fraction(1, 2))
    assert amplified.parameters() == (Expr(0), Fraction(1, 20))
    composed = info_geom.GaussianDp.compose_independent(
        [info_geom.GaussianDp(3), info_geom.GaussianDp(4)]
    )
    assert composed.mu_squared == Fraction(25)
    with pytest.raises(ValueError, match="orders must agree"):
        first.compose_adaptive(model.rdp(2))


def test_ml_bimatrix_support_and_correlated_welfare() -> None:
    pennies = info_geom.BimatrixGame([[1, -1], [-1, 1]], [[-1, 1], [1, -1]])
    half = [Fraction(1, 2)] * 2
    equilibria = pennies.nash_support_witnesses(9)
    assert [witness.strategies() for witness in equilibria] == [(half, half)]
    assert pennies.verify_nash(half, half)
    assert not pennies.verify_nash([1, 0], [1, 0])
    with pytest.raises(ValueError, match="exceeds the budget"):
        pennies.nash_support_witnesses(8)

    chicken = info_geom.BimatrixGame([[6, 2], [7, 0]], [[6, 7], [2, 0]])
    joint = chicken.welfare_maximizing_correlated_equilibrium()
    assert joint == [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4), Fraction(0)]
    assert chicken.verify_correlated_equilibrium(joint)


def test_ml_vcg_and_replicator_exact_certificates() -> None:
    reports = info_geom.VcgProfile([[10, 0], [0, 7]])
    outcome = reports.pivot()
    assert outcome.alternative == 0
    assert outcome.payments == [Fraction(7), Fraction(0)]
    assert reports.unilateral_incentive_margin(0, [5, 0]) == Fraction(3)
    assert info_geom.myerson_virtual_value(3, Fraction(3, 4), Fraction(1, 2)) == Fraction(5, 2)

    reference = [Fraction(1, 2)] * 2
    state = [Fraction(3, 4), Fraction(1, 4)]
    game = info_geom.ReplicatorGame([[-1, 0], [0, -1]])
    assert game.field(state) == [Fraction(-3, 32), Fraction(3, 32)]
    assert game.relative_entropy_lyapunov(reference, reference) == (Expr(0), Fraction(0))
    _, derivative = game.relative_entropy_lyapunov(reference, state)
    assert derivative == Fraction(-1, 8)
    update = game.mirror_descent_step(reference, state, 1)
    assert update.potential_change_upper_bound == Fraction(-3, 32)
    stationary = game.mirror_descent_step(reference, reference, 100)
    assert stationary.strategy == [Expr(Fraction(1, 2))] * 2
    assert stationary.potential_change == Expr(0)
    with pytest.raises(ValueError, match="strictly positive"):
        game.mirror_descent_step(reference, state, 0)


def test_ml_matrix_logdet_differential_and_frobenius_adjoint() -> None:
    two = matrix_calc.Dimension.known(2)
    shape = matrix_calc.Shape.square(two)
    x = matrix_calc.MatrixVar("X", shape)
    h = matrix_calc.MatrixVar("H", shape)
    expression = matrix_calc.MatrixExpr.variable(x).logdet()
    direction = matrix_calc.MatrixExpr.variable(h)
    values = matrix_calc.MatrixBindings()
    values.bind(x, [[2, 1], [0, 3]])
    values.bind(h, [[1, 4], [6, -1]])

    tangent = values.evaluate(expression.frechet(x, direction))[0][0]
    gradient = values.evaluate(expression.gradient(x))
    assert tangent.without_conditions() == Expr(Fraction(-5, 6))
    assert [[entry.without_conditions() for entry in row] for row in gradient] == [
        [Expr(Fraction(1, 2)), Expr(0)],
        [Expr(Fraction(-1, 6)), Expr(Fraction(1, 3))],
    ]


def test_ml_matrix_preserves_log_domain_conditions() -> None:
    scalar = matrix_calc.Shape.scalar()
    expression = matrix_calc.MatrixExpr.fill(scalar, "x").logdet()
    values = matrix_calc.MatrixBindings()
    assert values.evaluate(expression)[0][0].conditions
    with pytest.raises(ValueError, match="positive"):
        values.evaluate(matrix_calc.MatrixExpr.fill(scalar, -1).logdet())


def test_ml_matrix_checks_named_extents_and_exact_exponents() -> None:
    n = matrix_calc.Dimension.named("n")
    one = matrix_calc.Dimension.one()
    assert n.product(n).realize({"n": 3}) == 9
    x = matrix_calc.MatrixVar("X", matrix_calc.Shape(n, one))
    y = matrix_calc.MatrixVar("Y", matrix_calc.Shape(n, one))
    matrix = matrix_calc.MatrixExpr.variable(x)
    with pytest.raises(ValueError, match="shapes"):
        matrix.matmul(matrix_calc.MatrixExpr.variable(y))
    with pytest.raises(ValueError, match="positive"):
        matrix_calc.Dimension.known(0)
    with pytest.raises(TypeError, match="rational"):
        matrix.power("x")

    values = matrix_calc.MatrixBindings()
    with pytest.raises(ValueError, match="dimension n"):
        values.bind(x, [[1], [2]])
    values.define_dimension("n", 2)
    values.bind(x, [[1], [2]])
    assert values.evaluate(matrix.power(2)) == [[Expr(1)], [Expr(4)]]
    values.define_dimension("n", 3)
    with pytest.raises(ValueError, match="shapes"):
        values.evaluate(matrix)


def test_ml_tensor_full_contraction_has_rank_zero() -> None:
    one = matrix_calc.Dimension.one()
    three = matrix_calc.Dimension.known(3)
    storage = matrix_calc.MatrixExpr.fill(matrix_calc.Shape(one, three), 2)
    tensor = matrix_calc.TensorExpr.from_matrix([three], storage)
    dot = tensor.contract(tensor, [(0, 0)])
    assert dot.axes == []
    assert matrix_calc.MatrixBindings().evaluate(dot.matrix()) == [[Expr(12)]]
    with pytest.raises(ValueError, match="permutation"):
        tensor.unfold([1], row_axes=1)
    with pytest.raises(ValueError, match="exactly once"):
        tensor.contract(tensor, [(0, 0), (0, 0)])


def test_ml_matrix_attention_and_fisher_are_exact_at_zero_logits() -> None:
    one = matrix_calc.Dimension.one()
    two = matrix_calc.Dimension.known(2)
    column = matrix_calc.Shape(two, one)
    row = matrix_calc.Shape(one, two)
    values_var = matrix_calc.MatrixVar("V", column)
    logits_var = matrix_calc.MatrixVar("L", row)
    query = matrix_calc.MatrixExpr.fill(matrix_calc.Shape.scalar(), 0)
    key = matrix_calc.MatrixExpr.fill(column, 0)
    values = matrix_calc.MatrixBindings()
    values.bind(values_var, [[2], [6]])
    values.bind(logits_var, [[0, 0]])
    output = matrix_calc.scaled_dot_product_attention(
        query, key, matrix_calc.MatrixExpr.variable(values_var)
    )
    assert values.evaluate(output) == [[Expr(4)]]
    common_shift = matrix_calc.MatrixExpr.fill(row, 1)
    fisher = matrix_calc.categorical_fisher_vector_product(
        matrix_calc.MatrixExpr.variable(logits_var), logits_var, common_shift
    )
    assert values.evaluate(fisher) == [[Expr(0), Expr(0)]]


def test_ml_matrix_rotary_equal_angle_preserves_the_dot_product() -> None:
    assert simplify(matrix_calc.rope_relative_score([2, 3], [5, 7], ["a"], ["a"]), full=True) == Expr(31)
    assert [[simplify(e, full=True) for e in row] for row in matrix_calc.rope_rotation([0])] == [
        [Expr(1), Expr(0)],
        [Expr(0), Expr(1)],
    ]
    with pytest.raises(ValueError, match="shapes"):
        matrix_calc.rope_relative_score([2], [5], [0], [0])


def test_ml_matrix_curvature_accepts_a_typed_output_action() -> None:
    shape = matrix_calc.Shape.scalar()
    parameter = matrix_calc.MatrixVar("x", shape)
    output = matrix_calc.MatrixExpr.variable(parameter).scale(2)
    direction = matrix_calc.MatrixExpr.fill(shape, 1)
    result = matrix_calc.pullback_curvature(
        output, parameter, direction, lambda tangent: tangent.scale(3)
    )
    assert matrix_calc.MatrixBindings().evaluate(result) == [[Expr(12)]]

    def invalid_action(_: matrix_calc.MatrixExpr) -> matrix_calc.MatrixExpr:
        raise RuntimeError("action failed")

    with pytest.raises(RuntimeError, match="action failed"):
        matrix_calc.pullback_curvature(output, parameter, direction, invalid_action)


def test_ml_matrix_differentiate_before_resolving_named_extents() -> None:
    shape = matrix_calc.Shape(matrix_calc.Dimension.named("m"), matrix_calc.Dimension.named("n"))
    x = matrix_calc.MatrixVar("X", shape)
    matrix = matrix_calc.MatrixExpr.variable(x)
    gradient = matrix.transpose().matmul(matrix).trace().gradient(x)
    assert gradient.shape == shape

    values = matrix_calc.MatrixBindings()
    values.define_dimension("m", 1)
    values.define_dimension("n", 2)
    values.bind(x, [[3, -2]])
    assert values.evaluate(gradient) == [[Expr(6), Expr(-4)]]


def test_ml_matrix_lora_and_kfac_have_exact_scales() -> None:
    one = matrix_calc.Dimension.one()
    two = matrix_calc.Dimension.known(2)
    left = matrix_calc.MatrixExpr.fill(matrix_calc.Shape(two, one), 3)
    right = matrix_calc.MatrixExpr.fill(matrix_calc.Shape(one, two), 2)
    identity = matrix_calc.MatrixExpr.identity(two)
    effective = matrix_calc.lora_weight(identity, left, right, Fraction(1, 2))
    block = matrix_calc.kfac_block(right, right.scale(2))

    values = matrix_calc.MatrixBindings()
    assert values.evaluate(effective) == [[Expr(4), Expr(3)], [Expr(3), Expr(4)]]
    assert values.evaluate(block) == [[Expr(64)] * 4 for _ in range(4)]


def test_ml_optim_exact_distance_rate_and_coercion() -> None:
    smooth = optim.SmoothClass("1", Fraction(3))
    assert smooth.strong_convexity() == 1
    assert smooth.smoothness() == 3
    assert smooth.optimal_gradient_distance_step() == (Fraction(1, 2), Fraction(1, 2))
    factor = smooth.gradient_distance_factor(Expr("1/4"))
    assert isinstance(factor, Fraction)
    assert factor == Fraction(3, 4)
    with pytest.raises(TypeError, match="unconditional exact rational"):
        smooth.gradient_distance_factor(Expr("step"))
    with pytest.raises(ValueError, match="0 <= mu <= L"):
        optim.SmoothClass(4, 3)


def test_ml_optim_pep_sharp_certificate_and_primal_witness() -> None:
    step, sdp, proof = optim.PepSdp.optimal_one_step_gradient_objective(Fraction(5, 2), 1)
    assert step == Fraction(3, 5)
    assert proof.bound() == Fraction(5, 16)
    assert sdp.verify_upper_bound(proof)

    basis = [Fraction(1), Fraction(5, 2), Fraction(-5, 4)]
    gram = ((x * y for y in basis) for x in basis)
    assert sdp.evaluate_feasible(gram, [Fraction(5, 4), Fraction(5, 16)]) == proof.bound()
    assert sdp.symbolic_gram()[0][1] == sdp.symbolic_gram()[1][0]
    assert sdp.evaluate_feasible([[0, 0, 0], [0, -1, 0], [0, 0, 0]], [0, 0]) is None
    with pytest.raises(ValueError, match="one finite multiplier per inequality"):
        sdp.verify_upper_bound(optim.PepUpperBound(proof.bound(), []))


def test_ml_optim_pep_named_method_and_explicit_rows_agree() -> None:
    smooth = optim.SmoothClass(0, 3)
    step = Fraction(1, 3)
    named = optim.PepSdp.for_method(
        smooth, optim.FixedStepMethod.gradient_descent(step), 1, 1, "squared_gradient"
    )
    explicit = optim.PepSdp.from_fixed_steps(smooth, [[step]], 1, "squared_gradient")
    assert named.objective() == explicit.objective()
    assert named.inequalities() == explicit.inequalities()


def test_ml_optim_descent_and_local_sgd_certificates() -> None:
    decrease, terms = optim.gradient_descent(3, Fraction(1, 2)).decomposition()
    point = {"f_x": 6, "f_next": Fraction(3, 2), "norm_g_squared": 36}
    assert decrease.subs(point).is_zero()
    assert len(terms) == 1 and terms[0].subs(point).is_zero()

    heavy_ball = optim.heavy_ball_quadratic(1, 9)
    assert [value.as_rational() for value in heavy_ball.parameters()] == [Fraction(1, 4), Fraction(1, 4)]
    assert heavy_ball.spectral_radius().as_rational() == Fraction(1, 2)

    local = optim.local_sgd_quadratic(1, Fraction(3, 2), local_steps=1, workers=2)
    mean, second = local.conditional_moments(2, 1)
    assert (mean.as_rational(), second.as_rational()) == (-1, Fraction(17, 8))


def test_ml_optim_backward_analysis_preserves_step_and_sde_contracts() -> None:
    assert optim.implicit_regularizer("x^2", ["x"]) == Expr("x^2")
    corrected = optim.modified_objective("x^2", ["x"], "h")
    assert "symrs::math::real_positive(h)" in corrected.conditions
    assert optim.modified_gradient_flow("x^2", ["x"], Fraction(1, 4)) == [Expr("-5/2*x")]
    with pytest.raises(ValueError, match="independent of state and time"):
        optim.modified_objective("x^2", ["x"], "x")
    with pytest.raises(ValueError, match="Euler multiplier"):
        optim.quadratic_flow_rate(2, Fraction(1, 2))

    diffusion = optim.modified_sgd("x^2", ["x"], Fraction(1, 4), "t", [[2]])
    assert diffusion.drift == [Expr("-5/2*x")]
    assert diffusion.covariance()[0][0].as_rational() == 1


def test_ml_rl_finite_bellman_occupancy_and_policy_gradients() -> None:
    mdp = rl.FiniteMdp(
        [[rl.Action(1, [1, 0]), rl.Action(2, [0, 1])], [rl.Action(3, [0, 1])]], "1/2"
    )
    policy = [[Fraction(1, 2), Fraction(1, 2)], [Fraction(1)]]
    initial = [1, 0]
    evaluation = mdp.evaluate(iter(policy))
    assert evaluation.values() == [4, 6]
    assert evaluation.action_values() == [[3, 5], [6]]
    assert evaluation.advantages() == [[-1, 1], [0]]
    assert mdp.policy_backup(policy, evaluation.values()) == evaluation.values()
    assert mdp.discounted_occupancy(policy, initial) == [Fraction(2, 3), Fraction(1, 3)]
    assert mdp.discounted_state_action_occupancy(policy, initial) == [
        [Fraction(1, 3), Fraction(1, 3)],
        [Fraction(1, 3)],
    ]

    actions, optimum = mdp.optimize()
    assert actions == [1, 0]
    assert mdp.optimality_backup(optimum.values()) == [5, 6]
    assert mdp.performance_difference(policy, [[0, 1], [1]], initial) == 1
    assert mdp.policy_gradient(policy, [[-1, 1], [0]], initial) == Fraction(8, 3)
    assert mdp.softmax_policy_gradient(policy, initial) == [[Fraction(-2, 3), Fraction(2, 3)], [0]]
    with pytest.raises(ValueError, match="strictly positive action probabilities"):
        mdp.softmax_policy_gradient([[0, 1], [1]], initial)


def test_ml_rl_symbolic_bellman_exposes_hypotheses_and_guarded_values() -> None:
    gamma = Expr("g")
    mdp = rl.SymbolicFiniteMdp([[rl.SymbolicAction(3, [1])]], gamma)
    evaluation = mdp.evaluate([[1]])
    values = evaluation.values()
    assert ("nonnegative", gamma, None) in values.hypotheses()
    assert ("positive", 1 - gamma, None) in values.hypotheses()
    assert any(name == "nonzero" for name, _ in values.domain_conditions())
    state_value = values.states()[0]
    assert state_value.conditions
    assert state_value.subs({gamma: Fraction(1, 2)}).as_rational() == 6
    assert values.actions() == [[state_value]]
    occupancy = evaluation.discounted_occupancy([1])
    assert occupancy.states()[0].subs({gamma: Fraction(1, 2)}).as_rational() == 1
    with pytest.raises(ValueError, match="policy row"):
        mdp.evaluate([[2]])


def test_ml_rl_bandit_divergence_and_asymptotic_bound() -> None:
    point_mass = [0, 1]
    reference = [Fraction(1, 2), Fraction(1, 2)]
    assert rl.discrete_kl(point_mass, reference) == Expr("log(2)")
    assert rl.discrete_kl(reference, point_mass) is None
    assert rl.total_variation(point_mass, reference) == Fraction(1, 2)
    assert rl.pinsker_kl_lower_bound(point_mass, reference) == Fraction(1, 2)
    bound = rl.bernoulli_lai_robbins(0, Fraction(1, 2))
    coefficient = Expr("log(2)") ** -1
    assert bound.pulls_per_log_rounds() == coefficient
    assert bound.regret_per_log_rounds() == Fraction(1, 2) * coefficient


def test_ml_rl_trajectory_targets_and_importance_weights() -> None:
    half = Fraction(1, 2)
    assert rl.reinforce(half, [rl.ScoreStep(2, 1, [2]), rl.ScoreStep(3, 0, [-1])]) == [
        Fraction(7, 2)
    ]
    assert rl.generalized_advantage(half, half, [2, 3], [1, 2, 4]) == [Fraction(11, 4), 3]
    assert rl.optimal_variance_baseline([Fraction(1, 3), Fraction(2, 3)], [[2], [-1]], [1, 7]) == 3

    first = rl.ActionRatio([1, 0], [half, half], 0)
    second = rl.ActionRatio([Fraction(1, 4), Fraction(3, 4)], [half, half], 0)
    estimates = rl.importance_sampled_returns(half, [2, 3], [first, second])
    assert estimates.trajectory() == Fraction(7, 2)
    assert estimates.per_decision() == Fraction(11, 2)
    steps = [rl.RetraceStep(2, 1, 2, first), rl.RetraceStep(3, 2, 4, second)]
    assert rl.retrace_targets(half, half, steps) == [Fraction(27, 8), 5]
    with pytest.raises(ValueError, match="does not cover"):
        rl.ActionRatio([half, half], [1, 0], 0)


def test_ml_rl_preference_objectives_and_policy_support() -> None:
    score = Expr("score")
    fit = rl.bradley_terry([score, 0], [(0, 1)], 2)
    loss, (chosen, rejected) = rl.dpo_loss(score, 0, Fraction(1, 2))
    assert loss == -fit.log_likelihood
    assert [chosen, rejected] == [-value for value in fit.score_gradient]
    loss, (chosen, rejected) = rl.ipo_loss(Fraction(3, 4), 0, 2)
    assert [value.as_rational() for value in (loss, chosen, rejected)] == [Fraction(1, 4), 1, -1]
    loss, derivative = rl.kto_loss(Fraction(1, 3), Fraction(1, 3), "desirable", 3, 2)
    assert (loss.as_rational(), derivative.as_rational()) == (1, Fraction(-3, 2))

    problem = rl.FiniteRewardProblem(
        [-5, -5, 10], [Fraction(2, 3), Fraction(1, 3), 0], Fraction(4, 3)
    )
    assert [value.as_rational() for value in problem.kl_optimum()] == [Fraction(2, 3), Fraction(1, 3), 0]
    optimum = problem.pearson_optimum()
    assert optimum.policy == [Fraction(2, 3), Fraction(1, 3), 0]
    assert optimum.multiplier == -5


def test_ml_rl_grpo_clips_in_the_advantage_direction() -> None:
    positive = rl.GrpoSample(1, [rl.GrpoToken(ratio, 1) for ratio in ("3/2", "1/2", "6/5")])
    negative = rl.GrpoSample(-1, [rl.GrpoToken(ratio, 1) for ratio in ("1/2", "3/2")])
    loss, gradient = rl.grpo_loss([positive, negative], Fraction(1, 5), 0)
    assert loss.as_rational() == Fraction(11, 120)
    assert [[term.as_rational() for term in row] for row in gradient] == [
        [0, Fraction(-1, 12), Fraction(-1, 5)],
        [0, Fraction(3, 8)],
    ]


def test_ml_rl_hjb_uses_ito_generator_for_stratonovich_actions() -> None:
    action = rl.HjbAction(["t"], [["x"]], 3, convention="stratonovich")
    model = rl.FiniteActionHjb(["x"], "t", 2, [action])
    residual = model.residual("t^2+x^2")
    expected_action = Expr("3+2*t*x+2*x^2")
    expected_residual = Expr("3+2*t*x+2*t-2*t^2")
    assert (residual.action_candidates()[0] - expected_action).expand().is_zero()
    assert (residual.hard() - expected_residual).expand().is_zero()
    assert (residual.soft(5) - expected_residual).expand().is_zero()
    with pytest.raises(ValueError, match="temperature must be a positive rational"):
        residual.soft(0)


def test_ml_rl_entropy_lqr_certifies_shifted_riccati_and_gaussian() -> None:
    problem = rl.EntropyLqr([[4]], [[1]], ([[3]], [[1]]), [["sigma", 1]], discount=6, temperature=3)
    solution = problem.solve()
    assert solution.riccati_matrix()[0][0].as_rational() == 3
    assert solution.mean([["x"]]) == [[Expr("-3*x")]]
    assert solution.control_covariance()[0][0].as_rational() == Fraction(3, 2)
    certified = problem.certify_candidate([[3]])
    assert certified.value_offset() == solution.value_offset()
    with pytest.raises(ValueError, match="not unconditionally certified"):
        problem.certify_candidate([[-1]])


def test_ml_rmt_noncrossing_lattice_and_lazy_enumeration() -> None:
    partitions = rmt.NonCrossingPartition.enumerate(4)
    assert iter(partitions) is partitions
    greatest = next(partitions)
    remaining = list(partitions)
    least = remaining[-1]

    assert len({greatest, *remaining}) == 14
    assert greatest.blocks() == [[0, 1, 2, 3]]
    assert least.blocks() == [[0], [1], [2], [3]]
    assert least.refines(greatest)
    assert greatest.kreweras_complement() == least
    assert least.mobius_to(greatest) == -5
    left = rmt.NonCrossingPartition.from_blocks(4, [[1, 0], [2], [3]])
    right = rmt.NonCrossingPartition.from_blocks(4, [[0], [2, 1], [3]])
    assert left.meet(right) == least
    assert left.join(right) == rmt.NonCrossingPartition.from_blocks(4, [[0, 1, 2], [3]])
    with pytest.raises(ValueError, match="cross"):
        rmt.NonCrossingPartition.from_blocks(4, [[0, 2], [1, 3]])


def test_ml_rmt_free_transforms_and_convolutions() -> None:
    semicircle = rmt.Moments.from_free_cumulants([0, 1, 0, 0, 0, 0])
    doubled = semicircle.free_additive_convolution(semicircle)
    assert doubled.free_cumulants() == [Expr(n) for n in (0, 2, 0, 0, 0, 0)]
    assert doubled.coefficients() == [Expr(n) for n in (0, 2, 0, 8, 0, 40)]
    unit_mp = rmt.Moments.from_free_cumulants(1 for _ in range(5))
    product = unit_mp.free_multiplicative_convolution(unit_mp)
    assert product.coefficients() == [Expr(n) for n in (1, 3, 12, 55, 273)]
    assert product.s_transform().coefficients() == [Expr(n) for n in (1, -2, 3, -4, 5)]

    a, b, z = symbols("rmt_a", "rmt_b", "rmt_z")
    prefix = rmt.Moments.from_coefficients([a, b])
    assert prefix.r_transform().truncation_polynomial(z) == a + z * (b - a**2)
    assert prefix.s_transform().coefficients()[0] == a**-1
    assert prefix.s_transform().coefficients()[1].conditions
    with pytest.raises(ValueError, match="zero first moment"):
        semicircle.s_transform()


def test_ml_rmt_spectral_residuals_and_ridge_risk() -> None:
    mp = rmt.SpectralLaw.marchenko_pastur(Fraction(2, 3))
    equivalent = rmt.SpectralLaw.free_poisson(Fraction(3, 2), Fraction(2, 3))
    assert mp.stieltjes_residual(3, Fraction(1, 2)) == Expr(Fraction(-1, 6))
    assert equivalent.stieltjes_residual(3, Fraction(1, 2)) == Expr(Fraction(-1, 6))
    with pytest.raises(ValueError, match="factors; limit"):
        rmt.SpectralLaw.ginibre_product(rmt.MAX_GINIBRE_FACTORS + 1)
    with pytest.raises(TypeError, match="unconditional exact rational"):
        rmt.SpectralLaw.semicircle("rmt_symbolic_variance")

    result = rmt.isotropic_ridge_limit(2, Fraction(3, 2), 14, 7)
    assert result.stieltjes == Expr(Fraction(1, 2))
    assert result.stieltjes_derivative == Expr(Fraction(2, 7))
    assert result.risk.squared_bias == Expr(9)
    assert result.risk.variance == Expr(1)
    assert result.risk.total() == Expr(10)


def test_ml_rmt_exact_gaussian_activation_and_feature_limits() -> None:
    t = Expr("rmt_activation_t")
    activation = rmt.GaussianActivation.from_polynomial(t**3 + 3 * t**2 - t)
    assert activation.mean == Fraction(3)
    assert activation.linear_coefficient == Fraction(2)
    assert activation.residual_variance == Fraction(24)
    assert not activation.has_no_quadratic_hermite_term()
    assert activation.centered_covariance(Fraction(-1, 2)) == Expr(Fraction(7, 4))
    with pytest.raises(ValueError, match="correlation"):
        activation.centered_covariance(Fraction(11, 10))

    cubic = rmt.GaussianActivation.from_polynomial(t**3 - 3 * t)
    surrogate = cubic.isotropic_gaussian_surrogate_limit(1, 3, 4, 2)
    linear_and_cubic = rmt.GaussianActivation.from_polynomial(t**3 - 2 * t)
    orthonormal = linear_and_cubic.orthonormal_projection_ridge_limit(1, Fraction(7, 2), 4, 2)
    for risk in (surrogate, orthonormal):
        assert risk.squared_bias == Expr(4)
        assert risk.variance == Expr(2)


def test_ml_rmt_conditional_random_feature_risk_uses_the_selected_test_law() -> None:
    activation = rmt.GaussianActivation.from_polynomial("rmt_t^3 - 2*rmt_t")
    directions = [[1, 0], [Fraction(3, 5), Fraction(4, 5)]]
    teacher = [[1], [2]]
    nonlinear = rmt.FeatureTestLaw.Nonlinear
    surrogate = rmt.FeatureTestLaw.GaussianSurrogate
    actual_cov = rmt.random_feature_test_covariance(activation, directions, teacher, nonlinear)
    surrogate_cov = rmt.random_feature_test_covariance(activation, directions, teacher, surrogate)
    assert actual_cov[0][0] == surrogate_cov[0][0] == Expr(7)
    assert actual_cov[0][1] == Expr(Fraction(237, 125))
    assert surrogate_cov[0][1] == Expr(Fraction(3, 5))

    sample = ([[1, 1]], [[-2]])
    actual_risk = rmt.random_feature_ridge_risk(
        activation, directions, teacher, sample, 1, 1, nonlinear
    )
    surrogate_risk = rmt.random_feature_ridge_risk(
        activation, directions, teacher, sample, 1, 1, surrogate
    )
    assert surrogate_risk.squared_bias == Expr(Fraction(721, 45))
    assert surrogate_risk.variance == Expr(Fraction(76, 45))
    assert actual_risk.squared_bias == Expr(Fraction(19321, 1125))
    assert actual_risk.variance == Expr(Fraction(2224, 1125))
    assert actual_risk.squared_bias - surrogate_risk.squared_bias == Expr(Fraction(144, 125))
    assert actual_risk.variance - surrogate_risk.variance == Expr(Fraction(36, 125))


def test_ml_scaling_abc_analysis_and_pinned_synthesis() -> None:
    layer = scaling.LayerExponents
    parameters = scaling.AbcParameters(
        [layer(Fraction(-1, 2), Fraction(1, 2)), layer(0, Fraction(1, 2))],
        layer(Fraction(1, 2), Fraction(1, 2)),
        0,
    )
    analysis = parameters.analyze()
    assert parameters.hidden_depth == 2
    assert analysis.regime == scaling.AbcRegime.FeatureLearning
    assert analysis.is_maximal_update()
    assert analysis.hidden[0].initial_preactivation == Fraction(0)
    assert analysis.readout.initial_rms == Fraction(1, 2)
    assert analysis.readout.feature_update == Fraction(0)

    learning_rate = scaling.AbcExponent.learning_rate()
    a_readout = scaling.AbcExponent.multiplier(scaling.WeightMatrix.readout())
    goal = scaling.AbcGoal.MaximalUpdate
    solved = scaling.solve_abc(3, goal, [(learning_rate, Fraction(3, 5))])
    assert solved is not None
    assert solved.exponent(a_readout) == Fraction(1, 5)
    assert solved.exponent(learning_rate) == Fraction(3, 5)
    assert solved.analyze().is_maximal_update()
    assert scaling.solve_abc(3, goal, [(learning_rate, 0), (learning_rate, 1)]) is None


def test_ml_scaling_tiled_attention_verifies_the_exact_masked_polynomials() -> None:
    logits = [Fraction(1, 3), Fraction(-1, 6), Fraction(5, 6), Fraction(5, 6), None, Fraction(1, 3)]
    values = [[Fraction(1, 2)], [7], [3], [-3], ["ignored"], [Fraction(3, 2)]]
    certificate = scaling.verify_tiled_attention(logits, values, [[1], [5, 0], [2, 3], [4]])
    assert certificate is not None
    assert certificate.maximum == Fraction(5, 6)
    assert certificate.exponential_step == Fraction(1, 2)
    t = Expr("flash_attention_t")
    assert certificate.polynomial_ratio() == ([2 * t + 7 * t**2], 2 + 2 * t + t**2)
    assert scaling.verify_tiled_attention([None], [["ignored"]], [[0]]) is None
    with pytest.raises(ValueError, match="more than once"):
        scaling.verify_tiled_attention(logits, values, [[1], [5, 0], [2, 3], [4, 4]])


def test_ml_scaling_attention_preserves_the_learned_score_tangent() -> None:
    query = scaling.Kernel([[2, 1], [1, 3]], [[5, 2], [2, 5]])
    key = scaling.Kernel([[1, 1], [1, 1]], [[1, 0], [0, 1]])
    value = scaling.Kernel([[4, 0], [0, 8]], [[2, 0], [0, 6]])
    identity = scaling.Affine(scaling.Parameter.frozen(1), scaling.Parameter.frozen(0))
    output = scaling.Affine(scaling.Parameter.frozen(2), scaling.Parameter.trainable(3))
    mask = [[True, True], [True, True]]
    learned = scaling.learned_attention(query, key, value, mask, output)
    frozen = value.frozen_attention(mask, identity, output)
    assert learned.nngp == frozen.nngp == [[Expr(9), Expr(9)], [Expr(9), Expr(9)]]
    assert learned.ntk == [[Expr(13), Expr(10)], [Expr(10), Expr(16)]]
    assert frozen.ntk == [[Expr(7), Expr(7)], [Expr(7), Expr(7)]]
    zero = scaling.Kernel([[0]], [[2]]).activate(scaling.Activation.Relu)
    assert zero.nngp == zero.ntk == [[Expr(0)]]


def test_ml_scaling_learned_attention_decodes_a_singular_gaussian_functional() -> None:
    query = scaling.Kernel([[1, 1], [1, 1]], [[1, 0], [0, 1]])
    key = scaling.Kernel([[1, 0], [0, 4]], [[1, 0], [0, 1]])
    value = scaling.Kernel([[2, 1], [1, 3]], [[1, 0], [0, 1]])
    identity = scaling.Affine(scaling.Parameter.frozen(1), scaling.Parameter.frozen(0))
    learned = scaling.learned_attention(query, key, value, [[True, True], [True, True]], identity)
    functional = scaling.GaussianExpectation.from_expr(learned.nngp[0][1])
    assert functional is not None
    assert len(functional.coordinates) == 4
    assert functional.covariance == [
        Expr(i) for i in (1, 0, 1, 0, 0, 4, 0, 4, 1, 0, 1, 0, 0, 4, 0, 4)
    ]
    assert functional.integrand.free_symbols() == []
    u, v = symbols("ml_scaling_u", "ml_scaling_v")
    factor = [[1, 0], [0, 2], [1, 0], [0, 2]]
    pulled = functional.pullback(factor, [u, v])
    e_u, e_2v = func("exp", u), func("exp", 2 * v)
    inverse = (e_u + e_2v) ** -1
    a, b = e_u * inverse, e_2v * inverse
    expected = a * (2 * a + b) + b * (a + 3 * b)
    assert pulled.without_conditions() == expected.without_conditions()
    with pytest.raises(ValueError, match="Gaussian factor shape"):
        functional.pullback(factor, [u])


def test_ml_scaling_roofline_distinguishes_rank_and_replica_work() -> None:
    run = scaling.TrainingRun(
        (4, 4, 8, 2),
        (4, 1, 3),
        2,
        tensor_parallel=2,
        pipeline_parallel=2,
        sequence_parallel=True,
    )
    costs = run.costs()
    rank = costs.rank_microbatch(0)
    assert rank.forward.flops == Expr(1312)
    assert rank.backward.hbm_write_bytes == Expr(768)
    assert rank.tensor_per_phase.all_gather_calls == Expr(4)
    assert rank.tensor_per_phase.bytes_per_direction == Expr(128)
    assert rank.pipeline_forward.sent_bytes == Expr(16)
    assert rank.pipeline_backward.received_bytes == Expr(16)
    step = costs.global_step()
    assert step.forward.flops == Expr(15_744)
    assert step.pipeline_forward.sent_bytes == Expr(96)
    assert step.pipeline_forward.received_bytes == Expr(96)
    pred = costs.ideal_overlap(scaling.Rates(1024, 1024, 1))
    assert pred.forward.network == Expr(144)
    assert pred.bubble_fraction == Expr(Fraction(1, 4))
    assert pred.step_seconds == Expr(1152)
    with pytest.raises(ValueError, match="stage 2 is outside"):
        costs.rank_microbatch(2)
