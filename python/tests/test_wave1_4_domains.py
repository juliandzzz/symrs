"""Exact computations and Jupyter displays for Waves 1-4 domain bindings."""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
from symrs import Expr, crypto, diffgeom, hep, logic, parse, stats, tcs


def _fraction(value: Expr) -> Fraction:
    parts = value.as_rational()
    assert parts is not None, str(value)
    return Fraction(*parts)


def test_discrete_markov_classes_and_chapman_kolmogorov() -> None:
    chain = stats.MarkovChain([[0, 1], [1, 0]])
    assert chain.classes() == [([0, 1], True, 2)]
    assert [_fraction(v) for v in chain.stationary_distribution()] == [Fraction(1, 2)] * 2
    assert [[_fraction(v) for v in row] for row in chain.transition_matrix(2)] == [[1, 0], [0, 1]]
    assert "bmatrix" in chain._repr_latex_()
    assert "Communicating classes" in chain._repr_html_()
    diagram = chain._repr_svg_()
    assert diagram is not None and "<svg" in diagram


def test_absorbing_markov_chain_with_unreachable_target() -> None:
    chain = stats.MarkovChain([[0, Fraction(1, 4), Fraction(3, 4)], [0, 1, 0], [0, 0, 1]])
    transient, absorbing, probabilities = chain.absorption_probabilities()
    assert transient == [0] and absorbing == [1, 2]
    assert [_fraction(v) for v in probabilities[0]] == [Fraction(1, 4), Fraction(3, 4)]
    assert chain.hitting_times(1)[0] is None
    assert len(chain.stationary_distributions()) == 2
    with pytest.raises(ValueError, match="no unique stationary law"):
        chain.stationary_distribution()


def test_generator_stationarity_and_mean_passage_time() -> None:
    chain = stats.Ctmc([[-2, 2], [3, -3]])
    assert chain.classes() == [([0, 1], True, 2)]
    assert [_fraction(v) for v in chain.stationary_distribution()] == [
        Fraction(3, 5),
        Fraction(2, 5),
    ]
    hitting = chain.hitting_times(1)[0]
    assert hitting is not None and _fraction(hitting) == Fraction(1, 2)
    transition = chain.transition_matrix("t")
    at_zero = [[_fraction(x.subs({"t": 0}).simplify()) for x in row] for row in transition]
    assert at_zero == [[1, 0], [0, 1]]
    with pytest.raises(ValueError, match="does not sum"):
        stats.Ctmc([[-1, 2], [3, -3]])


def test_symbolic_likelihood_score_information_and_tests() -> None:
    likelihood = stats.log_likelihood("-(x-mu)^2/2", "x", [0, 2, 4])
    score = stats.score(likelihood, ["mu"])
    assert _fraction(score[0].subs({"mu": 2})) == 0
    information = stats.observed_fisher_information(likelihood, ["mu"])
    assert _fraction(information[0][0]) == 3
    assert _fraction(stats.cramer_rao_bound(information)[0][0]) == Fraction(1, 3)
    assert _fraction(stats.likelihood_ratio_statistic(-1, -3)) == 4
    assert _fraction(stats.wald_statistic([2], [[4]])) == 1


def test_expected_fisher_information_preserves_python_callback_errors() -> None:
    info = stats.expected_fisher_information("-(x-mu)^2/2", "x", ["mu"], 5, lambda term: term)
    assert _fraction(info[0][0]) == 5

    def fail(_term: Expr) -> Expr:
        raise RuntimeError("could not integrate the model")

    with pytest.raises(RuntimeError, match="could not integrate"):
        stats.expected_fisher_information("-(x-mu)^2/2", "x", ["mu"], 5, fail)


def test_linear_regression_mle_uses_sample_size_not_residual_degrees_of_freedom() -> None:
    coefficients, variance = stats.linear_regression_mle([[1], [1], [1]], [1, 2, 3])
    assert [_fraction(c) for c in coefficients] == [2]
    assert _fraction(variance) == Fraction(2, 3)


def test_mle_sufficient_statistics_glm_and_order_statistics() -> None:
    fitted = stats.poisson_mle([0, 2, 4])
    assert _fraction(fitted.mean()) == 2
    factorization = stats.sufficient_factorization(fitted, [0, 2, 4], ["eta"])
    assert [_fraction(v) for v in factorization.statistics] == [6]
    assert "eta" in factorization._repr_latex_()
    family = stats.GlmFamily.gaussian()
    assert _fraction(family.canonical_link(3)) == 3
    assert _fraction(family.deviance([1, 3], [2, 2])) == 2
    law = stats.Distribution.bernoulli(Fraction(1, 2))
    cdf = stats.order_statistic_cdf(law, 2, 2, 0)
    assert isinstance(cdf, Expr) and _fraction(cdf) == Fraction(1, 4)


def test_cramer_gaertner_ellis_and_sanov_at_exact_arguments() -> None:
    cgf = stats.CumulantGeneratingFunction.from_distribution(stats.Distribution.normal(0, 1), "t")
    assert _fraction(cgf.at(0)) == 0
    cramer = cgf.cramer_rate(2)
    ellis = stats.gartner_ellis_rate(cgf, 2)
    assert isinstance(cramer, Expr) and _fraction(cramer) == 2
    assert isinstance(ellis, Expr) and _fraction(ellis) == 2
    assert _fraction(stats.sanov_rate([Fraction(1, 2)] * 2, [Fraction(1, 2)] * 2)) == 0
    assert "Cumulant generating function" in cgf._repr_html_()


def test_hamiltonian_evolution_and_lie_poisson_casimir() -> None:
    chart = diffgeom.Chart(["q", "p"])
    omega = diffgeom.SymplecticForm.canonical(chart)
    hamiltonian = "(q^2+p^2)/2"
    q_dot, p_dot = omega.hamiltonian_vector_field(hamiltonian)
    assert _fraction(q_dot.subs({"p": 4})) == 4
    assert _fraction(p_dot.subs({"q": 3})) == -3
    assert _fraction(omega.poisson_bivector.bracket("q", "p")) == 1
    assert "omega" in omega._repr_latex_()
    poisson = diffgeom.PoissonBivector.so3(diffgeom.Chart(["x", "y", "z"]))
    assert poisson.bracket("x", "y") == parse("z")
    assert _fraction(poisson.bracket("x^2+y^2+z^2", "x")) == 0


def test_contact_reeb_and_gauge_instanton() -> None:
    chart = diffgeom.Chart(["x", "y", "z"])
    alpha = diffgeom.DifferentialForm(chart, 1, {(2,): 1, (1,): "x"})
    reeb = diffgeom.ContactForm(alpha).reeb_vector_field()
    assert [_fraction(v) for v in reeb] == [0, 0, 1]
    chart4 = diffgeom.Chart(["x", "y", "z", "w"])
    metric = diffgeom.MetricTensor(chart4, [[int(i == j) for j in range(4)] for i in range(4)])
    potential = diffgeom.DifferentialForm(chart4, 1, {(1,): "x", (3,): "z"})
    gauge = diffgeom.GaugeConnection(diffgeom.MatrixForm([[potential]]))
    assert _fraction(gauge.curvature().entry(0, 0).coefficient([0, 1])) == 1
    assert gauge.bianchi_residual().is_zero()
    assert gauge.yang_mills_residual(metric).is_zero()
    assert gauge.self_duality_residual(metric).is_zero()
    assert not gauge.self_duality_residual(metric, anti=True).is_zero()
    assert "Gauge connection" in gauge._repr_html_()


def test_nonabelian_gauge_curvature_and_maurer_cartan() -> None:
    chart = diffgeom.Chart(["x", "y"])
    dx = diffgeom.DifferentialForm(chart, 1, {(0,): 1})
    dy = diffgeom.DifferentialForm(chart, 1, {(1,): 1})
    zero = diffgeom.DifferentialForm(chart, 1)
    connection = diffgeom.GaugeConnection(diffgeom.MatrixForm([[zero, dx], [dy, zero]]))
    assert _fraction(connection.curvature().entry(0, 0).coefficient([0, 1])) == 1
    assert _fraction(connection.curvature().entry(1, 1).coefficient([0, 1])) == -1
    g = diffgeom.GaugeTransform.from_functions(chart, [[1, "x"], [0, 1]])
    theta = diffgeom.maurer_cartan_form(g, "left")
    assert _fraction(theta.entry(0, 1).coefficient([0])) == 1
    assert diffgeom.maurer_cartan_residual(g, "left").is_zero()
    assert diffgeom.maurer_cartan_residual(g, "right").is_zero()


def test_moment_map_validates_and_reduces_the_level_to_a_point() -> None:
    ambient = diffgeom.Chart(["q", "p"])
    omega = diffgeom.SymplecticForm.canonical(ambient)
    target = diffgeom.PoissonBivector(diffgeom.Chart(["a"]), [])
    moment = diffgeom.MomentMap(omega, target, ["p"])
    inclusion = diffgeom.ChartMap(diffgeom.Chart(["t"]), ambient, ["t", 7])
    reduction = moment.reduce_to_point([7], inclusion)
    assert reduction.level_form.is_zero() and reduction.projection_minor is None
    assert "Marsden" in reduction._repr_html_()


def test_flat_parallel_transport_and_jacobi_equations() -> None:
    chart = diffgeom.Chart(["x", "y"])
    connection = diffgeom.MetricTensor(chart, [[1, 0], [0, 1]]).connection()
    parallel = diffgeom.parallel_transport_equations(connection, "t", ["t", 0], ["t^2", "t"])
    assert [_fraction(v.subs({"t": 3})) for v in parallel] == [6, 1]
    jacobi = diffgeom.jacobi_equations(connection, "t", ["t", 0], ["t^2", "t"])
    assert [_fraction(v) for v in jacobi] == [2, 0]


def test_first_order_normal_forms_proofs_and_finite_witness() -> None:
    fol = logic.fol
    formula = fol.FolFormula
    term = fol.FolTerm
    x = term.variable("x")
    a = term.constant("a")
    assumption = formula.forall("x", formula.predicate("P", [x]))
    goal = formula.predicate("P", [a])
    assert not assumption.to_pnf().free_variables()
    assert "forall" in assumption._repr_latex_()
    proof = fol.prove_by_resolution([assumption], goal)
    assert proof.status == "refuted" and proof.steps
    assert "First-order proof search" in proof._repr_html_()
    assert fol.prove_by_tableau([assumption], goal).status == "closed"
    existential = formula.exists("x", formula.predicate("P", [x]))
    clauses = existential.skolemize().clauses()
    assert fol.herbrand_universe(clauses) and fol.herbrand_expansion(clauses)
    witness = fol.find_finite_model(existential)
    assert witness is not None and witness.domain_size == 1 and witness.satisfies(existential)


def test_temporal_operators_and_concrete_ltl_lasso() -> None:
    temporal = logic.temporal
    model = temporal.KripkeStructure([[], ["p"]], [0], [(0, 0), (0, 1), (1, 1)])
    p_ctl = temporal.CtlFormula.atom("p")
    assert temporal.check_ctl(model, temporal.CtlFormula.ef(p_ctl)).satisfying == [0, 1]
    assert temporal.check_ctl(model, temporal.CtlFormula.af(p_ctl)).satisfying == [1]
    p_ltl = temporal.LtlFormula.atom("p")
    eventual = temporal.LtlFormula.eventually(p_ltl)
    lasso = temporal.check_ltl(model, eventual)
    assert lasso is not None and lasso.cycle == [0]
    assert "Counterexample lasso" in lasso._repr_html_()
    automaton = temporal.BuchiAutomaton.from_ltl(eventual)
    assert automaton.initial_states and automaton.accepting_sets
    p_mu = temporal.MuFormula.atom("p")
    ref = temporal.MuFormula.variable("X")
    reach = temporal.MuFormula.mu(
        "X", temporal.MuFormula.disjunction(p_mu, temporal.MuFormula.diamond(ref))
    )
    assert temporal.eval_mu_calculus(model, reach) == [0, 1]
    display = model._repr_svg_()
    assert display is not None and "<svg" in display


def test_cfg_ambiguity_pda_and_chomsky_schutzenberger_coefficients() -> None:
    cfg = logic.cfg
    start = cfg.GrammarSymbol.nonterminal("S")
    a = cfg.GrammarSymbol.terminal("a")
    grammar = cfg.ContextFreeGrammar("S", [("S", [start, start]), ("S", [a])])
    assert grammar.is_cnf()
    assert grammar.cyk_parse_count(["a"] * 4) == 5
    assert not grammar.cyk_accepts(["b"])
    assert cfg.PushdownAutomaton.from_cfg(grammar).accepts(["a", "a"])
    generating_function = grammar.generating_function()
    assert generating_function.equations["S"] == [(0, ["S", "S"], 1), (1, [], 1)]
    assert generating_function.coefficients(4) == [0, 1, 1, 2, 5]
    assert "aligned" in generating_function._repr_latex_()
    not_cnf = cfg.ContextFreeGrammar("S", [("S", [a, a])])
    with pytest.raises(ValueError, match="Chomsky normal form"):
        not_cnf.cyk_parse_count(["a", "a"])
    assert not_cnf.to_cnf().cyk_accepts(["a", "a"])


def test_matroid_minors_polynomials_and_intersection() -> None:
    triangle = tcs.graph.UndirectedGraph(3, [(0, 1), (1, 2), (0, 2)])
    cycle = tcs.matroid.Matroid.from_graph(triangle)
    assert cycle.full_rank == 2 and cycle.circuits() == [[0, 1, 2]]
    assert cycle.contract([0]).circuits() == [[1, 2]]
    assert cycle.delete([0]).full_rank == 2
    assert cycle.dual().full_rank == 1
    assert _fraction(cycle.tutte_polynomial().to_expr().subs({"x": 1, "y": 1})) == 3
    assert _fraction(cycle.characteristic_polynomial().to_expr().subs({"t": 3})) == 2
    linear = tcs.matroid.Matroid.from_rational_matrix([0, 1, 2], [[1, 1, 0], [0, 0, 1]])
    witness = tcs.matroid.matroid_intersection(cycle, linear)
    assert len(witness.common_independent_set) == 2 and witness.verify(cycle, linear)
    assert "rank partition" in witness._repr_html_()


def test_structural_graph_witnesses_and_min_cut() -> None:
    graph = tcs.graph
    cycle = graph.UndirectedGraph(4, [(0, 1), (1, 2), (2, 3), (3, 0)])
    decomposition = graph.exact_treewidth(cycle)
    assert decomposition.width == 2
    decomposition.verify(cycle)
    assert graph.chordal_decomposition(cycle) is None
    matching = graph.maximum_matching(cycle)
    assert len(matching.edges) == 2
    matching.verify(cycle)
    relabeled = graph.UndirectedGraph(4, [(0, 2), (2, 1), (1, 3), (3, 0)])
    assert (
        graph.canonical_labeling(cycle).canonical_edges
        == graph.canonical_labeling(relabeled).canonical_edges
    )
    assert graph.graph_isomorphism(cycle, relabeled) is not None
    k33 = graph.UndirectedGraph(6, list(product(range(3), range(3, 6))))
    planarity = graph.certify_planarity(k33)
    assert not planarity.is_planar and planarity.verify(k33)
    assert planarity.kuratowski_paths is not None and len(planarity.kuratowski_paths) == 9
    arcs = [(0, 1, 3), (0, 2, 2), (1, 3, 2), (2, 3, 2)]
    flow = graph.max_flow(4, arcs, 0, 3)
    assert flow.value == 4 and flow.source_side[0] and not flow.source_side[3]
    flow.verify(4, arcs, 0, 3)
    picture = decomposition._repr_svg_()
    assert picture is not None and "<svg" in picture


def test_hitting_set_and_sumcheck_reject_forged_message() -> None:
    protocols = tcs.interactive
    assert protocols.deterministic_pit("(x+y)^2 - x^2 - 2*x*y - y^2", 100)
    assert not protocols.deterministic_pit("x*y + 1", 100)
    assert protocols.schwartz_zippel_bound("x^2*y + 1", 19) == (3, Fraction(3, 19))
    extension = protocols.MultilinearExtension(7, [1, 2, 3, 4])
    challenges = [3, 4]
    transcript = extension.prove(challenges)
    assert transcript.initial_sum == 3
    verifier = protocols.SumCheckVerifier(7, [1, 1])
    oracle = extension.evaluate(challenges)
    assert verifier.verify(3, challenges, transcript, oracle)
    forged = protocols.SumCheckTranscript(3, [[0, 0], transcript.rounds[1]])
    assert not verifier.verify(3, challenges, forged, oracle)
    assert "Sum-check transcript" in transcript._repr_html_()


def test_guruswami_sudan_lists_every_candidate_beyond_unique_radius() -> None:
    code = crypto.ReedSolomonCode(7, 3, list(range(7)))
    radius = crypto.johnson_radius(code)
    word = code.encode([1, 5, 4])
    received = [(x + int(i < radius)) % 7 for i, x in enumerate(word)]
    candidates = crypto.guruswami_sudan_list_decode(code, received, radius)
    assert len(candidates) == 5
    assert ([1, 5, 4], word, radius) in candidates
    for coefficients, decoded, distance in candidates:
        assert code.encode(coefficients) == decoded
        assert sum(a != b for a, b in zip(received, decoded)) == distance <= radius


def test_reed_muller_dual_enumerators_and_cyclic_code() -> None:
    rm = crypto.ReedMullerCode(1, 3)
    assert rm.minimum_distance == 4
    weight = crypto.WeightEnumerator(rm.linear_code, 16)
    assert weight.coefficients == [1, 0, 0, 0, 14, 0, 0, 0, 1]
    assert weight.macwilliams_dual().coefficients == weight.coefficients
    assert weight.verifies_duality(weight)
    assert "x^{4}" in weight._repr_latex_()
    cyclic = crypto.CyclicCode(2, 3, [1, 1])
    assert cyclic.parity_check == [1, 1, 1] and cyclic.linear_code.dimension == 2


def test_kzg_batch_opening_and_fri_proof_reject_changed_claims() -> None:
    curve = crypto.PrimeCurve(7, 0, 2)
    srs = crypto.KzgSrs.setup(curve.point(0, 3), curve.point(3, 1), 3, 2, 4, 2)
    coeff = [1, 2, 1, 2]
    commitment = srs.commit(coeff)
    points = [0, 1]
    opening = srs.open(coeff, points)
    assert opening.values == [1, 0] and srs.verify(commitment, points, opening)
    assert not srs.verify(commitment, points, crypto.KzgOpening([2, 0], opening.proof))
    domain = crypto.FriDomain(97, 32, 3, pow(5, 3, 97))
    values = [(1 + x**3) % 97 for x in domain.points()]
    root = crypto.fri_commit(domain, values)
    proof = crypto.fri_prove(domain, 3, values, 4)
    assert proof.round_commitments[0] == root
    assert crypto.fri_verify(domain, 3, root, 4, proof)
    assert not crypto.fri_verify(domain, 3, bytes(32), 4, proof)
    assert "FRI low-degree proof" in proof._repr_html_()


def test_air_composition_enforces_boundary_even_with_zero_challenge() -> None:
    air = crypto.AirCircuit(17, 4, 1, 1)
    air.add_transition([(1, [(("advice", 0, 1), 1)]), (16, [(("advice", 0, 0), 1)]), (16, [])])
    air.add_boundary(0, [(1, [(("advice", 0, 0), 1)]), (16, [(("instance", 0, 0), 1)])])
    domain = crypto.FriDomain(17, 4, 1, 4)
    assert len(crypto.air_composition_quotient(air, [1], [1, 2, 3, 4], domain, 6)) == 3
    with pytest.raises(ValueError, match="AIR"):
        crypto.air_composition_quotient(air, [0], [1, 2, 3, 4], domain, 0)


def test_shamir_reconstruction_and_one_use_beaver_triple() -> None:
    sharing = crypto.Shamir(7, 3, 5)
    left = sharing.share(3, [5, 6])
    right = sharing.share(4, [4, 2])
    assert sharing.verifies_uniform_privacy([2, 4])
    assert sharing.reconstruct(left[::2]) == 3
    triple = sharing.beaver_triple(2, 5, [[4, 3], [1, 0], [3, 1]])
    result = sharing.multiply_with_triple(triple, left, right)
    assert triple.consumed and sharing.reconstruct(result[::2]) == 5
    with pytest.raises(ValueError, match="already consumed"):
        sharing.multiply_with_triple(triple, left, right)


def test_positive_grassmannian_oriented_minors_and_positroid() -> None:
    point = hep.GrassmannianPoint([[1, 1, 1, 1], [0, 1, 2, 3]])
    assert point.plucker_minor([0, 3]) == 3
    assert point.plucker_minor([3, 0]) == -3
    assert point.plucker_minor([0, 0]) == 0
    assert point.plucker_minor([0, 4]) is None and point.is_totally_positive()
    relations = hep.three_term_plucker_relations(2, 4)
    assert relations and all(relation.evaluate(point) == 0 for relation in relations)
    assert "Delta" in relations[0]._repr_latex_()
    cell = point.positroid_cell()
    assert cell.grassmann_necklace == [[0, 1], [1, 2], [2, 3], [0, 3]]
    circle = cell._repr_svg_()
    assert circle is not None and "<svg" in circle


def test_projective_square_fans_polar_dual_and_boundary_residue() -> None:
    square = hep.ProjectivePolygon([[0, 0], [1, 0], [1, 1], [0, 1]])
    half = Fraction(1, 2)
    center = [1, half, half]
    assert _fraction(square.canonical_form_by_fan(0, center)) == 16
    assert _fraction(square.canonical_form_by_fan(1, center)) == 16
    assert _fraction(square.canonical_form_by_dual(center)) == 16
    assert _fraction(square.edge_residue(0, half)) == 4
    assert "Projective polygon" in square._repr_html_()


def test_twisted_intersection_vanishes_on_exact_form_and_tracks_moving_pole() -> None:
    twist = hep.LogarithmicTwist([(0, Fraction(1, 2)), (1, Fraction(1, 3))])
    beta = hep.RationalOneForm([1], [0, -1, 1])
    assert twist.intersection(beta, beta) == 5
    exact = twist.covariant_derivative([1], [1])
    assert twist.intersection(exact, beta) == 0
    assert hep.product_twisted_intersection(twist, twist, [(beta, beta)], [(beta, beta)]) == 25
    base = hep.LogarithmicTwist([(0, Fraction(1, 7)), (1, Fraction(1, 5))])
    tower = hep.AffineBetaFibration(base, [0, 0], [-2, 1], [Fraction(1, 2), Fraction(1, 3)])
    dx = hep.RationalOneForm([2], [0, -2, 1])
    assert tower.intersection([(dx, beta)], [(dx, beta)]) == 41
    assert _fraction(tower.fiber_coordinate(4, 1)) == Fraction(1, 2)


def test_coupled_fibration_appell_closed_form_and_duality() -> None:
    x, y = parse("x"), parse("y")
    a, b, c, d, e = (Fraction(1, k) for k in (2, 3, 7, 5, 11))
    twist = hep.CoupledTwist2D(x, y, [(x, a), (1 - x, b), (y, c), (1 - y, d), (x - y, e)])
    engine = hep.GaussManinFibration(twist)
    square = 1 / (x * (x - 1) * y * (y - 1))
    triangle = 1 / (x * (x - y) * (y - 1))
    assert engine.fiber_rank == 2
    assert len(engine.fiber_intersection_matrix()) == 2
    off_diagonal = engine.gauss_manin_connection()[0][1].subs({"y": 2}).simplify()
    assert _fraction(off_diagonal) == (a + b + e - 1) / 2
    assert len(engine.gauss_manin_connection(dual=True)) == 2
    assert engine.verify_connection_compatibility()
    expected = (1 / a + 1 / c) / (a + c + e) + (1 / b + 1 / d) / (b + d + e)
    expected += 1 / (a * d) + 1 / (b * c)
    assert engine.intersection_number(square, square) == expected
    mixed = 1 / (a * (a + c + e)) + 1 / (d * (b + d + e)) + 1 / (a * d)
    assert engine.intersection_number(square, triangle) == mixed
    assert hep.GaussManinFibration(twist.dual()).intersection_number(triangle, square) == mixed
    exact = -(c / y + d / (y - 1) - e / (x - y)) / x
    assert engine.intersection_number(square + exact, triangle) == mixed
    assert "u =" in twist._repr_latex_()
    assert "Coupled twist" in twist._repr_html_()
    assert "bmatrix" in engine._repr_latex_()
    assert "Fiber rank" in engine._repr_html_()


def test_nonlinear_fibration_pairs_irreducible_base_and_fiber_poles() -> None:
    x, y = parse("x"), parse("y")
    a, b, g, h = (Fraction(1, k) for k in (7, 5, 11, 13))
    shifted = x + y
    quadratic = y**2 + 1
    twist = hep.CoupledTwist2D("x", "y", [(shifted, a), (shifted**2 - y, b), (y, g), (quadratic, h)])
    engine = hep.GaussManinFibration(twist)
    form = 1 / (shifted * quadratic)
    assert engine.fiber_rank == 2
    assert engine.intersection_number(form, form) == (1 / a - 1 / (a + 2 * b)) / (-2 * h)
