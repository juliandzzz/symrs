"""Python contracts for exact symbolic pharmacology and certified dosing."""

from fractions import Fraction
from math import exp, sqrt

import pytest
from symrs import E
from symrs.bio import pharmacology as pk
from symrs.numerics import RealBall
from symrs.sparse_ad import NlpProblem


def test_generic_local_rank_does_not_imply_global_uniqueness():
    model = pk.RationalOde("t", [("x", "p**2")], ["p"], [], [("y", "x")])
    local = model.analyze_local()
    report = model.analyze_global()

    assert (local.augmented_rank, local.augmented_dimension) == (2, 2)
    assert local.parameters == report.local.parameters == [("p", True)]
    assert local.jet_order == 1
    assert report.parameters == [("p", 2)]
    assert model.analyze_combination("p**2") == 1
    assert "Finite ambiguity (degree 2)" in report._repr_html_()
    assert "Augmented rank 2/2" in local._repr_html_()

    with pytest.raises(ValueError, match="jet order"):
        model.analyze_global(limits=pk.IdentifiabilityLimits(max_jet_order=0))


def test_parameter_product_is_identifiable_without_identifying_its_factors():
    model = pk.RationalOde("t", [("x", "-a*b*x")], ["a", "b"], [], [("y", "x")])
    local = model.analyze_local()

    assert local.parameters == [("a", False), ("b", False)]
    assert local.laurent_monomial_exponents() == [[1, 1]]
    assert local.identifies_combination("a*b")
    assert not local.identifies_combination("a+b")
    assert model.analyze_combination("a*b") == 1
    assert model.analyze_combination("a+b") is None

    with pytest.raises(ValueError, match="undeclared symbol"):
        local.identifies_combination("x*a")


def test_input_output_chain_eliminates_hidden_state_and_localizes_denominator():
    model = pk.RationalOde(
        "t", [("x", "u - v*x/(k+x)")], ["v", "k"], ["u"], [("y", "x")]
    )
    assert model.analyze_global().parameters == [("v", 1), ("k", 1)]
    characteristic = model.input_output_characteristic_set()
    assert len(characteristic.equations) == 1
    assert characteristic.source_denominators == [E("k+x")]
    assert len(characteristic.chain_equations) > len(characteristic.equations)
    assert characteristic.non_degeneracy_conditions

    y, u, v, k = map(E, ["y", "u", "v", "k"])
    dy = characteristic.coordinate(y, 1)
    relation = (k + y) * (dy - u) + v * y
    assert characteristic.reduce(relation) == E(0)
    assert characteristic.reduce(1) == E(1)
    assert "= 0" in characteristic._repr_latex_()
    with pytest.raises(ValueError, match="undeclared symbol"):
        pk.RationalOde("t", [("x", "alien")], [], [], [("y", "x")])


def test_measurement_design_distinguishes_parameters_and_nuisance_states():
    model = pk.RationalOde(
        "t", [("x", "-a*x"), ("z", "-b*z"), ("w", 0)], ["a", "b"], [], [("y", "x")]
    )
    parameters = pk.MeasurementGoal.Parameters
    augmented = pk.MeasurementGoal.AugmentedState
    candidates = ["x", "z", "w"]

    assert model.analyze_global().parameters == [("a", 1), ("b", None)]
    assert model.minimal_state_measurements(candidates, parameters) == ["z"]
    assert model.minimal_state_measurements(candidates, augmented) == ["z", "w"]
    assert model.minimal_state_measurements(["x", "w"], parameters) is None
    with pytest.raises(ValueError, match="duplicate candidate state"):
        model.minimal_state_measurements(["z", "z"], parameters)
    with pytest.raises(ValueError, match="measurement subsets"):
        model.minimal_state_measurements(
            candidates, parameters, limits=pk.IdentifiabilityLimits(max_measurement_subsets=1)
        )


def test_tmdd_balances_qe_qss_wagner_and_michaelis_menten():
    rates = pk.TmddRates(4, 1, 1, 6, 3, 3)
    qe = pk.BindingReduction.QuasiEquilibrium
    qss = pk.BindingReduction.QuasiSteadyState
    assert rates.rhs((1, 1, 1), 10) == (E(6), E(3), E(-3))
    assert rates.rhs((2, 2, 1), 10) == (E(-1), E(-3), E(0))

    for closure, total, free, expected in [(qe, 2, 1, (3, 0)), (qss, 3, 2, (-1, -3))]:
        result = rates.reduced_totals(closure, (total, total), 10)
        assert result.concentrations == (E(free), E(free), E(1))
        assert result.total_rhs == (E(expected[0]), E(expected[1]))
        dc, dr, dp = rates.rhs(result.concentrations, 10)
        assert result.total_rhs == (dc + dp, dr + dp)

    wagner = rates.reduced_wagner(qe, 1, 2, 10)
    assert (wagner.complex, wagner.total_receptor_rhs, wagner.free_drug_rhs) == (E(1), E(0), E(2))
    mm = rates.michaelis_menten_limit(qe, 1, 2, 10)
    assert (mm.affinity, mm.maximum_elimination, mm.free_drug_rhs) == (E(1), E(6), E(3))
    assert mm.relative_inertia_bound == E(2)
    assert r"\dot{C}" in mm._repr_latex_()
    assert rates.reduced_totals(qe, (2, 0), 0).concentrations == (E(2), E(0), E(0))
    with pytest.raises(ValueError, match="total drug"):
        rates.reduced_totals(qss, (-1, 1), 0)
    with pytest.raises(ValueError, match="reduced complex loss"):
        pk.TmddRates(4, 1, 0, 6, 3, 3).reduced_totals(qe, (1, 1), 0)


def test_repeated_regimen_supports_bolus_infusion_and_both_oral_branches():
    regimen = pk.RepeatedRegimen(dose=12, interval=2, volume=3, elimination_rate=2)
    route = pk.RepeatedRoute
    iv = regimen.steady_state(route.iv_bolus())
    edge = 1 / (1 - exp(-4))
    assert float(iv.c_max) == pytest.approx(4 * edge)
    assert float(iv.c_min) == pytest.approx(4 * edge * exp(-4))
    assert float(iv.accumulation_ratio) == pytest.approx(edge)
    assert (iv.auc_tau, iv.c_avg, iv.t_max) == (E(2), E(1), E(0))
    assert r"C_{\max}" in iv._repr_latex_()

    infusion = regimen.steady_state(route.iv_infusion(1))
    assert infusion.t_max == E(1)
    assert float(infusion.c_min) == pytest.approx(float(infusion.c_max) * exp(-2))
    constant = regimen.steady_state(route.iv_infusion(2))
    assert float(constant.c_max) == pytest.approx(1)
    assert constant.c_max == constant.c_min

    distinct = regimen.steady_state(route.oral(4, Fraction(1, 2)))
    assert (distinct.auc_tau, distinct.c_avg) == (E(1), E(Fraction(1, 2)))
    assert float(distinct.c_min) == pytest.approx(4 * (edge - 1 / (1 - exp(-8))))
    equal = regimen.steady_state(route.oral(2, 1))
    assert float(equal.c_min) == pytest.approx(16 * exp(-4) * edge**2)
    assert float(equal.t_max) == pytest.approx(0.5 - 2 * exp(-4) * edge)
    with pytest.raises(ValueError, match="time between infusions"):
        regimen.steady_state(route.iv_infusion(3))
    with pytest.raises(ValueError, match="bioavailability"):
        regimen.steady_state(route.oral(1, 2))


def test_tmdd_forward_sensitivities_and_two_kernel_languages():
    states = ("c", "r", "p")
    parameters = ("kon", "kint")
    sensitivity = [("sc", "sr", "sp"), ("tc", "tr", "tp")]
    rhs = pk.TmddRates(2, "kon", 3, 4, 5, "kint").rhs(states, "u")
    system = pk.ForwardSensitivity.derive(rhs, states, parameters, sensitivity)
    assert system.state_rhs == rhs

    sample = {
        "c": 2,
        "r": 3,
        "p": 5,
        "kon": 7,
        "kint": 11,
        "u": 13,
        "sc": 1,
        "sr": 2,
        "sp": 3,
        "tc": 4,
        "tr": 5,
        "tp": 6,
    }
    evaluated = [tuple(expr.subs(sample) for expr in row) for row in system.derivatives]
    assert evaluated == [(E(-48), E(-56), E(13)), (E(-144), E(-161), E(65))]
    order = [*states, *parameters, "u", *sensitivity[0], *sensitivity[1]]
    assert "double tmdd_p1_x2(double x0" in system.emit_kernel(order, "tmdd")
    assert "pub fn tmdd_p1_x2(x0: f64" in system.emit_kernel(order, "tmdd", language="rust")
    assert r"\begin{bmatrix}" in system._repr_latex_()
    with pytest.raises(ValueError, match="sensitivity state triple per parameter"):
        pk.ForwardSensitivity.derive(rhs, states, parameters, [sensitivity[0]])
    with pytest.raises(ValueError, match="coordinates overlap"):
        pk.ForwardSensitivity.derive(rhs, states, parameters, [("u", "sr", "sp"), sensitivity[1]])
    with pytest.raises(ValueError):
        system.emit_kernel(states, "tmdd", language="rust")


def test_therapeutic_window_certifies_box_and_returns_strict_rational_witness():
    one = RealBall(1, precision=80)
    route = pk.DosingRoute.iv_bolus()
    amount = RealBall.from_bounds(1, Fraction(11, 10), precision=80)
    small = pk.DoseParameterBox(amount, one, one, one, route)
    result = pk.certify_therapeutic_window(small, pk.TherapeuticWindow(Fraction(1, 2), 2))
    assert result.status == "certified" and result.witness is None and result.reason is None
    assert result.extrema is not None
    assert Fraction(58, 100) < result.extrema.trough.lower <= result.extrema.trough.upper < Fraction(65, 100)
    assert Fraction(158, 100) < result.extrema.peak.lower <= result.extrema.peak.upper < Fraction(175, 100)
    assert "symrs-card" in result._repr_html_()

    amount = RealBall.from_bounds(1, 3, precision=80)
    regimen = pk.DoseParameterBox(amount, one, one, one, route)
    window = pk.TherapeuticWindow(0, Fraction(16, 5))
    limited = pk.certify_therapeutic_window(regimen, window, max_boxes=1)
    assert (limited.status, limited.reason) == ("inconclusive", "box_limit")
    assert limited.extrema is None and limited.witness is None and limited.arithmetic_error is None

    violated = pk.certify_therapeutic_window(regimen, window)
    assert violated.status == "violated" and violated.extrema is None
    witness = violated.witness
    assert witness is not None
    assert witness.violation == "peak_above_maximum"
    assert witness.point.amount in amount and witness.point.route == "iv_bolus"
    assert witness.extrema.peak.lower > window.maximum
    replay = pk.DoseParameterBox(RealBall(witness.point.amount, precision=80), one, one, one, route)
    replayed = pk.certify_therapeutic_window(replay, window).witness
    assert replayed is not None and replayed.extrema.peak == witness.extrema.peak
    with pytest.raises(ValueError, match="concentration window"):
        pk.TherapeuticWindow(2, 1)


def test_bolus_schedule_transcribes_exact_kkt_and_rejects_noncausal_feedback():
    first = pk.BolusStage("d0", pk.BolusInterval.fixed(1), "c1", cost="d0**2")
    second = pk.BolusStage(
        "d1", pk.BolusInterval.decision("dt", 1), "c2", cost="d1**2", feedback="gain*c1"
    )
    window = pk.TherapeuticWindow(1, 2)
    schedule = pk.BolusSchedule("c0", 1, 1, 1, [first, second], policy_parameters=["gain"])
    problem = schedule.nlp(window)
    assert isinstance(problem, NlpProblem)
    kkt = problem.kkt_system([f"l{i}" for i in range(4)], [f"m{i}" for i in range(7)])
    assert kkt.variables == [
        "c0", "d0", "c1", "d1", "dt", "c2", "gain",
        *[f"l{i}" for i in range(4)], *[f"m{i}" for i in range(7)],
    ]
    assert len(kkt.residuals) == 18
    assert kkt.residuals[1] == E("2*d0 - l1*exp(-1) - m0 + m1")
    assert kkt.residuals[6] == E("-c1*l3")
    assert kkt.residuals[-1] == E("m6*(1-dt)")
    assert kkt.jacobian().pattern.shape == (18, 18)
    assert kkt.constraint_jacobian().pattern.shape == (11, 7)
    assert "symrs-card" in schedule._repr_html_()

    noncausal = pk.BolusStage("d0", pk.BolusInterval.fixed(1), "c1", feedback="c2")
    with pytest.raises(ValueError, match="feedback rule"):
        pk.BolusSchedule("c0", 1, 1, 1, [noncausal, second], policy_parameters=["gain"]).nlp(window)


def test_mwc_binding_certificate_and_knf_cooperativity():
    mwc = pk.BindingPolynomial.mwc(2, 1, 2, 4)
    cert = mwc.certify(1)
    assert mwc.sites == 2
    assert mwc.partition == E("5+6*x+2*x**2")
    assert (cert.partition, cert.mean_bound, cert.variance_bound) == (13, Fraction(10, 13), Fraction(82, 169))
    assert cert.fractional_occupancy == Fraction(5, 13)
    assert cert.hill is not None
    assert (cert.hill.slope, cert.hill.versus_independent) == (Fraction(41, 40), 1)
    assert mwc.occupancy_expr(1).as_rational() == Fraction(5, 13)
    assert mwc.hill_expr(1).as_rational() == Fraction(41, 40)
    assert mwc.certify(0).hill is None
    assert "symrs-card" in cert._repr_html_()
    assert mwc._repr_latex_().startswith("$")
    cert.verify(mwc)

    for step_kd, slope, direction in [([1, 4], Fraction(2, 3), -1), ([4, 1], Fraction(4, 3), 1)]:
        knf = pk.BindingPolynomial.knf(iter(step_kd))
        result = knf.certify(2)
        assert result.fractional_occupancy == Fraction(1, 2)
        assert result.hill is not None
        assert (result.hill.slope, result.hill.versus_independent) == (slope, direction)
        assert pk.DoseResponse.from_binding(knf, Fraction(3, 4)).evaluate(2) == Fraction(3, 8)
    with pytest.raises(ValueError, match="polynomial degree"):
        pk.BindingPolynomial.mwc(2, 1, 2, 4, max_degree=1)
    with pytest.raises(ValueError, match="certificate does not establish"):
        cert.verify(pk.BindingPolynomial.knf([1, 4]))


def test_competitive_occupancy_normalizes_and_rejects_zero_dissociation():
    result = pk.competitive_occupancy([(2, 1), (6, 2)])
    assert result.unbound.as_rational() == Fraction(1, 6)
    assert [expr.as_rational() for expr in result.bound] == [Fraction(1, 3), Fraction(1, 2)]
    assert result.unbound + sum(result.bound, E(0)) == E(1)
    empty = pk.competitive_occupancy([])
    assert empty.unbound == E(1) and empty.bound == []
    with pytest.raises(ValueError, match="dissociation constant"):
        pk.competitive_occupancy([(1, 0)])


def test_hill_inversion_certifies_exact_root_and_checks_model_identity():
    response = pk.DoseResponse.hill(1, 1, 2)
    inverted = response.invert(Fraction(2, 3))
    assert inverted.effect == Fraction(2, 3)
    assert inverted.equation == E("(x**2-2)/3").expand()
    assert float(inverted.dose) == pytest.approx(sqrt(2))
    inverted.verify(response)
    assert float(response.invert(0).dose) == 0
    with pytest.raises(ValueError, match="effect"):
        response.invert(1)
    with pytest.raises(ValueError, match="certificate does not establish"):
        inverted.verify(pk.DoseResponse.hill(1, 2, 2))


def test_bliss_and_loewe_synergy_report_distinct_exact_comparisons():
    effects = [Fraction(1, 4), Fraction(1, 3)]
    bliss = pk.BlissCertificate(effects, Fraction(3, 5))
    assert bliss.monotherapy_effects == tuple(effects)
    assert bliss.expected == pk.bliss_independence(effects) == Fraction(1, 2)
    assert bliss.excess == Fraction(1, 10)
    bliss.verify()
    with pytest.raises(ValueError, match="effect"):
        pk.bliss_independence([Fraction(3, 2), 0])

    models = [pk.DoseResponse.hill(1, 2, 1), pk.DoseResponse.hill(Fraction(3, 4), 3, 1)]
    isobole = pk.LoeweIsobole(models, Fraction(1, 2))
    assert [float(intercept.dose) for intercept in isobole.intercepts] == [2, 6]
    assert float(isobole.second_dose_at(1)) == 3
    isobole.verify(models)
    for pair, sign, index in [((1, 1), -1, 2 / 3), ((1, 3), 0, 1), ((2, 3), 1, 1.5)]:
        cert = isobole.certify(pair)
        assert cert.doses == pair
        assert cert.versus_additivity == sign
        assert float(cert.combination_index) == pytest.approx(index)
        cert.verify(isobole)
    with pytest.raises(ValueError, match="dose"):
        isobole.second_dose_at(3)
