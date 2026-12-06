"""Exact regression fixtures for the advanced CRNT Python bindings."""

from fractions import Fraction

import pytest
from symrs import E, crnt
from symrs.real_geometry import RealFormula


def test_envz_ompr_structural_acr_with_symbolic_rates() -> None:
    arrows = [
        "XD -> X",
        "X -> XD",
        "X -> XT",
        "XT -> X",
        "XT -> XP",
        "XP + Y -> XPY",
        "XPY -> XP + Y",
        "XPY -> X + YP",
        "XD + YP -> XDYP",
        "XDYP -> XD + YP",
        "XDYP -> XD + Y",
    ]
    network = crnt.ReactionNetwork([(arrow, f"k{i}") for i, arrow in enumerate(arrows, 1)])
    assert network.deficiency() == 1
    (candidate,) = crnt.shinar_feinberg_candidates(network)
    assert isinstance(candidate, crnt.ShinarFeinbergCandidate)
    assert candidate.species == "YP"
    assert candidate.complexes == ("XD", "XD + YP")
    assert "Nonterminal complexes" in candidate._repr_html_()

    rates = {f"k{i}": 2 if i == 3 else 1 for i in range(1, 12)}
    concentrations = {"X": 1, "XD": 1, "XT": 1, "XP": 2, "Y": 1, "YP": 2, "XPY": 1, "XDYP": 1}
    point = rates | concentrations
    certificate = crnt.certify_shinar_feinberg(network, "YP", point)
    assert isinstance(certificate, crnt.ShinarFeinbergCertificate)
    assert certificate.candidate.complex_indices == candidate.complex_indices
    assert certificate.candidate.complexes == candidate.complexes
    assert isinstance(certificate.witness, crnt.PositiveSteadyState)
    assert certificate.witness.point == {name: Fraction(value) for name, value in point.items()}
    assert certificate.invariant.evaluate(rates) == Fraction(2)
    changed_rates = rates | {"k1": 3, "k10": 4, "k11": 5}
    assert certificate.invariant.evaluate(changed_rates) == Fraction(27, 5)
    assert certificate.invariant.species == "YP"
    assert isinstance(certificate.invariant, crnt.AcrInvariant)
    assert "YP" in certificate.invariant._repr_latex_()
    assert "Invariant" in certificate._repr_html_()
    assert "Exact rational witness" in certificate.witness._repr_html_()
    assert network.certify_shinar_feinberg("Y", point) is None
    with pytest.raises(ValueError, match="does not occur in the network"):
        network.certify_shinar_feinberg("Unknown", point)
    with pytest.raises(ValueError, match="nonzero"):
        network.certify_shinar_feinberg("YP", point | {"YP": 3})


def test_structural_candidate_does_not_certify_an_empty_positive_locus() -> None:
    decay = crnt.ReactionNetwork([("A -> 0", 1), ("2 A -> 0", 1)])
    assert [candidate.species for candidate in decay.shinar_feinberg_candidates()] == ["A"]
    with pytest.raises(ValueError, match="invalid positive steady-state witness"):
        decay.certify_shinar_feinberg("A", {"A": 1})


def test_algebraic_acr_distinguishes_conditional_and_certified_invariants() -> None:
    network = crnt.ReactionNetwork([("A + B -> 2 B", "k1"), ("B -> A", "k2")])
    conditional = crnt.certify_algebraic_acr(network, "A")
    assert isinstance(conditional, crnt.AlgebraicAcrResult)
    assert conditional.status == "conditional"
    assert conditional.witness is None
    assert conditional.invariant is not None
    assert conditional.invariant.evaluate({"k1": 2, "k2": 5}) == Fraction(5, 2)
    point = {"A": Fraction(5, 2), "B": 7, "k1": 2, "k2": 5}
    certified = network.certify_algebraic_acr("A", point)
    assert certified.status == "certified"
    assert certified.invariant is not None and certified.witness is not None
    assert certified.invariant.value == conditional.invariant.value
    assert certified.witness.point["A"] == Fraction(5, 2)
    assert "Saturated steady-state ideal" in certified._repr_html_()
    with pytest.raises(ValueError, match="missing positive value"):
        network.certify_algebraic_acr("A", {"A": 1, "B": 2})


def test_algebraic_acr_retains_canceled_guard_at_exceptional_rates() -> None:
    network = crnt.ReactionNetwork([
        ("A -> 2 A", "k1"), ("A -> 0", "k2"), ("2 A -> A", "k1"), ("2 A -> 3 A", "k2"),
    ])
    exceptional = network.certify_algebraic_acr("A", {"A": 2, "k1": 1, "k2": 1})
    assert exceptional.status == "exceptional_witness"
    assert exceptional.witness is not None and exceptional.witness.point["A"] == 2
    formula = exceptional.invariant
    assert formula is not None
    assert formula.value == E(1)
    assert formula.guard.subs({E("k1"): E(1), E("k2"): E(1)}) == E(0)
    assert formula.evaluate({"k1": 1, "k2": 1}) is None
    assert formula.evaluate({"k1": 2, "k2": 1}) == Fraction(1)


def test_algebraic_acr_empty_torus_is_not_an_inconclusive_elimination() -> None:
    decay = crnt.ReactionNetwork([("A -> 0", 1)])
    empty = decay.certify_algebraic_acr("A")
    assert empty.status == "empty_torus" and empty.invariant is None and empty.witness is None
    assert decay.shinar_feinberg_candidates() == []
    assert decay.certify_shinar_feinberg("A", {"A": 1}) is None
    exchange = crnt.ReactionNetwork([("A -> B", 1), ("B -> A", 1)])
    assert exchange.certify_algebraic_acr("A").status == "no_linear_invariant"


def test_schlogl_regions_count_a_double_root_once_and_exclude_the_cusp() -> None:
    network = crnt.ReactionNetwork([("2X -> 3X", 5), ("3X -> 2X", 1), ("0 -> X", "c"), ("X -> 0", 7)])
    region = crnt.multistationarity_region(network)
    assert isinstance(region, crnt.BifurcationRegion)
    assert region.kind == "multistationarity" and region.parameters == ["c"]
    assert region.predicate.free_variables == ["c"]
    assert "X" in region.lifted_locus.free_variables
    assert "Exact semialgebraic parameter locus" in region._repr_html_()
    multi = region.quantifier_free()
    fold = crnt.saddle_node_region(network, "c")
    fold_formula = fold.quantifier_free()
    for c, count in [(2, 3), (3, 2), (4, 1)]:
        parameters = {"c": c}
        assert multi.evaluate(parameters) is (count >= 2)
        assert fold_formula.evaluate(parameters) is (c == 3)
        fiber = crnt.positive_steady_states(network, parameters)
        assert isinstance(fiber, crnt.PositiveSteadyStates)
        assert fiber.count == count and fiber.states is not None and fiber.sample is None
        assert len(fiber.states) == count
        equation = RealFormula.eq("X^3 - 5*X^2 + 7*X", c)
        assert all(equation.evaluate(state) for state in fiber.states)
        assert all(RealFormula.gt("X").evaluate(state) for state in fiber.states)
    project_witness = region.witness_at({"c": 2})
    assert isinstance(project_witness, crnt.BifurcationWitness)
    left, right = project_witness.states
    assert RealFormula.ne("u", "v").evaluate({"u": left["X"], "v": right["X"]})
    assert "Equilibrium 2" in project_witness._repr_html_()
    fold_witness = fold.witness_at({"c": 3})
    assert fold_witness is not None
    assert RealFormula.eq("X", 1).evaluate(fold_witness.states[0])
    assert region.witness_at({"c": 4}) is None

    cusp = crnt.ReactionNetwork([("2X -> 3X", 3), ("3X -> 2X", 1), ("0 -> X", "c"), ("X -> 0", 3)])
    assert cusp.positive_steady_states({"c": 1}).count == 1
    assert not cusp.saddle_node_region("c").quantifier_free().evaluate({"c": 1})
    with pytest.raises(ValueError, match="fold direction"):
        network.saddle_node_region("X")
    with pytest.raises(ValueError, match="missing positive value"):
        network.positive_steady_states()


def test_brusselator_spectral_hopf_threshold_and_exact_witness() -> None:
    network = crnt.ReactionNetwork([("0 -> X", "a"), ("X -> Y", "b"), ("2X+Y -> 3X", 1), ("X -> 0", 1)])
    region = crnt.spectral_hopf_region(network)
    assert region.kind == "spectral_hopf" and region.parameters == ["a", "b"]
    threshold = region.quantifier_free()
    assert threshold.evaluate({"a": 2, "b": 5})
    assert not threshold.evaluate({"a": 2, "b": 6})
    assert not threshold.evaluate({"a": 0, "b": 1})
    witness = region.witness_at({"a": 2, "b": 5})
    assert witness is not None
    (state,) = witness.states
    assert RealFormula.eq("a", 2).evaluate(witness.parameters)
    assert RealFormula.eq("b", 5).evaluate(witness.parameters)
    assert RealFormula.eq("X", 2).evaluate(state)
    assert RealFormula.eq("Y", Fraction(5, 2)).evaluate(state)
    assert region.witness_at({"a": 2, "b": 4}) is None
    with pytest.raises(ValueError, match="unknown parameter"):
        region.witness_at({"a": 2, "b": 5, "c": 1})


def test_positive_fibers_distinguish_zero_finite_and_infinite_counts() -> None:
    decay = crnt.ReactionNetwork([("X -> 0", 1)])
    empty = decay.positive_steady_states()
    assert empty.count == 0 and empty.states == [] and empty.sample is None
    exchange = crnt.ReactionNetwork([("A -> B", 2), ("B -> A", 1)])
    single = exchange.positive_steady_states({"T": 3}, totals=["T"])
    assert single.count == 1 and single.states is not None
    assert RealFormula.eq("A", 1).evaluate(single.states[0])
    assert RealFormula.eq("B", 2).evaluate(single.states[0])
    with pytest.raises(ValueError, match="degree at least two"):
        exchange.spectral_hopf_region(totals=["T"])
    continuum = crnt.ReactionNetwork([("X -> 2X", 1), ("X -> 0", 1), ("0 -> Y", 1), ("Y -> 0", 1)])
    infinite = continuum.positive_steady_states()
    assert infinite.count is None and infinite.states is None and infinite.sample is not None
    assert RealFormula.gt("X").evaluate(infinite.sample)
    assert RealFormula.eq("Y", 1).evaluate(infinite.sample)
    assert "Infinite" in infinite._repr_html_()
    assert continuum.multistationarity_region().witness() is not None


def test_michaelis_menten_reduction_retains_the_slow_limit_total() -> None:
    chart = crnt.FastSlowSystem(
        slow=[("s", "-ka*s*(et-c)+kd*c"), ("p", "kc*c")],
        fast=[("c", "ka*s*(et-c)-(kd+kc)*c")],
        positive=["s", "p", "c", "et-c", "ka", "kd", "kc"],
    )
    assert chart.parameters == ["et", "ka", "kc", "kd"]
    assert chart.fast_equations == [("c", E("ka*s*(et-c)-(kd+kc)*c"))]
    assert [name for name, _ in chart.slow_equations] == ["s", "p"]
    assert r"\varepsilon" in chart._repr_latex_()
    reduced = chart.reduce()
    assert isinstance(reduced, crnt.ReducedSystem)
    assert set(reduced.coordinates) == {"s", "p", "et", "ka", "kc", "kd"}
    point = {"s": 2, "p": 1, "et": 1, "ka": 2, "kd": 1, "kc": 3}
    bindings = {E(key): E(value) for key, value in point.items()}
    assert reduced.fast_graph["c"].subs(bindings) == E("1/2")
    assert reduced.slow_odes["p"].subs(bindings) == E("3/2")
    assert reduced.slow_odes["s"].subs(bindings) == E("-3/2")
    assert reduced.domain.evaluate(point)
    assert reduced.fast_hurwitz_at(point)
    assert reduced.fast_hurwitz_locus().evaluate(point)
    assert r"\dot" in reduced._repr_latex_()
    (law,) = reduced.conservation_laws
    assert isinstance(law, crnt.ScaledConservationLaw)
    assert law.slow_weights == {"p": Fraction(1), "s": Fraction(1)}
    assert law.fast_weights == {"c": Fraction(1)}
    assert law.slow_limit_form == E("s+p")
    assert "epsilon" in law._repr_html_()
    assert "s" in law._repr_latex_()
    assert not reduced.domain.evaluate(point | {"et": 0})
    with pytest.raises(ValueError, match="does not satisfy the reduction domain"):
        reduced.fast_hurwitz_at(point | {"et": 0})


def test_goldbeter_koshland_reduction_balances_two_saturating_fluxes() -> None:
    reduced = crnt.FastSlowSystem(
        slow=[("s", "-s*(5-c)+c+d"), ("p", "c-p*(3-d)+d")],
        fast=[("c", "s*(5-c)-2*c"), ("d", "p*(3-d)-2*d")],
        positive=["s", "p", "c", "d", "5-c", "3-d"],
    ).reduce()
    point = {"s": Fraction(1), "p": Fraction(5, 2)}
    bindings = {E(key): E(value) for key, value in point.items()}
    assert reduced.fast_graph["c"].subs(bindings) == E("5/3")
    assert reduced.fast_graph["d"].subs(bindings) == E("5/3")
    assert all(rhs.subs(bindings) == E(0) for rhs in reduced.slow_odes.values())
    assert point["p"] / (point["s"] + point["p"]) == Fraction(5, 7)
    assert reduced.fast_hurwitz_at(point)
    (law,) = reduced.conservation_laws
    assert law.slow_limit_form == E("s+p")
    assert law.fast_weights == {"c": Fraction(1), "d": Fraction(1)}


def test_fast_hurwitz_coverage_and_network_partition_errors() -> None:
    reduced = crnt.FastSlowSystem([], [("z", "(1-z)/(z+a-1)")]).reduce()
    assert reduced.fast_hurwitz_at({"a": 1})
    assert not reduced.fast_hurwitz_at({"a": -1})
    assert reduced.fast_hurwitz_on(RealFormula.gt("a")) == "hurwitz_everywhere"
    assert reduced.fast_hurwitz_on(RealFormula.lt("a")) == "not_hurwitz_everywhere"
    assert reduced.fast_hurwitz_on(RealFormula.eq("a")) == "empty_domain"
    with pytest.raises(ValueError, match="does not satisfy the reduction domain"):
        reduced.fast_hurwitz_at({"a": 0})
    with pytest.raises(ValueError, match="unsupported QSSA model"):
        crnt.FastSlowSystem([], [("z", "z^2-1")]).reduce()

    network = crnt.ReactionNetwork([("X -> Z", 2), ("Z -> X", 3)])
    chart = crnt.FastSlowSystem.from_network(network, ["Z"])
    assert network.fast_slow_system(["Z"]).fast_equations == chart.fast_equations
    assert chart.reduce().slow_odes == {"X": E(0)}
    for fast in [[], ["Unknown"], ["Z", "Z"]]:
        with pytest.raises(ValueError, match="invalid QSSA model"):
            network.fast_slow_system(fast)


def test_pyrite_equation_and_charged_grouped_formulas() -> None:
    formula = crnt.MolecularFormula("[Fe(OH)2]2^3+")
    assert formula.elements == {"Fe": 2, "H": 4, "O": 4}
    assert formula.charge == 3
    assert str(formula) == "[Fe(OH)2]2^3+"
    assert r"\mathrm{Fe}_{2}" in formula._repr_latex_()
    electron = crnt.MolecularFormula("e-")
    assert electron.elements == {} and electron.charge == -1
    assert crnt.MolecularFormula(f"C{2**80}").elements == {"C": 2**80}
    balanced = crnt.balance_equation(["FeS2", "O2"], ["Fe2O3", "SO2"])
    assert isinstance(balanced, crnt.BalancedEquation)
    assert balanced.reactants == [4, 11] and balanced.products == [2, 8]
    assert "FeS2" in balanced._repr_html_() and "Coefficient" in balanced._repr_html_()
    redox = crnt.balance_equation(["Fe^3+", "e-"], ["Fe^2+"])
    assert redox is not None and redox.reactants == [1, 1] and redox.products == [1]
    assert crnt.balance_equation(["Fe^3+"], ["Fe^2+"]) is None
    with pytest.raises(ValueError, match="invalid molecular formula"):
        crnt.MolecularFormula("Fe(OH")
    with pytest.raises(ValueError, match="invalid stoichiometry balance input"):
        crnt.balance_equation([], ["Fe"])


def test_minimum_net_pathway_distinguishes_cap_infeasibility_and_zero_target() -> None:
    network = crnt.ReactionNetwork([("3 A -> 3 B", 1), ("A -> B", 1)])
    assert network.species == ["A", "B"]
    result = crnt.minimum_net_pathway(network, [-2, 2])
    assert isinstance(result, crnt.PathwayResult) and result.status == "minimum"
    assert isinstance(result.pathway, crnt.NetPathway)
    assert result.pathway.reaction_uses == [0, 2] and result.pathway.total_uses == 2
    assert "Total uses" in result._repr_html_() and "Reaction index" in result.pathway._repr_html_()
    capped = network.minimum_net_pathway([-2, 2], max_reaction_uses=1)
    assert capped.status == "infeasible_within_limit" and capped.max_reaction_uses == 1
    assert capped.pathway is None
    impossible = network.minimum_net_pathway([2, -2])
    assert impossible.status == "infeasible" and impossible.pathway is None
    zero = network.minimum_net_pathway([0, 0], max_reaction_uses=0)
    assert zero.pathway is not None and zero.pathway.reaction_uses == [0, 0]
    with pytest.raises(ValueError, match="target length"):
        network.minimum_net_pathway([1])
