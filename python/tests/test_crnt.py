import pytest
from symrs import E, crnt
from symrs.real_geometry import RealDecision


def test_mass_action_deficiency_and_conservation():
    network = crnt.ReactionNetwork([("A -> B", 2), ("B -> A", 1)])
    assert network.species == ["A", "B"]
    assert network.stoichiometric_matrix() == [[E(-1), E(1)], [E(1), E(-1)]]
    assert network.mass_action_odes() == [E("-2*A+B"), E("2*A-B")]
    assert network.steady_state_equations() == [E("-2*A+B"), E("2*A-B")]
    assert network.jacobian() == [[E(-2), E(1)], [E(2), E(-1)]]
    assert network.deficiency() == 0
    assert network.conservation_laws() == [E("A+B")]
    analysis = network.deficiency_analysis()
    assert analysis.deficiency == 0 and analysis.stoichiometric_rank == 1
    assert analysis.weakly_reversible
    assert analysis.classify_deficiency_theorems() == "deficiency_zero_complex_balanced"
    assert analysis.conservation_laws == [E("A+B")]
    assert network.is_complex_balanced({"A": 1, "B": 2})
    assert not network.is_complex_balanced({"A": 1, "B": 1})
    assert network.reduced_jacobian() == [[E(-3)]]


def test_minimal_siphons_use_a_candidate_budget():
    network = crnt.ReactionNetwork([("A -> B", 1)])

    assert network.minimal_siphons() == [["A"]]
    assert network.minimal_siphons(max_siphons=3) == [["A"]]
    with pytest.raises(ValueError, match="siphon enumeration exceeds the candidate limit"):
        network.minimal_siphons(max_siphons=2)


def test_boundary_equilibria_require_a_positive_point_with_the_same_totals():
    network = crnt.ReactionNetwork([("A -> B", 1)])

    assert network.decide_boundary_equilibria(totals=[1], zero_species=["A"]) is True
    assert network.decide_boundary_equilibria(totals=[1], zero_species=["B"]) is False
    assert network.decide_boundary_equilibria(totals=[0], zero_species=["A"]) is False


@pytest.mark.parametrize(
    ("totals", "zero_species", "error"),
    [
        ([], ["A"], "expected 1 conservation totals"),
        ([1], [], "at least one zero species"),
        ([1], ["C"], "does not occur in the network"),
        ([1], ["bad name"], "invalid species identifier"),
    ],
)
def test_boundary_equilibria_propagate_input_errors(totals, zero_species, error):
    network = crnt.ReactionNetwork([("A -> B", 1)])

    with pytest.raises(ValueError, match=error):
        network.decide_boundary_equilibria(totals, zero_species)


@pytest.mark.parametrize(
    ("reactions", "expected"),
    [
        ([("A -> B", 1)], False),
        ([("2X -> 3X", 6), ("3X -> 2X", 1), ("0 -> X", 6), ("X -> 0", 11)], True),
    ],
)
def test_multistationarity_returns_a_shared_real_decision(reactions, expected):
    decision = crnt.ReactionNetwork(reactions).decide_multistationarity()

    assert isinstance(decision, RealDecision)
    assert decision.is_true is expected
    assert bool(decision) is expected
    evidence = decision.evidence
    if expected:
        assert evidence is not None and len(evidence) == 2
    else:
        assert evidence is None


def test_brusselator_hurwitz_hopf_condition_on_steady_state():
    network = crnt.ReactionNetwork(
        [("0 -> X", "A"), ("X -> Y", "B"), ("2X+Y -> 3X", 1), ("X -> 0", 1)]
    )
    analysis = network.hurwitz_hopf_analysis()
    assert len(analysis.determinants) == 1
    assert analysis.is_spectral_hopf({"A": 2, "B": 5, "X": 2, "Y": "5/2"})
    assert not analysis.is_spectral_hopf({"A": 2, "B": 6, "X": 2, "Y": 3})


def test_hurwitz_hopf_default_spectral_symbol_avoids_lambda_rate_collision():
    network = crnt.ReactionNetwork([("X -> 0", "lambda")])
    analysis = network.hurwitz_hopf_analysis()
    assert analysis.characteristic_polynomial == E("s + lambda")
