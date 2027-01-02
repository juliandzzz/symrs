"""Contracts for external HEP solver and event formats."""

from __future__ import annotations

import pytest
from symrs import S, Symbol, hep


def test_kira_yaml_exports_family_and_kinematics() -> None:
    family = hep.IntegralFamily.equal_mass_bubble(Symbol("m2"), S("s"))

    families, kinematics = family.to_kira_yaml("bubble")

    for entry in (
        "integralfamilies:",
        'name: "bubble"',
        "loop_momenta:",
        "top_level_sectors:",
        "propagators:",
        "m2",
    ):
        assert entry in families
    for entry in (
        "kinematics:",
        "incoming_momenta:",
        "outgoing_momenta:",
        "kinematic_invariants:",
        "scalarproduct_rules:",
        "s",
    ):
        assert entry in kinematics
    with pytest.raises(ValueError):
        family.to_kira_yaml("bubble: invalid")


def test_kira_and_fire_tables_import_into_the_cache() -> None:
    family = hep.IntegralFamily.massive_tadpole(1)
    kira = hep.parse_kira_tables("{tadpole[2] -> + tadpole[1]*((d-2)/2)}", "tadpole")
    fire = hep.parse_fire_tables('{{{19, {{7, "(d-2)/2"}}}}, {{19, {0, {2}}}, {7, {0, {1}}}}}', 0)
    expected = {(1,): 2}
    assert kira == fire

    certified = hep.IbpReductionCache()
    certified.import_and_verify_tables(family, kira, specialization={"d": 6})
    assert certified.lookup(family, (2,), specialization={"d": 6}) == expected
    assert certified.lookup(family, (2,)) is None

    external = hep.IbpReductionCache()
    external.import_external_tables(family, fire, specialization={"d": 6})
    assert external.lookup(family, (2,), specialization={"d": 6}) == expected
    assert external.lookup(family, (2,)) is None

    opposite = hep.parse_kira_tables("{tadpole[2] -> tadpole[1]*((2-d)/2)}", "tadpole")
    with pytest.raises(ValueError):
        certified.import_and_verify_tables(family, opposite, specialization={"d": 6})
    assert certified.lookup(family, (2,), specialization={"d": 6}) == expected


def test_form_roundtrips_tensor_dirac_and_exact_coefficients() -> None:
    text = "(2/3)*p2.p1 + i_*g_(1,mu,p1,5_) + e_(mu,nu,rho,sig) - x^(-2);"
    expression = hep.from_form_expr(text)
    encoded = hep.to_form_expr(expression)
    assert "p1.p2" in encoded
    assert "i_" in encoded
    assert hep.from_form_expr(encoded) == expression
    assert hep.from_form_expr("p2.p1") == hep.Momentum("p1").dot("p2")

    metric = hep.metric_tensor("mu", "nu")
    assert hep.tensor_to_form(metric) == "Local TensorExpr = d_(mu,nu);"
    assert hep.to_form_expr(hep.from_form_expr(hep.tensor_to_form(metric))) == "d_(mu,nu)"

    chain = hep.dirac_chain_to_form(["nu", hep.Momentum("p1"), "gamma5", "proj_l"], 2)
    assert chain == "Local DiracExpr = 1/2*g_(2,nu,p1,5_,7_);"
    assert hep.to_form_expr(hep.from_form_expr(chain)) == "1/2*g_(2,nu,p1,5_,7_)"
    assert hep.from_form_expr("g_(1,zeta)*g_(1,alpha)") != hep.from_form_expr(
        "g_(1,alpha)*g_(1,zeta)"
    )


@pytest.mark.parametrize("text", ["Symbols x;", "Local F = x", "x; y;", "d_(mu)", "1/0"])
def test_form_rejects_malformed_expression_fragments(text: str) -> None:
    with pytest.raises(ValueError):
        hep.from_form_expr(text)


def test_lhef_roundtrip_preserves_a_rambo_event() -> None:
    point = hep.Rambo(100.0, [0.105, 0.105]).generate([0.3, 0.6])
    incoming = [
        hep.LhefParticle(pdg, -1, (0, 0), (0, 0), hep.FourMomentum(50.0, (0.0, 0.0, pz)), 0.0)
        for pdg, pz in [(11, 50.0), (-11, -50.0)]
    ]
    event = hep.LhefEvent.from_phase_space_point(point, incoming, [(13, 0.105), (-13, 0.105)], 7)
    init = hep.LhefInit((11, -11), (50.0, 50.0), 4, [hep.LhefProcess(7, 1.0, 0.01, 1.0)])

    text = hep.write_lhef(init, [event])
    assert '<LesHouchesEvents version="3.0">' in text
    parsed_init, (parsed,) = hep.read_lhef(text)
    assert hep.write_lhef(parsed_init, [parsed]) == text
    assert parsed_init.processes[0].cross_section_error == 0.01
    assert parsed.process_id == 7
    assert parsed.weight == point.weight

    initial = [p for p in parsed.particles if p.status == -1]
    final = [p for p in parsed.particles if p.status == 1]
    assert [p.pdg_id for p in final] == [13, -13]
    for particle, momentum in zip(final, point.momenta):
        assert particle.mothers == (1, 2)
        assert particle.mass == 0.105
        assert particle.momentum.energy == momentum.energy
        assert particle.momentum.spatial == momentum.spatial
    total_in = initial[0].momentum + initial[1].momentum
    total_out = final[0].momentum + final[1].momentum
    assert total_out.energy == pytest.approx(total_in.energy, rel=1e-12)
    assert total_out.spatial == pytest.approx(total_in.spatial, abs=1e-12)

    for malformed in (text.replace('version="3.0"', 'version="2.0"'), text.replace("</event>", "")):
        with pytest.raises(ValueError):
            hep.read_lhef(malformed)


def test_lhef_respects_the_python_phase_space_particle_order() -> None:
    masses = [0.11, 0.22, 0.33]
    channel = hep.BreitWignerChannel(100.0, masses, (2, 0), 40.0, 3.0)
    point = channel.generate([0.3] * channel.dimensions)
    incoming = [
        hep.LhefParticle(pdg, -1, (0, 0), (0, 0), hep.FourMomentum(50.0, (0.0, 0.0, pz)), 0.0)
        for pdg, pz in [(11, 50.0), (-11, -50.0)]
    ]
    outgoing = list(zip([22, 11, -11], masses))
    event = hep.LhefEvent.from_phase_space_point(point, incoming, outgoing, 7)
    assert [particle.momentum.spatial for particle in event.particles[2:]] == [
        momentum.spatial for momentum in point.momenta
    ]
