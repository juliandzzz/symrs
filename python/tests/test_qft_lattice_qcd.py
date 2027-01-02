"""End-to-end tests for the symbolic lattice QCD bindings."""

from __future__ import annotations

from fractions import Fraction
from struct import unpack

import pytest
from symrs import E, func
from symrs.qft import lattice


@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        ("wilson", (Fraction(1), Fraction(0))),
        ("tree_symanzik", (Fraction(5, 3), Fraction(-1, 12))),
        ("iwasaki", (Fraction(456, 125), Fraction(-331, 1000))),
        ("dbw2", (Fraction(7669, 625), Fraction(-1761, 1250))),
    ],
)
def test_improved_gauge_coefficients_are_exact(factory, expected):
    action = getattr(lattice.GaugeAction, factory)()
    c0, c1, c2, c3 = action.coefficients
    assert (c0, c1) == expected
    assert (c2, c3) == (0, 0)
    assert c0 + 8 * c1 + 8 * c2 + 16 * c3 == 1


def test_nonplanar_gauge_normalization_uses_distinct_loop_weights():
    action = lattice.GaugeAction.custom(0, 0, Fraction(1, 16), Fraction(1, 32))
    assert action.coefficients == (0, 0, Fraction(1, 16), Fraction(1, 32))


def test_wilson_plaquette_and_mean_link_are_exact():
    assert lattice.wilson_plaquette_one_loop(3, Fraction(1, 2)) == E(Fraction(11, 12))
    assert lattice.plaquette_u0(Fraction(1, 16)) == E(Fraction(1, 2))
    assert lattice.wilson_u0_one_loop(3, 1) == E(Fraction(11, 12))


def test_watson_integral_at_zero_mass():
    assert lattice.watson_integral() == pytest.approx(0.15493339023106021, rel=0, abs=1e-10)


def test_clover_and_wilson_propagators_agree_at_zero_background():
    wilson = lattice.FermionAction.wilson(mass=2)
    clover = lattice.FermionAction.clover(mass=2, c_sw=Fraction(3, 2))
    momentum = [0] * 4
    expected = [[E(Fraction(i == j, 2)) for j in range(4)] for i in range(4)]
    assert wilson.propagator(momentum) == expected
    assert clover.propagator(momentum) == expected
    with pytest.raises(ValueError):
        lattice.GaugeAction.custom(1, 1)


def test_axis_symanzik_series_cancels_the_a_squared_term():
    action = lattice.GaugeAction.tree_symanzik()
    assert action.axis_kernel_taylor(1, order=4, spacing=2) == E(1)
    assert action.axis_kernel_taylor(1, order=6, spacing=2) == E(Fraction(37, 45))


def test_octahedral_and_axis_stabilizers():
    rest = lattice.CubicGroup()
    axis = lattice.CubicGroup((0, -2, 0))
    assert (rest.order, axis.order) == (96, 16)
    assert axis.name == "Dic4"
    assert len(rest.character_table()) == 16
    assert rest.subduce(0) == {"A1g": 1}
    assert rest.subduce(5) == {"G2g": 1, "Hg": 1}


@pytest.mark.parametrize(
    ("q_squared", "expected"),
    [
        (-1.0, -5.557262180838142),
        (0.1, -4.843207867396134),
        (0.25, -2.288851175079215),
        (0.5, 0.312058047452112),
        (1.5, 1.375191534853846),
    ],
)
def test_luscher_s_wave_against_high_precision_poisson_sum(q_squared, expected):
    result = lattice.luscher_zeta(q_squared, abs_tol=1e-11)
    assert result.value == pytest.approx(expected, rel=0, abs=1e-11)


def test_luscher_zero_mode_is_a_pole_unless_subtracted():
    with pytest.raises(ValueError):
        lattice.luscher_zeta(0.0)
    result = lattice.luscher_zeta(0.0, subtract_zero_mode=True)
    assert result.value == pytest.approx(-2.51448942183497, rel=0, abs=1e-10)


@pytest.mark.parametrize(("degree", "expected"), [(2, 0.017560588900948), (4, 0.034640463554717)])
def test_luscher_moving_frame_axial_multipoles(degree, expected):
    result = lattice.luscher_zeta(-1.0, momentum=(0, 0, 1), gamma=1.25, l=degree, m=0)
    assert result.value == pytest.approx(expected, rel=0, abs=1e-10)


def test_zeta_weight_normalization_of_exact_inputs_can_be_evaluated():
    weight = lattice.luscher_zeta_weight(12, 0, 3, 2)
    assert float(weight) == pytest.approx(0.3591742442503331, rel=0, abs=1e-14)
    with pytest.raises(ValueError):
        lattice.luscher_zeta_weight(12, 0, 3, Fraction(1, 2))


def test_axial_quantization_mixes_s_and_d_waves():
    block = lattice.LuscherQuantization("axis_A1_even", cot_delta=[0, 0], w00=0, w20=1, w40=0)
    assert block.partial_waves == [0, 2]
    assert block.matrix[0] == [E(0), E(1)]
    assert block.matrix[1][0] == E(1)
    assert block.determinant == E(-1)


def test_chpt_at_equal_log_scales_reduces_to_tree_level():
    assert lattice.chpt_su2_pion_nlo(4, 2, 4, 4) == (E(4), E(2))
    assert lattice.chpt_su3_pion_nlo(4, 4, 2, 4, (0, 0, 0, 0)) == (E(4), E(2))
    # The first shell has six vectors of unit length, each weighted by 4 / 2.
    assert lattice.chpt_shape_g1(2, squared_radius=1) == 12 * func("BesselK", 1, 2)
    with pytest.raises(ValueError):
        lattice.chpt_shape_g1(0, squared_radius=1)


def test_identity_gauge_field_has_zero_force_and_action():
    identity = [[1 + 0j, 0j], [0j, 1 + 0j]]
    field = lattice.GaugeField([2, 2], [identity] * 8)
    action = lattice.LoopGaugeAction.wilson([2, 2])
    force = action.force([0, 0], 0)
    assert action.evaluate(field) == 0.0
    assert force.evaluate(field) == [[0j, 0j], [0j, 0j]]
    assert force.staples
    assert "gauge_force" in force.to_c(2)
    assert "gauge_force" in force.to_rust(2)
    plaquette = lattice.LinkPath([0, 0], [1, 2, -1, -2])
    assert plaquette.evaluate(field) == identity
    assert "<svg" in plaquette._repr_svg_()


def test_lime_roundtrip_preserves_message_flags_and_zero_padding():
    first = lattice.LimeRecord("ildg-format", b"x", message_end=False)
    last = lattice.LimeRecord("ildg-binary-data", b"01234567", message_begin=False)
    encoded = lattice.encode_lime([first, last])
    assert unpack(">IHHQ", encoded[:16]) == (0x456789AB, 1, 0x8000, 1)
    assert encoded[144:152] == b"x" + bytes(7)
    assert unpack(">IHHQ", encoded[152:168]) == (0x456789AB, 1, 0x4000, 8)
    decoded = lattice.decode_lime(encoded)
    assert [record.record_type for record in decoded] == ["ildg-format", "ildg-binary-data"]
    assert [record.payload for record in decoded] == [b"x", b"01234567"]
    assert lattice.encode_lime(decoded) == encoded


def test_lime_rejects_truncated_record_and_unterminated_message():
    record = lattice.LimeRecord("ildg-format", b"x")
    with pytest.raises(ValueError):
        lattice.decode_lime(lattice.encode_lime([record])[:-1])
    with pytest.raises(ValueError):
        lattice.encode_lime([lattice.LimeRecord("ildg-format", b"x", message_end=False)])


def test_ildg_payload_formula_and_chroma_roundtrip():
    ildg = lattice.IldgFormat(64, (2, 3, 5, 7))
    assert ildg.payload_bytes == 2 * 3 * 5 * 7 * 4 * 3 * 3 * 2 * 8
    assert lattice.IldgFormat.from_xml(ildg.to_xml()).to_xml() == ildg.to_xml()
    text = """<chroma><Param><nrow>2 3 5 7</nrow>
      <InlineMeasurements><elem><Name>PROPAGATOR</Name><Frequency>3</Frequency>
      <Param><FermionAction><FermAct>CLOVER</FermAct></FermionAction></Param>
      </elem></InlineMeasurements></Param>
      <Cfg><cfg_type>ILDG</cfg_type><cfg_file>test.lime</cfg_file></Cfg></chroma>"""
    chroma = lattice.ChromaConfig.from_xml(text)
    assert tuple(chroma.dimensions) == (2, 3, 5, 7)
    assert chroma.inline_measurements == [("PROPAGATOR", 3)]
    assert tuple(chroma.fermion_actions) == ("CLOVER",)
    assert lattice.ChromaConfig.from_xml(chroma.to_xml()).cfg_file == "test.lime"


def test_chroma_disallows_external_entities():
    xml = '<!DOCTYPE chroma [<!ENTITY x SYSTEM "file:///etc/passwd">]><chroma>&x;</chroma>'
    with pytest.raises(ValueError):
        lattice.ChromaConfig.from_xml(xml)


def test_wick_sign_changes_when_two_fields_are_exchanged():
    quark = lattice.WickField("s", "sink", 0, 1, vertex="sink")
    antiquark = lattice.WickField("s", "source", 1, 2, barred=True, vertex="source")
    forward = lattice.wick_contract(lattice.WickOperator([(1, [quark, antiquark], [])]))
    backward = lattice.wick_contract(lattice.WickOperator([(1, [antiquark, quark], [])]))
    assert len(forward.terms) == len(backward.terms) == 1
    assert forward.terms[0].coefficient == E(1)
    assert backward.terms[0].coefficient == E(-1)
    assert "<svg" in forward.terms[0]._repr_svg_()


def test_isospin_does_not_contract_different_flavors():
    quark = lattice.WickField("u", "sink", 0, 0)
    antiquark = lattice.WickField("d", "source", 0, 0, barred=True)
    polynomial = lattice.WickOperator([(1, [quark, antiquark], [])])
    assert not lattice.wick_contract(polynomial, isospin=True).terms


def test_two_charged_pions_keep_direct_minus_exchange_signs():
    def pair(label, side, reverse):
        site = f"{side}_{label}"
        anti, quark = ("u", "d") if reverse else ("d", "u")
        return [
            lattice.WickField(anti, site, 0, 0, barred=True, vertex=label),
            lattice.WickField(quark, site, 0, 0, vertex=label),
        ]

    sink = lattice.WickOperator([(1, pair("a", "sink", False) + pair("b", "sink", False), [])])
    source = lattice.WickOperator([(1, pair("a", "src", True) + pair("b", "src", True), [])])
    result = lattice.wick_contract(sink, source)
    assert result.pairings == len(result.terms) == 4
    assert sorted(term.topology for term in result.terms) == ["box", "box", "crossed", "direct"]
    for term in result.terms:
        assert term.coefficient == E(-1 if term.connected else 1)


def test_portable_exchange_roundtrip_recovers_native_operator():
    fields = [
        lattice.WickField("u", "sink", 0, 0),
        lattice.WickField("d", "sink", 1, 0, barred=True),
    ]
    wick = lattice.WickOperator([(1, fields, [])])
    projector_seed = lattice.LatticeInterpolator(0, parity=-1)
    operator = lattice.ExchangeOperator.from_wick("pi-plus", [0, 0, 0], wick, projector_seed)
    series = lattice.CorrelatorSeries("pi-plus", "pi-plus", [(0, 1.5, -0.25), (2, 0.125, 0.0)])
    exchange = lattice.LatticeExchange([operator], [series])
    from_xml = lattice.LatticeExchange.from_xml(exchange.to_xml())
    decoded = lattice.LatticeExchange.from_json(from_xml.to_json())
    assert decoded.correlators[0].samples == [(0, 1.5, -0.25), (2, 0.125, 0.0)]
    interp = decoded.operators[0].interpolator
    assert interp is not None and interp.parity == -1
    assert [f.flavor for f in decoded.operators[0].to_wick().terms[0][1]] == ["u", "d"]


def test_scidac_checksum_preserves_unsigned_32_bit_words():
    checksum = lattice.ScidacChecksum(0x01234567, 0xFEEDC0DE)
    decoded = lattice.ScidacChecksum.from_xml(checksum.to_xml())
    assert (decoded.suma, decoded.sumb) == (0x01234567, 0xFEEDC0DE)
