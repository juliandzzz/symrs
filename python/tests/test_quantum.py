from fractions import Fraction
from math import sin

import pytest
from symrs import E, Expr
from symrs import quantum as q


def test_fermion_wick_contraction_and_fermi_reference():
    orbital = q.Orbital.concrete(0, space="occupied")
    create = q.SqExpr.create(orbital)
    annihilate = q.SqExpr.annihilate(orbital)
    identity = q.SqExpr(1)

    assert (annihilate * create + create * annihilate).normal_order() == identity
    assert (annihilate * create).wick_vev().scalar_value() == E(1)
    assert (create * annihilate).wick_vev("fermi").scalar_value() == E(1)
    assert (create * create).wick_expand().canonicalize_contractions().is_zero


def test_boson_hausdorff_and_commutator_expansions():
    orbital = q.Orbital.concrete(0)
    a = q.SqExpr.annihilate(orbital, statistics="boson")
    ad = q.SqExpr.create(orbital, statistics="boson")
    assert q.hausdorff(a, ad, 2) == a.normal_order() + q.SqExpr(1, statistics="boson")

    terms = {tuple(args): coefficient for args, coefficient in q.bch(E("A"), "B", 2)}
    assert terms[("A",)] == E(1)
    assert terms[("A", "B")] == E("1/2")
    assert ([0, 1], E("1/2")) in q.magnus(2)


def test_exact_angular_momentum_coefficients():
    assert q.wigner_3j((0, 0, 0), (0, 0, 0)) == E(1)
    assert q.wigner_3j((1, 1, 0), (1, 1, 0)) == E(0)
    assert q.wigner_6j(((0, 0, 0), (0, 0, 0))) == E(1)
    assert q.wigner_9j(((0, 0, 0), (0, 0, 0), (0, 0, 0))) == E(1)
    assert q.clebsch_gordan((1, 1, 2), (1, 1, 2)) == E(1)
    with pytest.raises(ValueError, match="negative"):
        q.wigner_3j((-1, 0, 0), (0, 0, 0))


def test_pauli_phases_and_bell_stabilizer_measurements():
    x, y = q.PauliString("X"), q.PauliString("Y")
    assert x * y == q.PauliString("Z", "i")
    assert not x.commutes_with(y)
    assert x.conjugate("h", 0) == q.PauliString("Z")

    tableau = q.StabilizerTableau(2)
    tableau.apply("h", 0)
    tableau.apply("cnot", 0, 1)
    assert tableau.measurement(q.PauliString("ZZ")) == 1
    assert tableau.measurement(q.PauliString("YY")) == -1
    assert tableau.measurement(q.PauliString("ZI")) is None


def test_exact_circuit_statevector_and_parameter_shift():
    bell = q.Circuit(2)
    bell.h(0)
    bell.cnot(0, 1)
    amplitudes = bell.statevector()
    assert all(isinstance(value, Expr) for value in amplitudes)
    assert amplitudes == [E("2**(1/2)/2"), E(0), E(0), E("2**(1/2)/2")]

    circuit = q.Circuit(1)
    theta = E("theta")
    circuit.ry(0, theta)
    observable = [[1, 0], [0, -1]]
    assert circuit.parameter_shift_gradient(observable, theta).eval_f64(
        {theta: 0.4}
    ) == pytest.approx(-sin(0.4))
    assert circuit.expectation(observable).eval_f64({theta: 0}) == pytest.approx(1)


def test_zx_rewrite_preserves_matrix_and_circuit_simplification():
    circuit = q.Circuit(1)
    circuit.h(0)
    circuit.h(0)
    assert circuit.simplify().gate_count == 0

    diagram = q.ZxDiagram.from_circuit(circuit)
    before = diagram.to_matrix()
    diagram.simplify_zx()
    assert diagram.to_matrix() == before == circuit.unitary()


def test_circuit_to_zx_and_simplify_respect_the_rewrite_budget():
    circuit = q.Circuit(2)
    circuit.cnot(0, 1)
    circuit.cnot(0, 1)
    diagram = circuit.to_zx()
    expected = circuit.unitary()

    assert diagram.to_matrix() == expected
    with pytest.raises(ValueError, match="rewrite budget"):
        diagram.simplify(max_steps=0)
    assert diagram.simplify() == circuit.to_zx().simplify() > 0
    assert diagram.to_matrix() == expected
    assert diagram.simplify(max_steps=0) == 0


def test_bell_partial_trace_and_amplitude_damping():
    bell = q.DensityMatrix.from_pure(["(1/2)**(1/2)", 0, 0, "(1/2)**(1/2)"])
    assert bell.purity() == E(1)
    mixed = bell.partial_trace([2, 2], [1])
    assert mixed.purity() == E("1/2")
    assert mixed.entry(0, 0) == (E("1/2"), E(0))

    channel = q.KrausMap.amplitude_damping(Fraction(1, 2))
    assert channel.is_trace_preserving() is True
    state = q.DensityMatrix.from_pure([0, 1])
    output = state.apply_channel(channel)
    assert output.entry(0, 0) == channel.apply(state).entry(0, 0)
    assert output.entry(0, 0) == (E("1/2"), E(0))
    assert output.purity() == E("1/2")


@pytest.mark.parametrize(
    ("name", "population"),
    [("depolarizing", "1/2"), ("dephasing", 1), ("bit_flip", 0), ("phase_flip", 1)],
)
def test_builtin_channels_certify_trace_preservation(name, population):
    channel = getattr(q.KrausMap, name)(1)
    assert channel.is_trace_preserving() is True
    state = q.DensityMatrix.from_pure([1, 0])
    assert channel.apply(state).entry(0, 0) == (E(population), E(0))


def test_complex_pure_state_and_uncertified_kraus_application():
    amplitude = "(1/2)**(1/2)"
    state = q.DensityMatrix.from_pure([amplitude, 0], [0, amplitude])
    assert state.entry(0, 1) == (E(0), E("-1/2"))
    lossy = q.KrausMap([([[1, 0], [0, 0]], [[0, 0], [0, 0]])])
    assert lossy.is_trace_preserving() is False
    with pytest.raises(ValueError):
        lossy.apply(state)
    with pytest.raises(ValueError):
        state.apply_channel(lossy)


def test_qkd_rates_and_npa_certificate():
    assert q.bb84_key_rate(0) == q.six_state_key_rate(E(0)) == E(1)
    assert q.e91_key_rate(0, "8**(1/2)") == E(1)
    assert q.cv_qkd_holevo(1, 1, 0, 0) == E(0)

    bounds = q.decoy_state_bounds(
        (2, "1/2/exp(2)", "1/10"), (1, "1/2/exp(1)", "1/5"), "1/10", "1/2", "6/5"
    )
    assert bounds.yield_lower.as_rational() == Fraction(3, 5)
    assert bounds.error_upper.as_rational() == Fraction(1, 12)

    moment = q.NpaMatrix()
    rows = moment.symbolic_matrix()
    assert moment.dimension == 9
    assert all(rows[i][i] == E(1) for i in range(moment.dimension))
    assert rows[1][3] == rows[3][1]
    assert q.verify_tsirelson_sos()
    with pytest.raises(ValueError):
        q.bb84_key_rate("11/10")


@pytest.mark.parametrize(("level", "dimension"), [("1", 5), ("1+AB", 9), ("2", 13)])
def test_npa_for_chsh_selects_the_requested_level(level, dimension):
    fixed = q.NpaMatrix.for_chsh(level)
    generic = q.NpaMatrix(level, 2, 2)

    assert fixed.dimension == dimension
    assert fixed.symbolic_matrix() == generic.symbolic_matrix()


def test_npa_for_chsh_defaults_and_rejects_an_invalid_level():
    assert q.NpaMatrix.for_chsh().dimension == 9
    with pytest.raises(ValueError, match="NPA level must be"):
        q.NpaMatrix.for_chsh("3")
