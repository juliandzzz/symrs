"""Exact crypto test vectors, certificates, and Python boundary failures."""

from fractions import Fraction

import pytest
from symrs.crypto import (
    BooleanGroebnerBasis,
    CyclotomicRing,
    FiniteExtField,
    FqGroebnerBasis,
    LatticeBasis,
    LinearCode,
    PrimeCurve,
    R1csSystem,
    ReedSolomonCode,
    VeluIsogeny,
    babai_nearest_plane,
    bkz_reduce,
    lll_reduce,
)


def _assert_row_transform(
    original: list[list[int]], reduced: list[list[int]], transform: list[list[int]]
) -> None:
    assert reduced == [[row[0] * x + row[1] * y for x, y in zip(*original)] for row in transform]
    first, second = transform
    assert abs(first[0] * second[1] - first[1] * second[0]) == 1


def _bits(value: int) -> list[int]:
    return [(value >> i) & 1 for i in range(value.bit_length())]


def test_lll_returns_exact_unimodular_transform() -> None:
    rows = [[1 << 100, 0], [0, 1]]

    reduced, transform = lll_reduce(rows, delta=Fraction(99, 100))

    _assert_row_transform(rows, reduced, transform)
    assert reduced == [[0, 1], [1 << 100, 0]]


def test_lattice_basis_lll_default_and_explicit_options() -> None:
    rows = [[3, 0], [0, 2]]
    basis = LatticeBasis(rows)

    reduced, transform = basis.lll()
    assert reduced == [[0, 2], [3, 0]]
    _assert_row_transform(rows, reduced, transform)
    assert basis.lll(delta=Fraction(1, 3), max_steps=1) == (rows, [[1, 0], [0, 1]])
    with pytest.raises(RuntimeError, match="step budget"):
        basis.lll(max_steps=1)


def test_full_rank_bkz_finds_shortest_vector() -> None:
    rows = [[3, 0], [1, 2]]

    reduced, transform = bkz_reduce(rows, block_size=2)

    _assert_row_transform(rows, reduced, transform)
    assert sum(coordinate**2 for coordinate in reduced[0]) == 5


def test_babai_returns_vector_and_coefficients_for_fractional_target() -> None:
    vector, coefficients = babai_nearest_plane([[2, 0], [0, 3]], [Fraction(7, 3), Fraction(-5, 3)])

    assert vector == [2, -3]
    assert coefficients == [1, -1]


def test_lattice_reports_invalid_rows_and_lovasz_parameter() -> None:
    with pytest.raises(ValueError, match="dimension"):
        lll_reduce([[1, 0], [1]])
    with pytest.raises(ValueError, match="strictly between"):
        lll_reduce([[1]], delta=Fraction(1, 4))
    with pytest.raises(ValueError, match="positive"):
        bkz_reduce([[1, 0], [0, 1]], 2, max_nodes=0)


def test_lattice_lovasz_budget_exhaustion_does_not_return_partial_result() -> None:
    with pytest.raises(RuntimeError, match="step budget"):
        lll_reduce([[3, 0], [1, 2]], max_steps=1)


def test_aes_extension_field_arithmetic() -> None:
    field = FiniteExtField(2, _bits(0x11B))
    alpha = field.element([0, 1])
    left = field.element(_bits(0x57))
    right = field.element(_bits(0x83))

    assert field.degree == 8
    assert field.cardinality == 256
    assert (left * right).coefficients == _bits(0xC1)
    assert field.element(_bits(0x53)).inverse().coefficients == _bits(0xCA)
    assert left + left == field.constant(0)
    assert left.pow(256) == left
    assert alpha.frobenius() == alpha.pow(2)
    assert alpha.minimal_polynomial() == _bits(0x11B)
    assert alpha.trace() == 0
    assert alpha.norm() == 1


def test_extension_field_rejects_reducibility_zero_inverse_and_foreign_operands() -> None:
    with pytest.raises(ValueError, match="reducible"):
        FiniteExtField(2, [1, 0, 1])

    field = FiniteExtField(2, _bits(0x11B))
    other = FiniteExtField(2, [1, 1, 1])
    with pytest.raises(ZeroDivisionError):
        field.constant(0).inverse()
    with pytest.raises(ValueError, match="different extension fields"):
        field.constant(1) * other.constant(1)
    assert other.constant(1) not in field
    assert field.constant(1) in field


def test_boolean_basis_uses_implicit_squarefree_equations() -> None:
    basis = BooleanGroebnerBasis(2, [[0b11, 0]])  # xy + 1

    assert not basis.is_unit
    assert basis.reduce([0b01, 0]) == []  # x + 1 follows from xy + 1
    assert basis.reduce([0b10, 0]) == []
    assert BooleanGroebnerBasis(2, [[0]]).is_unit


def test_prime_field_groebner_basis_reduces_implied_equation() -> None:
    basis = FqGroebnerBasis(5, 2, [[([2, 0], 2), ([0, 1], 7)], [([1, 1], 1), ([0, 0], 1)]])

    assert len(basis.polynomials) == 3
    assert all(terms[0][1] == 1 for terms in basis.polynomials)
    assert basis.reduce([([0, 2], 1), ([1, 0], 4)]) == []


def test_groebner_boundaries_report_invalid_masks_and_exhaustion() -> None:
    with pytest.raises(ValueError, match="outside"):
        BooleanGroebnerBasis(2, [[0b100]])
    with pytest.raises(RuntimeError, match="work budget"):
        FqGroebnerBasis(5, 1, [[([2], 1)]], max_work=0)


def test_cyclotomic_ntt_multiplies_with_negacyclic_wrap() -> None:
    ring = CyclotomicRing(4, 17)

    assert ring.multiply_ntt([1, 2, 3, 4], [5, 6, 7, 8]) == [12, 15, 2, 9]
    assert ring.multiply_ntt([0, 0, 0, 1], [0, 1]) == [16, 0, 0, 0]


def test_cyclotomic_ntt_rejects_incompatible_modulus_and_exhaustion() -> None:
    with pytest.raises(ValueError, match="prime modulus"):
        CyclotomicRing(4, 13).multiply_ntt([1], [1])
    with pytest.raises(RuntimeError, match="root search exhausted"):
        CyclotomicRing(4, 17).multiply_ntt([1], [1], candidate_limit=0)


def test_prime_curve_group_operations_and_pairings() -> None:
    curve = PrimeCurve(7, 0, 2)
    p = curve.point(0, 3)
    q = curve.point(3, 1)

    assert curve.mul(p, 2) == curve.add(p, p) == curve.negate(p)
    assert curve.mul(p, 3).is_identity
    assert curve.identity().coordinates is None
    assert curve.weil_pairing(p, q, 3) == 4
    assert curve.weil_pairing(curve.mul(p, 2), q, 3) == 2
    assert curve.tate_pairing(p, q, 3) == 4
    assert curve.tate_pairing(p, p, 3) == 1


def test_prime_curve_rejects_off_curve_and_foreign_points() -> None:
    curve = PrimeCurve(7, 0, 2)
    with pytest.raises(ValueError, match="curve equation"):
        curve.point(1, 0)
    with pytest.raises(ValueError, match="different elliptic curve"):
        curve.add(curve.identity(), PrimeCurve(13, 2, 2).identity())


def test_velu_isogeny_quotients_and_maps_points() -> None:
    curve = PrimeCurve(13, 2, 2)
    generator = curve.point(12, 5)
    isogeny = VeluIsogeny.from_generator(generator, 3)

    assert isogeny.degree == 3
    assert isogeny.target.coefficients == (4, 9)
    assert isogeny.evaluate(generator).is_identity
    assert isogeny.evaluate(curve.point(2, 1)).coordinates == (2, 5)
    assert curve.velu_isogeny(isogeny.kernel).target == isogeny.target
    with pytest.raises(ValueError, match="not a subgroup"):
        curve.velu_isogeny([generator])


def test_r1cs_distinguishes_underconstraint_uniqueness_and_no_witness() -> None:
    square = ([(1, 1)], [(1, 1)], [(2, 1)])
    bind_output = ([(2, 1)], [(0, 1)], [(3, 1)])
    underconstrained = R1csSystem(7, 4, [square])
    constrained = R1csSystem(7, 4, [square, bind_output])

    first, second = underconstrained.find_underconstrained_witnesses([(1, 3)])

    assert first[:3] == second[:3] == [1, 3, 2]
    assert first[3] != second[3]
    assert underconstrained.check_witness(first)
    assert underconstrained.check_witness(second)
    assert constrained.find_underconstrained_witnesses([(1, 3)]) == [[1, 3, 2, 2]]
    assert constrained.find_underconstrained_witnesses([(1, 3), (3, 1)]) == []
    assert not constrained.check_witness([1, 3, 2, 1])


def test_r1cs_rejects_invalid_witness_shape_or_constant_wire() -> None:
    system = R1csSystem(7, 2, [])
    with pytest.raises(ValueError, match="witness entries"):
        system.check_witness([1])
    with pytest.raises(ValueError, match="wire zero"):
        system.check_witness([0, 1])


def test_r1cs_to_qap_interpolates_and_returns_witness_quotient() -> None:
    square = ([(1, 1)], [(1, 1)], [(2, 1)])
    bind_output = ([(2, 1)], [(0, 1)], [(3, 1)])
    qap = R1csSystem(7, 4, [square, bind_output]).to_qap()

    assert qap.vanishing == [0, 6, 1]
    assert qap.wire_polynomials(1) == ([1, 6], [1, 6], [])
    assert qap.witness_polynomials([1, 3, 2, 2]) == ([3, 6], [3, 5], [2])
    assert qap.witness_quotient([1, 3, 2, 2]) == [2]
    assert qap.witness_quotient([1, 3, 2, 3]) is None


def test_qap_propagates_domain_and_witness_errors() -> None:
    empty = ([], [], [])
    with pytest.raises(ValueError, match="more distinct points"):
        R1csSystem(2, 1, [empty] * 3).to_qap()

    qap = R1csSystem(7, 2, [empty]).to_qap()
    with pytest.raises(ValueError, match="wire zero"):
        qap.witness_quotient([0, 1])


def test_linear_code_encodes_in_canonical_basis() -> None:
    code = LinearCode(5, 4, [[0, 2, 4, 1], [0, 4, 3, 2], [1, 0, 0, 3]])

    assert code.dimension == 2
    assert code.generator_rref == [[1, 0, 0, 3], [0, 1, 2, 3]]
    assert code.encode([2, 4]) == [2, 4, 3, 3]
    assert code.syndrome(code.encode([2, 4])) == [0, 0]
    assert code.dual().dual() == code


def test_reed_solomon_decodes_two_errors_including_evaluation_at_zero() -> None:
    code = ReedSolomonCode(7, 3, [3, 0, 6, 2, 4, 1, 5])
    word = code.encode([4, 2, 3])
    received = [0, 6, *word[2:]]

    assert code.correction_radius == 2
    assert word == [2, 4, 5, 6, 4, 2, 5]
    assert code.encode_systematic(word[:3]) == word
    assert code.syndrome(received) == [0, 6, 4, 5]
    assert code.decode(received) == (word, [(0, 5), (1, 2)])


def test_reed_solomon_membership_distinguishes_non_codewords_from_invalid_words() -> None:
    code = ReedSolomonCode(7, 2, [2, 0, 5, 1])
    word = code.encode([3, 1])

    assert code.contains(word)
    assert not code.contains([0, *word[1:]])
    with pytest.raises(ValueError, match="vector has length"):
        code.contains(word[:-1])
    with pytest.raises(ValueError, match="not a canonical residue"):
        code.contains([7, *word[1:]])


def test_reed_solomon_rejects_duplicate_points_and_uncorrectable_input() -> None:
    with pytest.raises(ValueError, match="evaluation points"):
        ReedSolomonCode(5, 2, [0, 1, 1])
    with pytest.raises(ValueError, match="no codeword certified"):
        ReedSolomonCode(5, 1, [0, 1]).decode([1, 2])
