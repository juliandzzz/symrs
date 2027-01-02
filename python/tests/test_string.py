"""End-to-end checks for the string-theory and companion tensor/Lie APIs."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from importlib import import_module

import pytest
from symrs import func, lie, symbols, tensor
from symrs.string import amplitudes, anomaly, bootstrap, cft, geometry, sugra


def test_string_namespaces_are_importable() -> None:
    assert import_module("symrs.string.cft") is cft
    assert import_module("symrs.string.geometry") is geometry


def test_free_field_ope_and_total_derivatives() -> None:
    algebra = cft.OpeAlgebra()
    current = cft.install_free_boson(algebra).field()
    fermion = cft.install_free_fermion(algebra).field()
    assert algebra.ope(current, current) == {2: cft.Field.one()}
    assert algebra.ope(fermion, fermion) == {1: cft.Field.one()}
    assert algebra.normal(fermion, fermion).is_zero()
    assert algebra.jacobi(current, current, current) == {}
    descendant = algebra.derivative(current)
    assert not descendant.is_zero()
    assert cft.is_total_derivative(algebra, descendant)
    assert cft.mod_total_derivative(algebra, descendant).is_zero()


@pytest.mark.parametrize("central_charge", [25, 26, 27])
def test_bosonic_brst_nilpotency_requires_26(central_charge: int) -> None:
    algebra = cft.OpeAlgebra()
    brst = cft.bosonic_brst(algebra, central_charge)
    residual = cft.brst_nilpotency_residual(algebra, brst.charge)
    assert residual.is_zero() == (central_charge == 26)


@pytest.mark.parametrize("central_charge", [14, 15, 16])
def test_rns_brst_nilpotency_requires_15(central_charge: int) -> None:
    algebra = cft.OpeAlgebra()
    brst = cft.rns_brst(algebra, central_charge)
    assert brst.nilpotency_residual(algebra).is_zero() == (central_charge == 15)


def test_single_valued_veneziano_equals_virasoro_shapiro() -> None:
    open_string = amplitudes.veneziano(8)
    closed_string = amplitudes.virasoro_shapiro(8)
    assert open_string.terms(2) == [(1, 1, (2,), Fraction(-1))]
    assert closed_string.terms(2) == []
    assert closed_string.terms(9) is None
    assert open_string.single_valued() == closed_string


def test_klt_kernel_depends_on_both_orderings() -> None:
    kinematics = [
        [0, -2, -12, 54, -40],
        [-2, 0, -6, 8, 0],
        [-12, -6, 0, -42, 60],
        [54, 8, -42, 0, -20],
        [-40, 0, 60, -20, 0],
    ]
    assert amplitudes.klt_kernel([1, 2], [1, 2], kinematics) == 36
    assert amplitudes.klt_kernel([1, 2], [2, 1], kinematics) == 24


def test_exact_mzv_and_modular_coefficients() -> None:
    zeta2, zeta3, zeta5 = (func("zeta", k) for k in (2, 3, 5))
    assert amplitudes.mzv_reduce([2, 3]) == 3 * zeta2 * zeta3 - Fraction(11, 2) * zeta5
    assert amplitudes.mzv_single_valued([3, 5]) == [((3, 5), -10), ((5, 3), -10)]
    e4 = amplitudes.eisenstein_qseries(4, 48)
    assert e4.terms() == [(0, 1), (24, 240), (48, 2160)]
    assert e4.coefficient(49) is None
    assert amplitudes.dedekind_eta(25).terms() == [(1, 1), (25, -1)]
    assert amplitudes.modular_discriminant(48).terms() == [(24, 1), (48, -24)]
    assert amplitudes.j_invariant(24).terms() == [(-24, 1), (0, 744), (24, 196884)]
    assert amplitudes.jacobi_theta(2, 27).terms() == [(3, 2), (27, 2)]


def test_modular_graph_laplacian_equations() -> None:
    assert amplitudes.mgf_c111().laplacian() == amplitudes.mgf_cusp_laurent(3).scale(6)
    c211 = amplitudes.mgf_c211()
    e2 = amplitudes.mgf_cusp_laurent(2)
    e4 = amplitudes.mgf_cusp_laurent(4)
    assert c211.laplacian() - c211.scale(2) == e4.scale(9) - e2 * e2


def test_d10_majorana_weyl_spinors_and_clifford_trace() -> None:
    signature = sugra.GammaSignature.lorentzian(10)
    spinors = signature.spinors()
    assert spinors.dimension == 32
    assert spinors.supports_majorana() and spinors.supports_weyl()
    assert spinors.supports_majorana_weyl()
    assert spinors.charge_conjugation.bilinear_symmetry(1) == 1
    gamma = sugra.GammaAlgebra(signature)
    i, j = tensor.Index.contravariant("i"), tensor.Index.contravariant("j")
    real, imaginary = gamma.trace([[i], [j]]).to_tensor_sums()
    assert real.terms[0][0] == 32
    assert imaginary.is_zero()
    sugra.verify_d10_cyclic_fierz()
    sugra.verify_d11_m2_fierz()
    assert sugra.pure_spinor_hilbert_dimensions(4) == [1, 16, 126, 672, 2772]


def test_exact_t8_contractions() -> None:
    def diagonal(*entries: int | Fraction) -> list[list[int | Fraction]]:
        return [
            [value if i == j else 0 for j in range(len(entries))] for i, value in enumerate(entries)
        ]

    # Repeating the unit two-form yields 24, including the double trace.
    form = [[0, 1], [-1, 0]]
    assert sugra.t8_f4([sugra.MetricSign.Positive] * 2, [form] * 4) == 24

    kx, ky = [1, 0, 0], [0, 1, 0]
    modes = [
        (kx, diagonal(0, 2, 5)),
        (kx, diagonal(0, 3, -1)),
        (ky, diagonal(7, 0, 4)),
        (ky, diagonal(2, 0, Fraction(1, 2))),
    ]
    assert sugra.t8_t8_r4([sugra.MetricSign.Positive] * 3, modes) == 2752


def test_buscher_is_a_symbolic_involution() -> None:
    a, u, b, phi = symbols("a", "u", "b", "phi")
    metric = [[a, u], [u, 2]]
    two_form = [[0, b], [-b, 0]]
    dual = sugra.buscher_t_duality(metric, two_form, phi, axis=0)
    assert (dual.metric[0][1] - b / a).without_conditions().simplify().is_zero()
    assert (dual.two_form[0][1] - u / a).without_conditions().simplify().is_zero()

    twice = dual.buscher(0)
    for i in range(2):
        for j in range(2):
            assert (twice.metric[i][j] - metric[i][j]).without_conditions().simplify().is_zero()
            assert (twice.two_form[i][j] - two_form[i][j]).without_conditions().simplify().is_zero()
    assert twice.dilaton.without_conditions() == phi
    assert dual.dilaton.conditions


def test_iib_sl2_t_generator_and_invalid_matrix() -> None:
    real, imag = symbols("x", "y")
    new_real, new_imag = sugra.iib_sl2_transform([[1, 1], [0, 1]], (real, imag))
    assert new_real.without_conditions() == real + 1
    assert new_imag.without_conditions() == imag
    with pytest.raises(ValueError):
        sugra.iib_sl2_transform([[2, 0], [0, 1]], (real, imag))


@pytest.mark.parametrize(
    ("gauge", "trace_coefficients"),
    [
        ([anomaly.GaugeFactor.so(32)], (Fraction(-1, 2), 0)),
        ([anomaly.GaugeFactor.e8()] * 2, (Fraction(-1, 60), Fraction(-1, 60))),
    ],
)
def test_10d_green_schwarz_exact_factorization(
    gauge: list[anomaly.GaugeFactor], trace_coefficients: tuple[Fraction | int, ...]
) -> None:
    certificate = anomaly.certify_green_schwarz_10d(gauge)
    assert certificate.x4 * certificate.x8 == anomaly.anomaly_polynomial_10d(gauge)
    assert certificate.x4.coefficient([anomaly.Invariant.p1()]) == 1
    for i, coefficient in enumerate(trace_coefficients):
        assert certificate.x4.coefficient([anomaly.Invariant.gauge_trace(i, 2)]) == coefficient
    assert certificate.x8.coefficient([anomaly.Invariant.p2()]) == Fraction(1, 96)


def test_iib_anomaly_vanishes_and_wrong_dimension_is_rejected() -> None:
    assert anomaly.type_iib_anomaly_vanishes()
    assert not anomaly.type_iib_anomaly().dilatini.is_zero
    with pytest.raises(ValueError):
        anomaly.certify_green_schwarz_10d([anomaly.GaugeFactor.e8()])


def test_6d_green_schwarz_certifies_a_charged_spectrum() -> None:
    gauge = [anomaly.GaugeFactor.su(2)]
    poly = anomaly.CharacteristicPolynomial
    p1 = poly.invariant(anomaly.Invariant.p1())
    t2 = poly.invariant(anomaly.Invariant.gauge_trace(0, 2))
    hypers = [
        anomaly.Hypermultiplet(2, 20, t2, (t2 * t2).scale(Fraction(1, 2))),
        anomaly.Hypermultiplet(1, 454, poly(), poly()),
    ]
    assert anomaly.gravitational_count_defect_6d(gauge, 1, hypers) == 0
    forms = [p1.scale(Fraction(3, 4)), p1.scale(Fraction(1, 4)) + t2.scale(Fraction(1, 2))]
    pairing = [[1, 0], [0, -1]]
    certificate = anomaly.certify_green_schwarz_6d(gauge, 1, hypers, forms, pairing)
    assert certificate.four_forms == forms
    assert certificate.pairing == pairing


def test_conformal_blocks_and_exact_crossing_bound() -> None:
    assert bootstrap.conformal_block_2d(0, 0, 2).evaluate_normalized(Fraction(1, 4), 0) == 1
    assert bootstrap.conformal_block_4d(4, 2, 3).verifies_casimir()
    assert bootstrap.radial_block(3, 3, 0, 2).homogeneous_level(2) == [
        Fraction(3, 8),
        Fraction(9, 20),
        Fraction(3, 8),
    ]
    table = bootstrap.crossing_derivatives_1d(0, Fraction(1, 2), 5)
    assert [entry.order for entry in table.entries] == [(0, n) for n in range(6)]
    # For the identity block at phi=1/2, crossing is (1-z) - z.
    assert [Fraction(value) for value in table.evaluate(4)] == [0, -2, 0, 0, 0, 0]
    # A gap at the exact threshold is itself excluded.
    assert bootstrap.certify_1d_gap_bound() == Fraction(8, 3)


def test_einstein_holographic_weyl_anomaly() -> None:
    metric = [int(i == j) for i in range(4) for j in range(4)]
    assert bootstrap.fefferman_graham_g2(4, metric, [3 * value for value in metric]) == [
        [Fraction(-int(i == j), 2) for j in range(4)] for i in range(4)
    ]
    assert bootstrap.EinsteinAnomaly(1, 1).a_equals_c_over_pi == Fraction(1, 8)
    assert bootstrap.holographic_weyl_anomaly_4d(36, 12) == Fraction(-3, 16)


@pytest.mark.parametrize(
    ("constructor", "hodge"),
    [
        (geometry.LatticePolytope.quintic, (1, 101)),
        (geometry.LatticePolytope.mirror_quintic, (101, 1)),
        (geometry.LatticePolytope.octic, (2, 86)),
        (geometry.LatticePolytope.bicubic, (2, 83)),
    ],
)
def test_reflexive_calabi_yau_hodge_numbers(
    constructor: Callable[[], geometry.LatticePolytope], hodge: tuple[int, int]
) -> None:
    polytope = constructor()
    assert polytope.is_reflexive()
    assert polytope.batyrev_hodge_numbers() == hodge
    assert polytope.polar_dual().batyrev_hodge_numbers() == hodge[::-1]


def test_quintic_period_mirror_map_and_gv_invariants() -> None:
    system = geometry.PicardFuchs.quintic()
    assert system.fundamental_period(3) == [1, 120, 113_400, 168_168_000]
    assert system.mirror_map(4) == [0, 1, 770, 1_014_275, 1_703_916_750]
    assert system.gv_invariants(4) == [2_875, 609_250, 317_206_375, 242_467_530_000]


@pytest.mark.parametrize(
    ("embedding_factory", "dimensions"),
    [
        (lie.RegularEmbedding.e8_to_e7_su2, [(1, 3), (56, 2), (133, 1)]),
        (lie.RegularEmbedding.e8_to_e6_su3, [(1, 8), (27, 3), (27, 3), (78, 1)]),
        (lie.RegularEmbedding.e8_to_so16, [(120,), (128,)]),
    ],
)
def test_e8_adjoint_branching(
    embedding_factory: Callable[[], lie.RegularEmbedding], dimensions: list[tuple[int, ...]]
) -> None:
    embedding = embedding_factory()
    parts = lie.branching_rule(lie.Irrep.adjoint(embedding.source), embedding)
    assert (
        sorted(tuple(factor.dimension for factor in part.factors) for part in parts) == dimensions
    )
    assert sum(part.dimension * part.multiplicity for part in parts) == 248


def test_e7_fundamental_u1_charges() -> None:
    embedding = lie.RegularEmbedding.e7_to_e6_u1()
    parts = lie.branching_rule(lie.Irrep.fundamental(embedding.source, 6), embedding)
    assert sorted((part.dimension, part.charges[0]) for part in parts) == [
        (1, -3),
        (1, 3),
        (27, -1),
        (27, 1),
    ]


def test_so10_vector_branches_to_pati_salam() -> None:
    embedding = lie.RegularEmbedding.so10_to_pati_salam()
    parts = lie.branching_rule(lie.Irrep.fundamental(embedding.source, 0), embedding)
    assert sorted(tuple(factor.dimension for factor in part.factors) for part in parts) == [
        (1, 2, 2),
        (6, 1, 1),
    ]


def test_fermionic_tensor_squares_vanish_but_bosonic_tensors_keep_their_default() -> None:
    theta = tensor.TensorHead("theta", [], grading="fermionic")
    scalar = tensor.TensorHead("s", [])
    assert theta.grading == tensor.Grading.Fermionic
    assert scalar.grading == tensor.Grading.Bosonic

    odd = tensor.TensorFactor(theta, [])
    even = tensor.TensorFactor(scalar, [])
    assert tensor.TensorSum([(1, tensor.TensorProduct([odd, odd]))]).canonicalize().is_zero()
    assert not tensor.TensorSum([(1, tensor.TensorProduct([even, even]))]).canonicalize().is_zero()


def test_two_odd_tensor_heads_anticommute() -> None:
    chi = tensor.TensorFactor(tensor.TensorHead("chi", [], grading="fermionic"), [])
    psi = tensor.TensorFactor(tensor.TensorHead("psi", [], grading="fermionic"), [])
    chi_psi = tensor.TensorProduct([chi, psi])
    psi_chi = tensor.TensorProduct([psi, chi])
    assert tensor.TensorSum([(1, chi_psi), (1, psi_chi)]).canonicalize().is_zero()
    assert not tensor.TensorSum([(1, chi_psi), (-1, psi_chi)]).canonicalize().is_zero()


def test_covariant_leibniz_preserves_odd_derivative_signs() -> None:
    a = tensor.Index.covariant("a")
    da = tensor.CovariantDerivative(a, grading=tensor.Grading.Fermionic)
    psi = tensor.TensorFactor(tensor.TensorHead("psi", [], grading="fermionic"), [])
    chi = tensor.TensorFactor(tensor.TensorHead("chi", [], grading="fermionic"), [])
    lifted = tensor.CovariantExpr.from_tensor_sum(
        tensor.TensorSum([(1, tensor.TensorProduct([psi, chi]))])
    )
    differentiated = lifted.differentiate(da).canonicalize()

    undifferentiated_psi = tensor.CovariantFactor(psi)
    undifferentiated_chi = tensor.CovariantFactor(chi)
    derived_psi = tensor.CovariantFactor(psi, [da])
    derived_chi = tensor.CovariantFactor(chi, [da])
    expected = tensor.CovariantExpr(
        [
            (1, tensor.CovariantTerm([derived_psi, undifferentiated_chi])),
            (-1, tensor.CovariantTerm([undifferentiated_psi, derived_chi])),
        ]
    )
    assert derived_psi.grading == tensor.Grading.Bosonic
    assert differentiated == expected.canonicalize()


def test_covariant_ricci_commutator_and_derivative_sorting() -> None:
    scalar = tensor.TensorFactor(tensor.TensorHead("phi", []), [])
    expression = tensor.CovariantExpr([(1, tensor.CovariantTerm([tensor.CovariantFactor(scalar)]))])
    a, b = tensor.Index.covariant("a"), tensor.Index.covariant("b")
    da, db = tensor.CovariantDerivative(a), tensor.CovariantDerivative(b)
    riemann = tensor.CovariantConnection.torsion_free("g", "R")
    torsionful = tensor.CovariantConnection.torsionful("g", "R", "T")
    assert riemann.commutator(a, b, expression).is_zero()
    assert not torsionful.commutator(a, b, expression).is_zero()
    assert riemann.sort_derivatives(expression.differentiate(da).differentiate(db)) == (
        riemann.sort_derivatives(expression.differentiate(db).differentiate(da))
    )


def test_covariant_ibp_retains_the_torsion_trace() -> None:
    a = tensor.Index.covariant("a")
    vector = tensor.TensorFactor(
        tensor.TensorHead("J", [tensor.Variance.Contravariant]), [tensor.Index.contravariant("a")]
    )
    divergence = tensor.CovariantExpr(
        [
            (
                1,
                tensor.CovariantTerm(
                    [
                        tensor.CovariantFactor(vector, [tensor.CovariantDerivative(a)]),
                    ]
                ),
            )
        ]
    )
    riemann = tensor.CovariantConnection.torsion_free("g", "R")
    torsionful = tensor.CovariantConnection.torsionful("g", "R", "T")
    assert riemann.normalize_ibp(divergence).is_zero()
    residual = torsionful.integrate_by_parts(divergence, 0, 0)
    assert not residual.is_zero()
    assert torsionful.normalize_ibp(divergence) == residual
    assert torsionful.normalize_ibp(residual) == residual
