"""Exact end-to-end checks for the four QFT namespaces."""

from __future__ import annotations

from fractions import Fraction
from importlib import import_module
from math import prod

import pytest
from symrs import E
from symrs.qft import hilbert, lattice, seiberg_witten, superspace


@pytest.mark.parametrize("name", ["hilbert", "lattice", "seiberg_witten", "superspace"])
def test_qft_namespaces_are_importable(name: str) -> None:
    qft = import_module("symrs.qft")
    assert import_module(f"symrs.qft.{name}") is getattr(qft, name)


def test_scalar_hilbert_series_removes_eom_and_total_derivatives() -> None:
    scalar = hilbert.Field(hilbert.FieldKind.scalar())
    series = hilbert.hilbert_series([scalar], max_dimension_twice=16)
    assert series.max_dimension_twice == 16
    assert scalar.kind.dimension_twice == 2
    assert scalar.kind.lorentz_highest_weights(2) == (2, 2)
    assert scalar.gauge == hilbert.GaugeRep()
    assert scalar.flavors == 1
    assert hilbert.hilbert_coefficient([scalar], [4], 2) == 0
    assert (16, [4], 4, 1) in series.terms()
    assert series.total_at_dimension_twice(15) == 0
    assert series.total_at_dimension_twice(16) == 2
    assert series.total_at_dimension_twice(17) is None
    assert hilbert.hilbert_series([], 0).terms() == [(0, [], 0, 1)]


def test_hilbert_projection_respects_statistics_and_lorentz_chirality() -> None:
    doublet = hilbert.GaugeRep(weak_highest_weight=1)
    assert doublet.color.dynkin_labels == (0, 0)
    assert doublet.weak_highest_weight == 1
    assert doublet.abelian_charge == 0
    scalar = hilbert.FieldKind.scalar()
    assert hilbert.hilbert_coefficient([hilbert.Field(scalar, doublet)], [2], 0) == 0
    assert hilbert.hilbert_coefficient([hilbert.Field(scalar, doublet, 2)], [2], 0) == 1
    left, right = hilbert.Chirality.Left, hilbert.Chirality.Right
    assert hilbert.FieldKind.weyl(right).lorentz_highest_weights(2) == (2, 3)
    photon = [hilbert.Field(hilbert.FieldKind.field_strength(side)) for side in (left, right)]
    assert [hilbert.hilbert_coefficient(photon, [n, 4 - n], 0) for n in range(5)] == [1, 0, 1, 0, 1]


def test_majorana_gravitino_and_weyl_curvature_parity() -> None:
    sides = (hilbert.Chirality.Left, hilbert.Chirality.Right)
    fields = [hilbert.Field(hilbert.FieldKind.weyl_curvature(s)) for s in sides]
    fields += [hilbert.Field(hilbert.FieldKind.gravitino_curvature(s)) for s in sides]
    series = hilbert.hilbert_series_parity(fields, 28)
    assert fields[2].kind.dimension_twice == fields[3].kind.dimension_twice == 5
    assert fields[2].kind.lorentz_highest_weights(2) == (5, 2)
    assert fields[3].kind.lorentz_highest_weights(2) == (2, 5)
    assert [series.total_at_dimension_twice(2 * d) for d in range(1, 15)] == [
        (0, 0),
        (0, 0),
        (0, 0),
        (1, 1),
        (1, 1),
        (1, 1),
        (1, 1),
        (2, 1),
        (3, 3),
        (6, 5),
        (8, 8),
        (16, 14),
        (22, 22),
        (52, 50),
    ]
    assert hilbert.hilbert_parity_coefficient(fields, [1, 1, 1, 1], 1) == (0, 1)
    assert hilbert.hilbert_parity_coefficient(fields, [2, 2, 1, 1], 1) == (1, 2)


def test_hilbert_torus_characters_and_nonclass_haar_projection() -> None:
    weyl = hilbert.WeylFactor
    huge_charge = -(2**130)
    assert hilbert.u1_character(huge_charge) == [([huge_charge], Fraction(1))]
    doublet = hilbert.su2_character(1)
    doublet_squared = [([x[0] + y[0]], c * d) for x, c in doublet for y, d in doublet]
    assert hilbert.normalized_haar(doublet_squared, [weyl.Su2]) == Fraction(1)
    projected = hilbert.normalized_haar([([2], "3/2")], [weyl.Su2])
    assert isinstance(projected, Fraction)
    assert projected == Fraction(-3, 4)
    fundamental = hilbert.su3_character(hilbert.Su3Rep(1, 0))
    assert sum(c for _, c in fundamental) == 3
    assert hilbert.normalized_haar(fundamental, [weyl.Su3]) == 0
    assert len(hilbert.spin4_character(1, 2)) == 6
    assert hilbert.normalized_haar(
        [([0, 2, 1, -1, 2, -2], E("1"))], [weyl.U1, weyl.Su2, weyl.Su3, weyl.Spin4]
    ) == Fraction(1, 24)
    assert hilbert.normalized_haar([([], 2)], []) == 2


def test_smeft_counts_hermitian_conjugates_and_warsaw_representatives() -> None:
    basis = hilbert.smeft_basis(6)
    assert (basis.total, basis.baryon_conserving) == (84, 76)
    assert sum(sector.multiplicity for sector in basis.sectors) == 84
    assert sum(s.multiplicity for s in basis.sectors if s.baryon_number == 0) == 76
    assert basis.warsaw_representatives() == (42, 17)
    weinberg = hilbert.smeft_basis(5, generations=3)
    assert weinberg.warsaw_representatives() is None
    assert weinberg.total == 12
    for sector in weinberg.sectors:
        higgs = sector.field_powers(hilbert.Multiplet.Higgs)
        assert higgs in {(2, 0), (0, 2)}
        assert higgs == sector.field_powers(hilbert.Multiplet.LeptonDoublet)
        assert (sector.derivatives, sector.multiplicity) == (0, 6)


def test_hilbert_rejects_mismatched_gradings_and_invalid_flavors() -> None:
    scalar = hilbert.FieldKind.scalar()
    with pytest.raises(ValueError, match="positive"):
        hilbert.Field(scalar, flavors=0)
    with pytest.raises(ValueError, match="field power"):
        hilbert.hilbert_coefficient([hilbert.Field(scalar)], [], 0)
    with pytest.raises(ValueError, match="rank"):
        hilbert.normalized_haar([([1], 1)], [hilbert.WeylFactor.Spin4])
    with pytest.raises(ValueError, match="dimension must be"):
        hilbert.smeft_basis(4)


def test_superspace_grassmann_and_berezin_signs() -> None:
    sp = superspace.SuperspacePolynomial
    cp = superspace.ComponentPolynomial
    one, two = superspace.SpinorIndex.One, superspace.SpinorIndex.Two
    p = superspace.Jet("p", superspace.ComponentParity.Odd)
    x = superspace.LorentzIndex.X
    assert not p.has_derivatives()
    assert p.derivative(x).orders == (0, 1, 0, 0)
    assert p.derivative(x).has_derivatives()
    component = cp.jet(p)
    assert component.is_homogeneous(superspace.ComponentParity.Odd)
    assert component.partial(x) == cp.jet(p.derivative(x))
    assert component.jet_derivative(p) == cp.one()
    assert component.terms() == [([(p, 1)], (Fraction(1), Fraction(0)))]
    t1, t2 = sp.coordinate(one), sp.coordinate(two)
    exterior = t1 * t2
    embedded = sp.component(component)
    assert (t1 * t1).is_zero()
    assert embedded * t1 == -(t1 * embedded)
    assert exterior.left_derivative(one) == t2
    assert exterior.left_derivative(two) == -t1
    assert superspace.epsilon_upper(one, two) == -superspace.epsilon_lower(one, two) == 1
    assert superspace.sigma(superspace.LorentzIndex.Y, one, two) == (0, -1)
    assert superspace.bar_sigma(superspace.LorentzIndex.Y, one, two) == (0, 1)
    theta2, bar_theta2 = superspace.theta_squared(), superspace.bar_theta_squared()
    assert theta2.d_squared().body() == cp.constant(-4)
    assert bar_theta2.dbar_squared().body() == cp.constant(-4)
    assert (theta2 * bar_theta2 * embedded).berezin() == component


def test_superspace_chiral_fields_and_gauge_invariant_strengths() -> None:
    cp = superspace.ComponentPolynomial
    gauge = superspace.AbelianGauge("V", 1)
    matter = superspace.ChiralMultiplet("z")
    indices = (superspace.SpinorIndex.One, superspace.SpinorIndex.Two)
    spacetime = superspace.LorentzIndex
    vector = [
        cp.jet(gauge.potential(mu))
        for mu in (spacetime.Time, spacetime.X, spacetime.Y, spacetime.Z)
    ]
    gaugino = [cp.jet(gauge.gaugino(index)) for index in indices]
    gaugino_bar = [cp.jet(gauge.gaugino(index, conjugate=True)) for index in indices]
    auxiliary = cp.jet(gauge.auxiliary())
    v = superspace.vector_wz(vector, gaugino, gaugino_bar, auxiliary)
    f = cp.jet(matter.auxiliary())
    fbar = cp.jet(matter.auxiliary(conjugate=True))
    ch = superspace.chiral(cp.jet(matter.scalar()), [cp.jet(matter.fermion(i)) for i in indices], f)
    ach = superspace.antichiral(
        cp.jet(matter.scalar(conjugate=True)),
        [cp.jet(matter.fermion(i, conjugate=True)) for i in indices],
        fbar,
    )
    assert ch.berezin_theta().body() == f
    assert ach.berezin_bar_theta().body() == fbar
    assert v.berezin() == auxiliary.scale(Fraction(1, 2))
    for i, index in enumerate(indices):
        assert ch.dbar(index).is_zero()
        assert ach.d(index).is_zero()
        w = superspace.w_alpha(v, index)
        wbar = superspace.wbar_dot(v, index)
        assert w.body() == gaugino[i].scale((0, -1))
        assert wbar.body() == gaugino_bar[i].scale((0, 1))
        assert w == superspace.w_alpha(v + ch + ach, index)
        assert wbar == superspace.wbar_dot(v + ch + ach, index)


def test_wess_zumino_compiler_eliminates_f_terms_exactly() -> None:
    cp = superspace.ComponentPolynomial
    matter = superspace.ChiralMultiplet("z", E("0"))
    kahler = superspace.KahlerFactor
    action = superspace.compile_action(
        [matter],
        [(1, [(kahler.antichiral(0), 1), (kahler.covariant_chiral(0), 1)])],
        [(1, [(0, 2)]), ((0, 1), [(0, 3)])],
    )
    z, zbar = cp.jet(matter.scalar()), cp.jet(matter.scalar(conjugate=True))
    dw = z.scale(2) + z.pow(2).scale((0, 3))
    dwbar = zbar.scale(2) + zbar.pow(2).scale((0, -3))
    assert not action.lagrangian.jet_derivative(matter.auxiliary()).is_zero()
    on_shell = action.eliminate_auxiliaries()
    assert on_shell.scalar_potential.numerator == dw * dwbar
    assert on_shell.scalar_potential.denominator == cp.one()
    solution = on_shell.solution(matter.auxiliary())
    assert solution is not None
    assert solution.numerator == -dwbar
    assert on_shell.solution(matter.scalar()) is None


def test_superspace_action_preserves_localization() -> None:
    cp = superspace.ComponentPolynomial
    k = superspace.KahlerFactor
    kbar, kch = k.antichiral(0), k.covariant_chiral(0)
    matter = superspace.ChiralMultiplet("z")
    solution = superspace.compile_action(
        [matter],
        [(1, [(kbar, 1), (kch, 1)]), (1, [(kbar, 2), (kch, 2)])],
        [(1, [(0, 1)])],
    ).eliminate_auxiliaries()
    norm = cp.jet(matter.scalar()) * cp.jet(matter.scalar(conjugate=True))
    metric = cp.one() + norm.scale(4)
    assert solution.scalar_potential.denominator != cp.one()
    assert solution.scalar_potential.numerator * metric == solution.scalar_potential.denominator


def test_abelian_gauge_compiler_normalizes_d_terms() -> None:
    cp = superspace.ComponentPolynomial
    gauge = superspace.AbelianGauge("V", 1, kinetic_coefficient="3", fayet_iliopoulos="7/5")
    pure_gauge = superspace.compile_action([], [], [], gauge=gauge).eliminate_auxiliaries()
    assert pure_gauge.scalar_potential.numerator == cp.constant(Fraction(49, 150))
    assert pure_gauge.scalar_potential.denominator == cp.one()


def test_superspace_rejects_invalid_components_and_singular_hessian() -> None:
    zero = superspace.ComponentPolynomial.zero()
    matter = superspace.ChiralMultiplet("z")
    with pytest.raises(ValueError, match="needs 2 components"):
        superspace.chiral(zero, [zero], zero)
    with pytest.raises(ValueError, match="duplicate chiral multiplet"):
        superspace.compile_action([matter, matter], [], [])
    with pytest.raises(ValueError, match="unknown chiral multiplet"):
        superspace.compile_action([], [], [(1, [(0, 1)])])
    with pytest.raises(TypeError, match="exact rational"):
        superspace.ComponentPolynomial.constant("symbolic_coefficient")
    action = superspace.compile_action([matter], [], [(1, [(0, 1)])])
    with pytest.raises(ValueError, match="singular Hessian"):
        action.eliminate_auxiliaries()


def test_seiberg_witten_curve_and_picard_fuchs_periods_are_exact() -> None:
    curve = seiberg_witten.Su2Curve("3", Fraction(2))
    x = E("x")
    assert curve.branch_points == [3, 2, -2]
    assert curve.rhs_coefficients == [12, -4, -3, 1]
    assert curve.rhs(x) == (x - 3) * (x - 2) * (x + 2)
    assert curve.discriminant == 400
    assert seiberg_witten.Su2Curve(E("-2"), 2).discriminant == 0
    periods = seiberg_witten.su2_periods(3)
    a, b = periods.electric, periods.dual_regular
    assert a[:3] == [1, Fraction(-1, 16), Fraction(-15, 1024)]
    assert b[:3] == [0, Fraction(-1, 16), Fraction(-13, 2048)]
    for n in range(len(a)):
        assert sum(a[j] * (a[n - j] - 2 * (n - 2 * j) * b[n - j]) for j in range(n + 1)) == (n == 0)


def test_nekrasov_young_diagram_weights_reproduce_the_partition_function() -> None:
    sw = seiberg_witten
    coulomb = (Fraction(-3), Fraction(1), Fraction(2))
    e1, e2 = Fraction(1, 11), Fraction(-1, 13)
    coefficients = sw.nekrasov_partition_function(coulomb, "1/11", e2, 2)
    assert coefficients == sw.nekrasov_partition_function(coulomb, e2, e1, 2)
    for charge, expected_count in enumerate((1, 3, 9)):
        points = sw.nekrasov_fixed_points(3, charge)
        assert len(points) == expected_count
        reconstructed = Fraction(0)
        for point in points:
            assert len(point) == 6 * charge
            weights = []
            for weight in point:
                i, j = weight.coulomb_indices
                b1, b2 = weight.omega_coefficients
                weights.append(coulomb[i] - coulomb[j] + b1 * e1 + b2 * e2)
            reconstructed += Fraction(1) / prod(weights)
        assert coefficients[charge] == reconstructed


def test_prepotential_agrees_with_connected_nekrasov_limit() -> None:
    sw = seiberg_witten
    prepotential = sw.su2_prepotential(3)
    mirror = sw.su2_mirror_map(3)
    limit = sw.nekrasov_sw_limit(["7/3", E("-7/3")], 3)
    assert prepotential == [0, Fraction(1, 2), Fraction(5, 64), Fraction(3, 64)]
    assert mirror == [1, *(k * fk for k, fk in enumerate(prepotential[1:], 1))]
    assert [
        0,
        *(fk * Fraction(7, 3) ** (4 * k - 2) for k, fk in enumerate(limit[1:], 1)),
    ] == prepotential
    assert sw.nekrasov_partition_function([1, -1], 0, 0, 0) == [1]


def test_seiberg_witten_rejects_invalid_and_resonant_parameters() -> None:
    sw = seiberg_witten
    with pytest.raises(TypeError, match="exact rational"):
        sw.Su2Curve("u", 2)
    with pytest.raises(ValueError, match="at least two Coulomb"):
        sw.nekrasov_fixed_points(1, 0)
    with pytest.raises(ValueError, match="sum to zero"):
        sw.nekrasov_sw_limit([1, 2], 1)
    with pytest.raises(ValueError, match="vanishes"):
        sw.nekrasov_partition_function([1, -1], 1, 1, 2)
    with pytest.raises(ValueError, match="through order 3"):
        sw.nekrasov_sw_limit([1, -1], 4)


def test_unitary_haar_moments_and_low_rank_continuation() -> None:
    assert lattice.MAX_WEINGARTEN_ORDER == 6
    entries = [(0, 0)] * 2
    fourth = lattice.unitary_haar_moment_symbolic(entries, entries)
    assert fourth.numerator == [2]
    assert fourth.denominator == [0, 1, 1]
    assert fourth.evaluate(3) == lattice.unitary_haar_moment(3, entries, entries) == Fraction(1, 6)
    exchange = lattice.unitary_weingarten([2])
    assert exchange.evaluate(1) is None
    assert lattice.unitary_weingarten_at([2], 1) == Fraction(1, 4)
    assert lattice.unitary_haar_moment(1, entries, entries) == 1
    assert lattice.unitary_haar_moment(3, [(0, 0)], [(1, 0)]) == 0
    assert lattice.independent_link_moment(
        3, [(entries, entries), ([(0, 0)], [(0, 0)])]
    ) == Fraction(1, 18)
    assert lattice.independent_link_moment(3, []) == 1


def test_orthogonal_haar_pairings_and_zonal_functions() -> None:
    exchange = lattice.orthogonal_weingarten([2])
    assert exchange.evaluate(3) == Fraction(-1, 30)
    assert lattice.orthogonal_weingarten_at([2], 1) == Fraction(1, 9)
    assert lattice.orthogonal_zonal_spherical([1, 1], [2]) == Fraction(-1, 2)
    assert lattice.orthogonal_haar_moment(3, [(0, 0)] * 3) == 0
    assert lattice.orthogonal_haar_moment(3, [(0, 0)] * 4) == Fraction(1, 5)


def test_lattice_wilson_plaquettes_and_creutz_logarithm() -> None:
    su2 = lattice.WilsonLattice(2, 2)
    assert su2.max_relative_order == 12
    plaquette = su2.rectangle(1, 1, relative_order=4)
    assert plaquette.valuation == 1
    assert plaquette.coefficients == [Fraction(1, 4), 0, Fraction(-1, 96), 0, Fraction(1, 1536)]
    assert su2.rectangle(0, 8, 2).coefficients == [1, 0, 0]
    su3 = lattice.WilsonLattice(3, 4)
    assert su3.max_relative_order == 2
    creutz = su3.creutz_ratio(2, 1, 2)
    assert creutz == su3.string_tension(2)
    assert creutz.leading_scale == Fraction(1, 18)
    assert creutz.analytic_coefficients == [0, Fraction(-1, 12), Fraction(1, 288)]


def test_lattice_rejects_invalid_group_and_expansion_inputs() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        lattice.unitary_weingarten([0])
    with pytest.raises(ValueError, match="equal counts"):
        lattice.unitary_haar_moment_symbolic([(0, 0)], [])
    with pytest.raises(ValueError, match="out of bounds"):
        lattice.unitary_haar_moment(1, [(1, 0)], [(1, 0)])
    with pytest.raises(ValueError, match="at least two"):
        lattice.WilsonLattice(1, 4)
    with pytest.raises(ValueError, match="relative order"):
        lattice.WilsonLattice(3, 4).rectangle(2, 2, 3)
    with pytest.raises(ValueError, match="positive side lengths"):
        lattice.WilsonLattice(3, 4).creutz_ratio(0, 2, 0)
