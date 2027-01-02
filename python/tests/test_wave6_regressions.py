"""End-to-end Python regressions for Wave 6 research-feedback fixes."""

from fractions import Fraction

import pytest
import symrs
from symrs import ant, hep, holonomic, real_geometry, solvers, verify
from symrs.qft import hilbert


def test_g22_putinar_preordering_dense_and_chordal() -> None:
    x = symrs.Symbol("x")
    poly = (x - 1) ** 2 * (x + 2) ** 2 + 1
    ineqs = [1 - x**2]
    dense = verify.putinar_certificate(
        poly, ineqs, [], 4, options=verify.SosOptions(tssos="dense")
    )
    chordal = verify.putinar_certificate(
        poly, ineqs, [], 4, options=verify.SosOptions(tssos="chordal")
    )
    assert dense is not None
    assert chordal is not None


def test_g21_parametric_lp_endpoint_defining_polynomial_uses_parameter_symbol() -> None:
    h = symrs.Symbol("h")
    sol = solvers.solve_parametric_lp(
        [[1, 1]],
        [1],
        [h, 0],
        h,
        lower=-2,
        upper=2,
    )
    assert len(sol.chambers) >= 2
    for chamber in sol.chambers:
        for endpoint in (chamber.lower, chamber.upper):
            if endpoint is not None:
                assert h in endpoint.defining_polynomial.free_symbols()


def test_g20_univariate_parametric_basis_certifier() -> None:
    d = symrs.Symbol("D")
    domain = real_geometry.RealFormula.ge(d - 5)
    cert = solvers.certify_parametric_basis(
        [[1, 1]],
        [1],
        [d - 4, 0],
        [0],
        domain=domain,
    )
    assert cert.certified is True


def test_g24_even_degree_kedlaya_sextic_over_f11() -> None:
    curve = ant.HyperellipticCurve(11, [1, 1, 0, 0, 0, 0, 1])
    assert curve.genus == 2
    zeta = ant.kedlaya_zeta(curve)
    assert zeta.numerator == [1, 7, 28, 77, 121]
    assert ant.kedlaya_point_count(curve) == 19


def test_g17_bigint_elliptic_conductor_and_descent() -> None:
    curve = ant.EllipticCurveQ([0, 0, 0, -2, 0])
    assert curve.conductor() == 256
    descent = curve.two_isogeny_descent()
    assert descent.rank_bounds == (1, 1)
    assert descent.exact_rank == 1


def test_g26_multivariate_diagonal_macaulay_entries() -> None:
    x, y = symrs.symbols("x y")
    cert = holonomic.diagonal(1 / (1 - x - y), x, y, certificate=True)
    assert cert.macaulay_entries > 0
    assert cert.verify() is True


def test_g25_mp_boundary_seed_with_abs_error_rounds_upward_and_rejects_negative() -> None:
    series = hep.MpLaurentSeries(0, [("1", "0")], 108)
    seed = hep.MpBoundarySeed("0.5", [series], 108)
    tight = seed.with_abs_error("1e-100")
    assert tight.abs_error is not None
    assert Fraction(tight.abs_error) > 0
    with pytest.raises(ValueError):
        seed.with_abs_error("-1e-10")


def test_g15_seed_options_unbounded_default_and_sector_aliases() -> None:
    opts = hep.SeedOptions(2, 1)
    assert opts.r_max == 2
    assert opts.s_max == 1
    assert opts.max_seeds > 1_000_000
    s = symrs.Symbol("s")
    fam = hep.IntegralFamily.equal_mass_bubble(1, s)
    aliases = fam.discover_sector_aliases([1, 2])
    assert len(aliases) == 1
    aliased = fam.with_sector_alias([0], [1])
    assert aliased.loop_count == fam.loop_count


def test_g22_picard_fuchs_algebraic_center_sqrt2() -> None:
    x = symrs.Symbol("x")
    a = symrs.sqrt(2)
    op = hep.PicardFuchsOperator(x, [1, 2 * x, x**2 - 2])
    assert op.indicial_polynomial(a) == [Fraction(0), Fraction(0), Fraction(1)]
    basis = op.frobenius(a, 2)
    assert basis.is_logarithmic is True
    assert symrs.simplify(basis.first.coefficients[1] + a / 4) == 0


def test_gap19_shift_symmetric_scalar_hilbert_series() -> None:
    kind = hilbert.FieldKind.scalar(shift_symmetric=True)
    assert kind.dimension_twice == 2
    series = hilbert.hilbert_series([hilbert.Field(kind)], 26)
    assert series.terms() == [
        (0, [0], 0, 1),
        (8, [2], 2, 1),
        (16, [4], 4, 1),
        (20, [4], 6, 1),
        (24, [4], 8, 1),
        (24, [6], 6, 1),
        (26, [5], 8, 1),
    ]
