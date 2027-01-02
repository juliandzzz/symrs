"""Polynomial ideals, Hilbert invariants, syzygies, and free-associative algebra.

Commutative ideals live over the rationals in an explicitly declared ring.
Noncommutative polynomials use tuples of letters in multiplication order,
with the empty tuple denoting the scalar word.

Examples
--------
>>> from symrs.commutative import PolynomialIdeal, ideal_saturation
>>> ideal = PolynomialIdeal(["x^2*y"], ["x", "y"])
>>> ideal_saturation(ideal, "x").contains("y")
True
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import _symrs

if TYPE_CHECKING:
    from ._domain_stubs import (
        GradedBettiTable,
        HilbertPolynomial,
        HilbertSeries,
        NcGroebnerBasis,
        NcGroebnerLimits,
        NcPolynomial,
        PolynomialIdeal,
        PrimaryComponent,
        ResolutionDifferential,
        SchreyerResolution,
        _CommutativeModule,
    )

    _impl: _CommutativeModule = _symrs._commutative
else:
    _impl = _symrs._commutative
    GradedBettiTable = _impl.GradedBettiTable
    HilbertPolynomial = _impl.HilbertPolynomial
    HilbertSeries = _impl.HilbertSeries
    NcGroebnerBasis = _impl.NcGroebnerBasis
    NcGroebnerLimits = _impl.NcGroebnerLimits
    NcPolynomial = _impl.NcPolynomial
    PolynomialIdeal = _impl.PolynomialIdeal
    PrimaryComponent = _impl.PrimaryComponent
    ResolutionDifferential = _impl.ResolutionDifferential
    SchreyerResolution = _impl.SchreyerResolution

affine_hilbert_polynomial = _impl.affine_hilbert_polynomial
associated_primes = _impl.associated_primes
eliminate_variables = _impl.eliminate_variables
graded_betti_table = _impl.graded_betti_table
hilbert_polynomial = _impl.hilbert_polynomial
hilbert_series = _impl.hilbert_series
ideal_quotient = _impl.ideal_quotient
ideal_saturation = _impl.ideal_saturation
ideal_saturation_ideal = _impl.ideal_saturation_ideal
krull_dimension = _impl.krull_dimension
minimal_primes = _impl.minimal_primes
multivariate_syzygy_generators = _impl.multivariate_syzygy_generators
nc_groebner_basis = _impl.nc_groebner_basis
primary_decomposition = _impl.primary_decomposition
radical_contains = _impl.radical_contains
schreyer_resolution = _impl.schreyer_resolution
zero_dimensional_primary_decomposition = _impl.zero_dimensional_primary_decomposition
zero_dimensional_radical = _impl.zero_dimensional_radical


def nc_normal_form(polynomial: NcPolynomial, basis: NcGroebnerBasis) -> NcPolynomial:
    """Reduce a free-associative polynomial modulo a certified two-sided basis.

    Parameters
    ----------
    polynomial : NcPolynomial
        Polynomial to reduce.
    basis : NcGroebnerBasis
        Completed Gröbner basis specifying the relations and word order.

    Returns
    -------
    NcPolynomial
        The unique remainder, zero exactly for members of the ideal.

    Examples
    --------
    >>> from symrs.commutative import NcPolynomial, nc_groebner_basis, nc_normal_form
    >>> xx = NcPolynomial([(("x", "x"), 1)])
    >>> nc_normal_form(xx, nc_groebner_basis([xx])).terms
    []
    """
    return basis.normal_form(polynomial)


__all__ = [
    "GradedBettiTable",
    "HilbertPolynomial",
    "HilbertSeries",
    "NcGroebnerBasis",
    "NcGroebnerLimits",
    "NcPolynomial",
    "PolynomialIdeal",
    "PrimaryComponent",
    "ResolutionDifferential",
    "SchreyerResolution",
    "affine_hilbert_polynomial",
    "associated_primes",
    "eliminate_variables",
    "graded_betti_table",
    "hilbert_polynomial",
    "hilbert_series",
    "ideal_quotient",
    "ideal_saturation",
    "ideal_saturation_ideal",
    "krull_dimension",
    "minimal_primes",
    "multivariate_syzygy_generators",
    "nc_groebner_basis",
    "nc_normal_form",
    "primary_decomposition",
    "radical_contains",
    "schreyer_resolution",
    "zero_dimensional_primary_decomposition",
    "zero_dimensional_radical",
]
