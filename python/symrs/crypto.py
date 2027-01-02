"""Exact arithmetic for symbolic cryptography and coding theory.

Work with finite fields, elliptic curves, integer lattices, polynomial ideals,
local R1CS, PlonKish and AIR constraints, and linear and Reed-Solomon codes.
These research algorithms use variable-time arithmetic; do not use them
on production secrets.

List decoding, code constructions, polynomial commitments, and secret
sharing are exposed as exact reference implementations.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        AirCircuit,
        BooleanGroebnerBasis,
        CvpCertificate,
        CyclotomicRing,
        ExtensionCurve,
        ExtensionPoint,
        ExtensionReedSolomonCode,
        ExtFieldElem,
        FiniteExtField,
        FqGroebnerBasis,
        LatticeBasis,
        LinearCode,
        PlonkishCircuit,
        PrimeCurve,
        PrimePoint,
        Qap,
        R1csSystem,
        ReedSolomonCode,
        SvpCertificate,
        VeluIsogeny,
        _CryptoModule,
    )
    from ._domain_stubs import (
        BeaverTriple as BeaverTriple,
    )
    from ._domain_stubs import (
        CyclicCode as CyclicCode,
    )
    from ._domain_stubs import (
        FriDomain as FriDomain,
    )
    from ._domain_stubs import (
        FriProof as FriProof,
    )
    from ._domain_stubs import (
        KzgOpening as KzgOpening,
    )
    from ._domain_stubs import (
        KzgSrs as KzgSrs,
    )
    from ._domain_stubs import (
        LinearSecretSharing as LinearSecretSharing,
    )
    from ._domain_stubs import (
        ReedMullerCode as ReedMullerCode,
    )
    from ._domain_stubs import (
        Shamir as Shamir,
    )
    from ._domain_stubs import (
        TannerCode as TannerCode,
    )
    from ._domain_stubs import (
        WeightEnumerator as WeightEnumerator,
    )
    from ._domain_stubs import (
        air_composition_quotient as air_composition_quotient,
    )
    from ._domain_stubs import (
        fri_commit as fri_commit,
    )
    from ._domain_stubs import (
        fri_prove as fri_prove,
    )
    from ._domain_stubs import (
        fri_verify as fri_verify,
    )
    from ._domain_stubs import (
        guruswami_sudan_list_decode as guruswami_sudan_list_decode,
    )
    from ._domain_stubs import (
        johnson_radius as johnson_radius,
    )
    from ._domain_stubs import (
        sudan_list_decode as sudan_list_decode,
    )

    _impl: _CryptoModule = _symrs._crypto
else:
    _impl = _symrs._crypto
    AirCircuit = _impl.AirCircuit
    BooleanGroebnerBasis = _impl.BooleanGroebnerBasis
    CvpCertificate = _impl.CvpCertificate
    CyclotomicRing = _impl.CyclotomicRing
    ExtFieldElem = _impl.ExtFieldElem
    ExtensionCurve = _impl.ExtensionCurve
    ExtensionPoint = _impl.ExtensionPoint
    ExtensionReedSolomonCode = _impl.ExtensionReedSolomonCode
    FiniteExtField = _impl.FiniteExtField
    FqGroebnerBasis = _impl.FqGroebnerBasis
    LatticeBasis = _impl.LatticeBasis
    LinearCode = _impl.LinearCode
    PlonkishCircuit = _impl.PlonkishCircuit
    PrimeCurve = _impl.PrimeCurve
    PrimePoint = _impl.PrimePoint
    Qap = _impl.Qap
    R1csSystem = _impl.R1csSystem
    ReedSolomonCode = _impl.ReedSolomonCode
    SvpCertificate = _impl.SvpCertificate
    VeluIsogeny = _impl.VeluIsogeny


    BeaverTriple = _impl.BeaverTriple
    CyclicCode = _impl.CyclicCode
    FriDomain = _impl.FriDomain
    FriProof = _impl.FriProof
    KzgOpening = _impl.KzgOpening
    KzgSrs = _impl.KzgSrs
    LinearSecretSharing = _impl.LinearSecretSharing
    ReedMullerCode = _impl.ReedMullerCode
    Shamir = _impl.Shamir
    TannerCode = _impl.TannerCode
    WeightEnumerator = _impl.WeightEnumerator
    air_composition_quotient = _impl.air_composition_quotient
    fri_commit = _impl.fri_commit
    fri_prove = _impl.fri_prove
    fri_verify = _impl.fri_verify
    guruswami_sudan_list_decode = _impl.guruswami_sudan_list_decode
    johnson_radius = _impl.johnson_radius
    sudan_list_decode = _impl.sudan_list_decode


__all__ = [
    "AirCircuit",
    "BeaverTriple",
    "BooleanGroebnerBasis",
    "CvpCertificate",
    "CyclicCode",
    "CyclotomicRing",
    "ExtFieldElem",
    "ExtensionCurve",
    "ExtensionPoint",
    "ExtensionReedSolomonCode",
    "FiniteExtField",
    "FqGroebnerBasis",
    "FriDomain",
    "FriProof",
    "KzgOpening",
    "KzgSrs",
    "LatticeBasis",
    "LinearCode",
    "LinearSecretSharing",
    "PlonkishCircuit",
    "PrimeCurve",
    "PrimePoint",
    "Qap",
    "R1csSystem",
    "ReedMullerCode",
    "ReedSolomonCode",
    "Shamir",
    "SvpCertificate",
    "TannerCode",
    "VeluIsogeny",
    "WeightEnumerator",
    "air_composition_quotient",
    "babai_nearest_plane",
    "bkz_reduce",
    "fri_commit",
    "fri_prove",
    "fri_verify",
    "guruswami_sudan_list_decode",
    "johnson_radius",
    "lll_reduce",
    "sudan_list_decode",
]


def lll_reduce(
    basis: Sequence[Sequence[int]],
    *,
    delta: int | Fraction | str | Expr | None = None,
    max_steps: int = 100_000,
) -> tuple[list[list[int]], list[list[int]]]:
    """Reduce an integer row basis by exact Lenstra-Lenstra-Lovász reduction.

    LLL changes the basis without changing the lattice it spans.

    Parameters
    ----------
    basis : sequence of sequences of int
        Nonempty matrix of linearly independent integer rows.
    delta : int, Fraction, str, Expr or None, optional
        Exact Lovász parameter strictly between ``1/4`` and ``1``.
        None selects ``3/4``. Strings and expressions must evaluate to
        unconditional rational constants.
    max_steps : int, optional
        Positive limit on LLL row visits; the default is 100,000.

    Returns
    -------
    reduced_basis : list of list of int
        Reduced rows spanning the same lattice.
    transform : list of list of int
        Unimodular integer matrix. Multiplying it by ``basis``
        on the right gives ``reduced_basis``.

    Raises
    ------
    RuntimeError
        If the row-visit budget is exhausted. No partial result is returned.

    Examples
    --------
    >>> from symrs.crypto import lll_reduce
    >>> reduced, transform = lll_reduce([[1, 1], [1, 0]])
    >>> reduced
    [[1, 0], [0, 1]]
    >>> transform
    [[0, 1], [1, -1]]
    """
    return _impl.lll_reduce(basis, delta=delta, max_steps=max_steps)


def bkz_reduce(
    basis: Sequence[Sequence[int]],
    block_size: int,
    *,
    delta: int | Fraction | str | Expr | None = None,
    max_steps: int = 100_000,
    max_nodes: int = 1_000_000,
) -> tuple[list[list[int]], list[list[int]]]:
    """Reduce an integer row basis by exact, bounded block Korkine-Zolotarev.

    BKZ uses short-vector enumeration on blocks of consecutive rows. At
    full block size, the first reduced row is a shortest nonzero vector
    of the lattice.

    Parameters
    ----------
    basis : sequence of sequences of int
        Nonempty matrix of linearly independent integer rows.
    block_size : int
        Block size from 2 through the basis rank.
    delta : int, Fraction, str, Expr or None, optional
        Exact Lovász parameter strictly between ``1/4`` and ``1``.
        None selects ``3/4``. Strings and expressions must evaluate to
        unconditional rational constants.
    max_steps : int, optional
        Positive limit on LLL row visits; the default is 100,000.
    max_nodes : int, optional
        Positive limit on visited enumeration nodes; the default is
        1,000,000.

    Returns
    -------
    reduced_basis : list of list of int
        Reduced rows spanning the same lattice.
    transform : list of list of int
        Unimodular integer matrix. Multiplying it by ``basis``
        on the right gives ``reduced_basis``.

    Raises
    ------
    RuntimeError
        If either work budget is exhausted. No partial result is returned.

    Examples
    --------
    >>> from symrs.crypto import bkz_reduce
    >>> basis = [[3, 1], [2, 1]]
    >>> reduced, transform = bkz_reduce(basis, 2)
    >>> sum(x*x for x in reduced[0])
    1
    """
    return _impl.bkz_reduce(
        basis, block_size, delta=delta, max_steps=max_steps, max_nodes=max_nodes
    )


def babai_nearest_plane(
    basis: Sequence[Sequence[int]], target: Sequence[int | Fraction | str | Expr]
) -> tuple[list[int], list[int]]:
    """Approximate the closest lattice point to an exact rational target.

    Babai rounding uses the Gram-Schmidt vectors of the supplied basis.
    The result need not be a closest point; a reduced basis generally
    improves the approximation. Half-integer ties round away from zero.

    Parameters
    ----------
    basis : sequence of sequences of int
        Nonempty matrix of linearly independent integer rows.
    target : sequence of int, Fraction, str or Expr
        Exact rational coordinates, one for each column of the basis.
        Strings and expressions must evaluate to unconditional rational
        constants.

    Returns
    -------
    point : list of int
        Approximate nearest lattice point.
    coefficients : list of int
        Integer coefficients expressing ``point`` in the original row basis.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs.crypto import babai_nearest_plane
    >>> basis = [[2, 0], [0, 2]]
    >>> babai_nearest_plane(basis, [Fraction(7, 2), Fraction(3, 4)])
    ([4, 0], [2, 0])
    """
    return _impl.babai_nearest_plane(basis, target)
