"""Symbolic discrete-time signal processing, Z-transforms, and Jury stability.

Represent causal discrete sequences with ``CausalSequence``, compute exact
forward and inverse Z-transforms, and analyze digital transfer functions
with ``DigitalFilter`` and the Jury stability test.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Union

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        CausalSequence,
        DigitalFilter,
        InverseZTransform,
        ZTransform,
        _SystemsModule,
    )

    _native: _SystemsModule = _symrs._dsp
else:
    _native = _symrs._dsp
    CausalSequence = _native.CausalSequence
    ZTransform = _native.ZTransform
    InverseZTransform = _native.InverseZTransform
    DigitalFilter = _native.DigitalFilter

__all__ = [
    "CausalSequence",
    "DigitalFilter",
    "InverseZTransform",
    "ZTransform",
    "inverse_z_transform",
    "z_transform",
]

_Scalar = Union[Expr, str, int, Fraction]
_Variable = Union[Expr, str]


def z_transform(sequence: CausalSequence, variable: _Variable = "z") -> ZTransform:
    """Compute the unilateral Z transform of a causal sequence.

    The result represents the sum of the sample at index ``n`` times ``z**(-n)`` over
    nonnegative indices.

    Parameters
    ----------
    sequence : CausalSequence
        Sequence whose negative-index samples are zero.
    variable : Expr or str, optional
        Transform symbol, defaulting to ``"z"``.

    Returns
    -------
    ZTransform
        Symbolic expression and a region of absolute convergence.

    Examples
    --------
    >>> from symrs import systems as s
    >>> result = s.z_transform(s.CausalSequence.geometric("1/2"))
    >>> result.roc_radius.as_rational()
    Fraction(1, 2)
    """
    return _native.z_transform(sequence, variable)


def inverse_z_transform(transfer: _Scalar, variable: _Variable = "z") -> InverseZTransform:
    """Invert a rational Z transform as a causal sequence.

    The inversion uses the exterior convergence region, so samples are right-sided. The
    transfer must be proper; coefficients may be rational or, for a first-order denominator,
    symbolic parameters. Parameter conditions from the source expression are retained.

    Parameters
    ----------
    transfer : Expr, str, int, or Fraction
        Rational transform to invert.
    variable : Expr or str, optional
        Transform symbol, defaulting to ``"z"``.

    Returns
    -------
    InverseZTransform
        Causal inverse with an exact sampler and convergence radius.

    Examples
    --------
    >>> from symrs import systems as s
    >>> inverse = s.inverse_z_transform("z/(z-1/2)")
    >>> [inverse.sample(n).as_rational() for n in range(3)]
    [Fraction(1, 1), Fraction(1, 2), Fraction(1, 4)]
    """
    return _native.inverse_z_transform(transfer, variable)
