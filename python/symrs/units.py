"""Static dimensional analysis and exact multiplicative units.

Ordinary expressions carry no implicit units. Bind symbols in a ``DimensionEnv``
to check equations or infer missing dimensions, or use ``Quantity`` for explicit
conversions and arithmetic in coherent SI.

Examples
--------
>>> from symrs import symbols
>>> x, t = symbols("x t")
>>> env = DimensionEnv({"x": LENGTH, "t": TIME})
>>> infer_dimension(x / t, env).resolved() == SPEED
True
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from html import escape
from typing import TYPE_CHECKING, Union, overload

from . import _symrs
from ._symrs import Expr
from .formula import Eq

if TYPE_CHECKING:
    from ._units_stubs import (
        BaseDimension,
        CharacteristicScale,
        Dimension,
        DimensionEnv,
        DimensionFormula,
        DimensionInference,
        PiGroup,
        Quantity,
        Unit,
        _UnitsModule,
    )

    _native: _UnitsModule = _symrs._units
else:
    _native = _symrs._units
    BaseDimension = _native.BaseDimension
    CharacteristicScale = _native.CharacteristicScale
    Dimension = _native.Dimension
    DimensionEnv = _native.DimensionEnv
    DimensionFormula = _native.DimensionFormula
    DimensionInference = _native.DimensionInference
    PiGroup = _native.PiGroup
    Quantity = _native.Quantity
    Unit = _native.Unit


class DimensionMismatch(ValueError):
    """The first contradictory dimension constraint, after applying substitutions."""

    def __init__(
        self, expression: Expr, expected: DimensionFormula, actual: DimensionFormula
    ) -> None:
        super().__init__(expression, expected, actual)
        self.expression = expression
        self.expected = expected
        self.actual = actual

    def __str__(self) -> str:
        return (
            f"dimension mismatch at {self.expression!r}: "
            f"expected {self.expected}, found {self.actual}"
        )

    def _repr_html_(self) -> str:
        return f"<strong>DimensionMismatch:</strong> <code>{escape(str(self))}</code>"


DIMENSIONLESS = _native.DIMENSIONLESS
LENGTH = _native.LENGTH
MASS = _native.MASS
TIME = _native.TIME
CURRENT = _native.CURRENT
TEMPERATURE = _native.TEMPERATURE
AMOUNT = _native.AMOUNT
LUMINOUS_INTENSITY = _native.LUMINOUS_INTENSITY
AREA = _native.AREA
VOLUME = _native.VOLUME
SPEED = _native.SPEED
ACCELERATION = _native.ACCELERATION
FORCE = _native.FORCE
ENERGY = _native.ENERGY
POWER = _native.POWER
PRESSURE = _native.PRESSURE
FREQUENCY = _native.FREQUENCY
VISCOSITY = _native.VISCOSITY

buckingham_pi = _native.buckingham_pi
check_equation = _native.check_equation
codata = _native.codata
infer_dimension = _native.infer_dimension
restore_natural_units = _native.restore_natural_units


_Scalar = Union[Expr, int, Fraction, str]
_Residual = Union[_Scalar, Eq]


@overload
def nondimensionalize(
    target: _Residual,
    scales: Sequence[CharacteristicScale],
    env: DimensionEnv,
    residual_scale: _Scalar,
) -> Expr: ...


@overload
def nondimensionalize(
    target: Sequence[Expr | Eq],
    scales: Sequence[CharacteristicScale],
    env: DimensionEnv,
    residual_scale: _Scalar,
) -> list[Expr]: ...


@overload
def nondimensionalize(
    target: Sequence[tuple[_Residual, _Scalar]],
    scales: Sequence[CharacteristicScale],
    env: DimensionEnv,
) -> list[Expr]: ...


def nondimensionalize(
    target: _Residual | Sequence[Expr | Eq] | Sequence[tuple[_Residual, _Scalar]],
    scales: Sequence[CharacteristicScale],
    env: DimensionEnv,
    residual_scale: _Scalar | None = None,
) -> Expr | list[Expr]:
    """Apply characteristic scales and return dimensionless residuals.

    An equation represents its left side minus its right side. Supply one
    ``residual_scale`` for a scalar or a sequence of equations, or pass
    ``(equation, scale)`` pairs for a system with different residual units.
    All rows share dimension constraints and retain their input order.
    """
    if isinstance(target, (Expr, Eq, int, Fraction, str)):
        if residual_scale is None:
            raise TypeError("a single residual requires residual_scale")
        return _native.nondimensionalize([(_residual(target), residual_scale)], env, scales)[0]

    rows: list[tuple[_Scalar, _Scalar]] = []
    for item in target:
        if isinstance(item, tuple):
            if residual_scale is not None:
                raise TypeError("pass either per-row scales or residual_scale, not both")
            equation, scale = item
        else:
            if residual_scale is None:
                raise TypeError("supply residual_scale or (equation, scale) pairs")
            equation, scale = item, residual_scale
        rows.append((_residual(equation), scale))
    return _native.nondimensionalize(rows, env, scales)


def _residual(equation: _Residual) -> _Scalar:
    return equation.as_expr() if isinstance(equation, Eq) else equation


__all__ = [
    "ACCELERATION",
    "AMOUNT",
    "AREA",
    "CURRENT",
    "DIMENSIONLESS",
    "ENERGY",
    "FORCE",
    "FREQUENCY",
    "LENGTH",
    "LUMINOUS_INTENSITY",
    "MASS",
    "POWER",
    "PRESSURE",
    "SPEED",
    "TEMPERATURE",
    "TIME",
    "VISCOSITY",
    "VOLUME",
    "BaseDimension",
    "CharacteristicScale",
    "Dimension",
    "DimensionEnv",
    "DimensionFormula",
    "DimensionInference",
    "DimensionMismatch",
    "PiGroup",
    "Quantity",
    "Unit",
    "buckingham_pi",
    "check_equation",
    "codata",
    "infer_dimension",
    "nondimensionalize",
    "restore_natural_units",
]
