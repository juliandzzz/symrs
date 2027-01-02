"""Native types and operations for physical dimension checking."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import ClassVar, Protocol

from . import _units_stubs as _types
from ._symrs import Expr

_Scalar = Expr | int | Fraction | str

class BaseDimension:
    """An SI base axis in the order used by Dimension."""

    Length: ClassVar[BaseDimension]
    Mass: ClassVar[BaseDimension]
    Time: ClassVar[BaseDimension]
    ElectricCurrent: ClassVar[BaseDimension]
    Temperature: ClassVar[BaseDimension]
    AmountOfSubstance: ClassVar[BaseDimension]
    LuminousIntensity: ClassVar[BaseDimension]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def _repr_latex_(self) -> str: ...

class Dimension:
    """Product of rational powers of SI and user-defined axes."""

    def __init__(self, exponents: Sequence[_Scalar]) -> None:
        """Specify powers in order: length, mass, time, current, temperature, amount, intensity."""
    @staticmethod
    def dimensionless() -> Dimension: ...
    @staticmethod
    def base(base: BaseDimension) -> Dimension: ...
    @staticmethod
    def custom(name: str) -> Dimension:
        """Create an independent named axis distinct from every SI axis."""
    @property
    def exponents(self) -> list[Fraction]: ...
    @property
    def custom_exponents(self) -> dict[str, Fraction]: ...
    def __mul__(self, other: Dimension, /) -> Dimension: ...
    def __truediv__(self, other: Dimension, /) -> Dimension: ...
    def __pow__(self, exponent: _Scalar, modulo: None = None, /) -> Dimension: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def _repr_latex_(self) -> str: ...

class Unit:
    """A named multiplicative unit with a positive scale relative to coherent SI."""

    def __init__(
        self,
        symbol: str,
        dimension: Dimension,
        scale_numerator: int = 1,
        scale_denominator: int = 1,
    ) -> None: ...
    @staticmethod
    def from_expr(symbol: str, dimension: Dimension, scale: _Scalar) -> Unit:
        """Use a provably positive symbolic scale such as pi/180."""
    @property
    def symbol(self) -> str: ...
    @property
    def dimension(self) -> Dimension: ...
    @property
    def scale(self) -> Expr: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def _repr_latex_(self) -> str: ...

class Quantity:
    """An exact value with a known physical dimension, stored in coherent SI."""

    def __init__(self, value: _Scalar, unit: Unit) -> None: ...
    @staticmethod
    def from_unit(value: _Scalar, unit: Unit) -> Quantity: ...
    @staticmethod
    def from_si(value: _Scalar, dimension: Dimension) -> Quantity: ...
    @property
    def si_value(self) -> Expr: ...
    @property
    def dimension(self) -> Dimension: ...
    def in_unit(self, unit: Unit) -> Expr:
        """Convert to a compatible unit, rejecting incompatible dimensions."""
    def __add__(self, other: Quantity, /) -> Quantity: ...
    def __sub__(self, other: Quantity, /) -> Quantity: ...
    def __mul__(self, other: Quantity, /) -> Quantity: ...
    def __truediv__(self, other: Quantity, /) -> Quantity: ...
    def __pow__(self, exponent: _Scalar, modulo: None = None, /) -> Quantity: ...
    def sin(self) -> Quantity: ...
    def cos(self) -> Quantity: ...
    def exp(self) -> Quantity: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self) -> str: ...

class DimensionEnv:
    """Known dimensions and shared unknown parameters for symbols and fields."""

    def __init__(self, bindings: dict[str, Dimension] | None = None) -> None: ...
    def insert(self, name: str, dimension: Dimension) -> None: ...
    def insert_unknown(self, name: str, parameter: str) -> None:
        """Names sharing a parameter must have equal dimensions."""
    def get(self, name: str) -> Dimension | None: ...
    def _repr_html_(self) -> str: ...

class DimensionFormula:
    """A constant dimension multiplied by rational powers of free parameters."""

    @property
    def constant(self) -> Dimension: ...
    @property
    def parameters(self) -> dict[str, Fraction]: ...
    def resolved(self) -> Dimension | None:
        """Return None if free parameters remain."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self) -> str: ...

class DimensionInference:
    """Most general dimension and substitutions for unknowns."""

    @property
    def dimension(self) -> DimensionFormula: ...
    @property
    def inferred(self) -> dict[str, DimensionFormula]: ...
    def resolved(self) -> Dimension:
        """Require a unique result; raise ValueError for free parameters."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_html_(self) -> str: ...

class PiGroup:
    """One dimensionless monomial, with integer powers in input order."""

    @property
    def exponents(self) -> list[int]: ...
    @property
    def expression(self) -> Expr: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self) -> str: ...

class CharacteristicScale:
    """Substitution variable = scale * scaled for a symbol or a scalar field."""

    def __init__(self, variable: str, scaled: str, scale: _Scalar) -> None: ...
    @property
    def variable(self) -> str: ...
    @property
    def scaled(self) -> str: ...
    @property
    def scale(self) -> Expr: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def _repr_latex_(self) -> str: ...

class _UnitsModule(Protocol):
    BaseDimension: type[_types.BaseDimension]
    CharacteristicScale: type[_types.CharacteristicScale]
    Dimension: type[_types.Dimension]
    DimensionEnv: type[_types.DimensionEnv]
    DimensionFormula: type[_types.DimensionFormula]
    DimensionInference: type[_types.DimensionInference]
    PiGroup: type[_types.PiGroup]
    Quantity: type[_types.Quantity]
    Unit: type[_types.Unit]

    DIMENSIONLESS: _types.Dimension
    LENGTH: _types.Dimension
    MASS: _types.Dimension
    TIME: _types.Dimension
    CURRENT: _types.Dimension
    TEMPERATURE: _types.Dimension
    AMOUNT: _types.Dimension
    LUMINOUS_INTENSITY: _types.Dimension
    AREA: _types.Dimension
    VOLUME: _types.Dimension
    SPEED: _types.Dimension
    ACCELERATION: _types.Dimension
    FORCE: _types.Dimension
    ENERGY: _types.Dimension
    POWER: _types.Dimension
    PRESSURE: _types.Dimension
    FREQUENCY: _types.Dimension
    VISCOSITY: _types.Dimension

    def buckingham_pi(
        self, variables: Sequence[tuple[_Scalar, _types.Dimension]]
    ) -> list[_types.PiGroup]:
        """Compute an integer basis of dimensionless products of the input quantities."""
    def check_equation(
        self, lhs: _Scalar, rhs: _Scalar, env: _types.DimensionEnv
    ) -> _types.DimensionInference:
        """Unify the dimensions of both sides; zero is compatible with every dimension."""
    def codata(self, name: str, *, uncertainty: bool = False) -> _types.Quantity | None:
        """Return the CODATA 2022 central value or absolute standard uncertainty in SI.

        Unknown names return None and exact constants have zero uncertainty.
        """
    def infer_dimension(self, expr: _Scalar, env: _types.DimensionEnv) -> _types.DimensionInference:
        """Infer a dimension without mutating the environment or rewriting the expression."""
    def nondimensionalize(
        self,
        residuals: Sequence[tuple[_Scalar, _Scalar]],
        env: _types.DimensionEnv,
        scales: Sequence[_types.CharacteristicScale],
    ) -> list[Expr]:
        """Jointly rescale (residual, residual scale) pairs, sharing dimension constraints."""
    def restore_natural_units(
        self,
        expr: _Scalar,
        target: _types.Dimension,
        env: _types.DimensionEnv,
        constants: Sequence[str],
    ) -> Expr:
        """Restore the unique powers of suppressed CODATA constants matching target."""
