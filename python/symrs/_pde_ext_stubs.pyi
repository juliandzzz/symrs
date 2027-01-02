"""Native FEEC, DEC, and stability extension contracts."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import NoReturn

from ._symrs import Expr, ExprLike

_Scalar = ExprLike | str

class ReferenceForm:
    """An exact polynomial differential form on a reference simplex."""

    def __init__(
        self, dimension: int, degree: int, coefficients: Sequence[tuple[int, _Scalar]]
    ) -> None:
        """Initialize the ReferenceForm from the supplied data.

        Parameters
        ----------
        dimension : int
            Dimension of the reference simplex, from zero to three.
        degree : int
            Exterior degree of the form.
        coefficients : Sequence[tuple[int, _Scalar]]
            Pairs of coordinate bitmask and exact polynomial scalar. Bit i
            denotes the factor d(x{i+1}); for example, mask 3 represents
            d(x1) wedged with d(x2). Polynomial coordinates are x1, x2, x3.
        """
        ...

    @property
    def shape(self) -> tuple[int, int]:
        """Return the stored shape.

        Returns
        -------
        tuple[int, int]
            The result of the computation in the documented representation.
        """
        ...

    def coefficient(self, wedge_mask: int) -> Expr:
        """Compute the coefficient.

        Parameters
        ----------
        wedge_mask : int
            Wedge mask for this computation.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def exterior_derivative(self) -> ReferenceForm:
        """Compute the exterior derivative.

        Returns
        -------
        ReferenceForm
            A new object representing the result.
        """
        ...

    def wedge(self, other: ReferenceForm) -> ReferenceForm:
        """Compute the wedge.

        Parameters
        ----------
        other : ReferenceForm
            Other for this computation.

        Returns
        -------
        ReferenceForm
            A new object representing the result.
        """
        ...

    def trace(self, vertices: Sequence[int]) -> ReferenceForm:
        """Compute the trace.

        Parameters
        ----------
        vertices : Sequence[int]
            Vertices for this computation.

        Returns
        -------
        ReferenceForm
            A new object representing the result.
        """
        ...

    def integrate(self) -> Fraction:
        """Compute the integrate.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    def __eq__(self, other: object) -> bool:
        """Test exact equality with another object of the same kind.

        Parameters
        ----------
        other : object
            Other for this computation.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def _repr_latex_(self) -> str:
        """Render this object as notebook LaTeX.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...
    def __ne__(self, other: object, /) -> bool: ...

def whitney_form(dimension: int, vertices: Sequence[int]) -> ReferenceForm:
    """Compute the whitney form.

    Parameters
    ----------
    dimension : int
        Dimension for this computation.
    vertices : Sequence[int]
        Vertices for this computation.

    Returns
    -------
    ReferenceForm
        The result of the computation in the documented representation.
    """
    ...

class FeecElement:
    """A polynomial finite element with geometric moment degrees of freedom."""

    def __new__(cls, _unconstructible: NoReturn, /) -> FeecElement: ...
    @staticmethod
    def nedelec(dimension: int, order: int) -> FeecElement:
        """Construct the nedelec case.

        Parameters
        ----------
        dimension : int
            Dimension for this computation.
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        FeecElement
            A new object representing the result.
        """
        ...

    @staticmethod
    def raviart_thomas(dimension: int, order: int) -> FeecElement:
        """Construct the raviart thomas case.

        Parameters
        ----------
        dimension : int
            Dimension for this computation.
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        FeecElement
            A new object representing the result.
        """
        ...

    @staticmethod
    def bdm(dimension: int, order: int) -> FeecElement:
        """Construct the bdm case.

        Parameters
        ----------
        dimension : int
            Dimension for this computation.
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        FeecElement
            A new object representing the result.
        """
        ...

    @property
    def shape_functions(self) -> list[ReferenceForm]:
        """Return the stored shape functions.

        Returns
        -------
        list[ReferenceForm]
            The result of the computation in the documented representation.
        """
        ...

    def degrees_of_freedom(self, form: ReferenceForm) -> list[Fraction]:
        """Compute the degrees of freedom.

        Parameters
        ----------
        form : ReferenceForm
            Form for this computation.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def interpolate(self, form: ReferenceForm) -> ReferenceForm:
        """Compute the interpolate.

        Parameters
        ----------
        form : ReferenceForm
            Form for this computation.

        Returns
        -------
        ReferenceForm
            The result of the computation in the documented representation.
        """
        ...

    def _repr_html_(self) -> str:
        """Render a notebook HTML report for this object.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

class CircumcentricMesh:
    """An oriented triangular mesh with exact circumcentric dual weights."""

    def __init__(
        self, vertices: Sequence[tuple[_Scalar, _Scalar]], triangles: Sequence[Sequence[int]]
    ) -> None:
        """Initialize the CircumcentricMesh from the supplied data.

        Parameters
        ----------
        vertices : Sequence[tuple[_Scalar, _Scalar]]
            Vertices for this computation.
        triangles : Sequence[Sequence[int]]
            Triangles for this computation.
        """
        ...

    @property
    def edges(self) -> list[tuple[int, int]]:
        """Return the stored edges.

        Returns
        -------
        list[tuple[int, int]]
            The result of the computation in the documented representation.
        """
        ...

    def coboundary(self, degree: int) -> list[list[int]] | None:
        """Compute the coboundary.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        list[list[int]] | None
            The computed value, or None when no value applies.
        """
        ...

    def hodge_star(self, degree: int) -> list[Fraction] | None:
        """Compute the hodge star.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        list[Fraction] | None
            The computed value, or None when no value applies.
        """
        ...

    def codifferential(self, degree: int, cochain: Sequence[_Scalar]) -> list[Fraction]:
        """Compute the codifferential.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.
        cochain : Sequence[_Scalar]
            Cochain for this computation.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def laplacian(self, degree: int, cochain: Sequence[_Scalar]) -> list[Fraction]:
        """Compute the laplacian.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.
        cochain : Sequence[_Scalar]
            Cochain for this computation.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def _repr_svg_(self) -> str:
        """Render this object as an SVG incidence diagram.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

class ButcherTableau:
    """An exact Runge-Kutta tableau with rooted-tree order conditions."""

    def __init__(
        self, a: Sequence[Sequence[_Scalar]], b: Sequence[_Scalar], c: Sequence[_Scalar]
    ) -> None:
        """Initialize the ButcherTableau from the supplied data.

        Parameters
        ----------
        a : Sequence[Sequence[_Scalar]]
            A for this computation.
        b : Sequence[_Scalar]
            B for this computation.
        c : Sequence[_Scalar]
            C for this computation.
        """
        ...

    @staticmethod
    def euler() -> ButcherTableau:
        """Construct the euler case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @staticmethod
    def midpoint() -> ButcherTableau:
        """Construct the midpoint case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @staticmethod
    def heun() -> ButcherTableau:
        """Construct the heun case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @staticmethod
    def rk4() -> ButcherTableau:
        """Construct the rk4 case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @staticmethod
    def implicit_midpoint() -> ButcherTableau:
        """Construct the implicit midpoint case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @staticmethod
    def radau_iia() -> ButcherTableau:
        """Construct the radau iia case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @staticmethod
    def gauss_legendre_two_stage() -> ButcherTableau:
        """Construct the gauss legendre two stage case.

        Returns
        -------
        ButcherTableau
            A new object representing the result.
        """
        ...

    @property
    def a(self) -> list[list[Expr]]:
        """Return the stored a.

        Returns
        -------
        list[list[Expr]]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def b(self) -> list[Expr]:
        """Return the stored b.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def c(self) -> list[Expr]:
        """Return the stored c.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    def stability_function(self) -> StabilityFunction:
        """Compute the stability function.

        Returns
        -------
        StabilityFunction
            The result of the computation in the documented representation.
        """
        ...

    def is_algebraically_stable(self) -> bool:
        """Test algebraic stability, a sufficient condition for B-stability.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def elementary_weight(self, tree: RootedTree) -> Expr:
        """Compute the elementary weight.

        Parameters
        ----------
        tree : RootedTree
            Tree for this computation.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def verifies_order(self, order: int) -> bool:
        """Check all rooted-tree conditions through the requested order.

        Parameters
        ----------
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def _repr_html_(self) -> str:
        """Render a notebook HTML report for this object.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

class StabilityFunction:
    """A reduced Runge-Kutta stability rational function."""

    def __new__(cls, _unconstructible: NoReturn, /) -> StabilityFunction: ...
    @property
    def numerator(self) -> list[Fraction]:
        """Return the stored numerator.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def denominator(self) -> list[Fraction]:
        """Return the stored denominator.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def e_polynomial(self) -> list[Fraction]:
        """Compute the e polynomial.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def is_a_stable(self) -> bool:
        """Certify stability over the closed left half-plane.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_l_stable(self) -> bool:
        """Certify A-stability and decay at infinity.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def _repr_html_(self) -> str:
        """Render a notebook HTML report for this object.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

class RootedTree:
    """An unlabeled nonplanar rooted tree, considered up to isomorphism."""

    def __init__(self, branches: Sequence[RootedTree] = ()) -> None:
        """Initialize the RootedTree from the supplied data.

        Parameters
        ----------
        branches : Sequence[RootedTree]
            Branches for this computation.
        """
        ...

    @staticmethod
    def through_order(order: int) -> list[RootedTree]:
        """Construct the through order case.

        Parameters
        ----------
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        list[RootedTree]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def order(self) -> int:
        """Return the stored order.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def density(self) -> int:
        """Return the stored density.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def _repr_latex_(self) -> str:
        """Render this object as notebook LaTeX.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

class LinearUpdate:
    """A finite rational shift stencil for one time step."""

    def __init__(
        self, left: Sequence[tuple[int, _Scalar]], right: Sequence[tuple[int, _Scalar]]
    ) -> None:
        """Initialize the LinearUpdate from the supplied data.

        Parameters
        ----------
        left : Sequence[tuple[int, _Scalar]]
            Left for this computation.
        right : Sequence[tuple[int, _Scalar]]
            Right for this computation.
        """
        ...

    @staticmethod
    def standard(name: str, parameter: _Scalar) -> LinearUpdate:
        """Construct the standard case.

        Parameters
        ----------
        name : str
            Name for this computation.
        parameter : _Scalar
            Parameter for this computation.

        Returns
        -------
        LinearUpdate
            A new object representing the result.
        """
        ...

    def amplification(self) -> VonNeumannAmplification:
        """Compute the amplification.

        Returns
        -------
        VonNeumannAmplification
            The result of the computation in the documented representation.
        """
        ...

    def modified_equation(self, order: int) -> list[Fraction]:
        """Compute the modified equation.

        Parameters
        ----------
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def _repr_latex_(self) -> str:
        """Render this object as notebook LaTeX.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

class VonNeumannAmplification:
    """An exact Fourier amplification factor and stability test."""

    def __new__(cls, _unconstructible: NoReturn, /) -> VonNeumannAmplification: ...
    def components(self, theta: _Scalar) -> tuple[Expr, Expr]:
        """Compute the components.

        Parameters
        ----------
        theta : _Scalar
            Theta for this computation.

        Returns
        -------
        tuple[Expr, Expr]
            The result of the computation in the documented representation.
        """
        ...

    def is_stable(self) -> bool:
        """Test whether this object is stable.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def stability_gap(self) -> list[Fraction]:
        """Compute the stability gap.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def _repr_html_(self) -> str:
        """Render a notebook HTML report for this object.

        Returns
        -------
        str
            A standalone notebook display fragment.
        """
        ...

def cfl_interval(name: str) -> tuple[Fraction, Fraction | None]:
    """Compute the cfl interval.

    Parameters
    ----------
    name : str
        Name for this computation.

    Returns
    -------
    tuple[Fraction, Fraction | None]
        The computed value, or None when no value applies.
    """
    ...
