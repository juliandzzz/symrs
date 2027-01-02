"""Analyze and discretize partial differential equations with exact arithmetic.

Use characteristics or separation of variables on supported PDE families,
or check conservation laws and similarity reductions in formal jet coordinates.
Construct Noether currents and bilinear solitons, exact stencils, and local
finite-element matrices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal, Union, overload

from . import _symrs
from ._symrs import PdeSolution, _linear_de_coefficients, _solve_transport_pde
from .algebra import Polynomial
from .core import E, Expr, ExprLike
from .formula import Eq
from .ode import (
    _dependent_symbol,
    _exact_rational,
    _initial_arguments,
    _initial_items,
)

if TYPE_CHECKING:
    from ._domain_stubs import (
        CharacteristicSolution,
        DeterminingSystem,
        ExponentialTerm,
        FemAffineMap,
        FemElement,
        FieldJetSpace,
        FiniteDifferenceStencil,
        JetSpace,
        JetSystem,
        LiePointSymmetry,
        NoetherCurrent,
        SeparatedEquation,
        SimilarityAnsatz,
        SimilarityReduction,
        SolvedJetEquation,
        _PdeDiscretizeModule,
    )
    from ._pde_ext_stubs import (
        ButcherTableau,
        CircumcentricMesh,
        FeecElement,
        LinearUpdate,
        ReferenceForm,
        RootedTree,
        StabilityFunction,
        VonNeumannAmplification,
        cfl_interval,
        whitney_form,
    )
    from ._symrs import SymbolLike

    _native: _PdeDiscretizeModule = _symrs._pde
else:
    _native = _symrs._pde
    CharacteristicSolution = _native.CharacteristicSolution
    ExponentialTerm = _native.ExponentialTerm
    FemAffineMap = _native.FemAffineMap
    FemElement = _native.FemElement
    FiniteDifferenceStencil = _native.FiniteDifferenceStencil
    DeterminingSystem = _native.DeterminingSystem
    FieldJetSpace = _native.FieldJetSpace
    JetSystem = _native.JetSystem
    JetSpace = _native.JetSpace
    LiePointSymmetry = _native.LiePointSymmetry
    NoetherCurrent = _native.NoetherCurrent
    SeparatedEquation = _native.SeparatedEquation
    SimilarityAnsatz = _native.SimilarityAnsatz
    SimilarityReduction = _native.SimilarityReduction
    SolvedJetEquation = _native.SolvedJetEquation
    ButcherTableau = _native.ButcherTableau
    CircumcentricMesh = _native.CircumcentricMesh
    FeecElement = _native.FeecElement
    LinearUpdate = _native.LinearUpdate
    ReferenceForm = _native.ReferenceForm
    RootedTree = _native.RootedTree
    StabilityFunction = _native.StabilityFunction
    VonNeumannAmplification = _native.VonNeumannAmplification
    cfl_interval = _native.cfl_interval
    whitney_form = _native.whitney_form

__all__ = [
    "ButcherTableau",
    "CharacteristicSolution",
    "CircumcentricMesh",
    "DeterminingSystem",
    "ExponentialTerm",
    "FeecElement",
    "FemAffineMap",
    "FemElement",
    "FieldJetSpace",
    "FiniteDifferenceStencil",
    "JetSpace",
    "JetSystem",
    "LiePointSymmetry",
    "LinearUpdate",
    "NoetherCurrent",
    "PdeSolution",
    "ReferenceForm",
    "RootedTree",
    "SeparatedEquation",
    "SimilarityAnsatz",
    "SimilarityReduction",
    "SolvedJetEquation",
    "StabilityFunction",
    "VonNeumannAmplification",
    "cfl_interval",
    "classify_pde",
    "fd_stencil",
    "fem_element",
    "hirota_d",
    "noether_conservation_law",
    "pdsolve",
    "polynomial_point_symmetries",
    "separate_pde",
    "similarity_reduction",
    "soliton_bilinear_residual",
    "soliton_one",
    "soliton_two",
    "solve_characteristics",
    "verify_conservation_law",
    "whitney_form",
]


_SymbolLike = Union[str, Expr]
_Exact = Union[Expr, str, int, Fraction]
_Element = Literal["interval_p1", "interval_p2", "triangle_p1", "triangle_p2", "quadrilateral_q1"]
_SolitonEquation = Literal["kdv", "boussinesq"]
_PdeType = Literal["elliptic", "parabolic", "hyperbolic", "degenerate", "undetermined"]


def classify_pde(
    equation: SolvedJetEquation, *, at: Sequence[_Exact] | None = None
) -> tuple[_PdeType, Expr]:
    """Return the type and discriminant ``B**2 - A*C`` of a second-order PDE.

    The principal part must be linear in the second derivatives, written as
    ``A*u_xx + 2*B*u_xt + C*u_tt`` in jet coordinates. Supply ``at=(x, t)``
    to classify at a point. The result is ``"undetermined"`` if the type is
    not fixed by the exact coefficients. In that case the discriminant gives
    elliptic regions where negative and hyperbolic regions where positive.
    At zero the form is parabolic unless all three coefficients vanish.
    """
    return _native.classify_pde(equation, at=at)


def noether_conservation_law(
    jet_space: JetSpace,
    lagrangian: _Exact,
    symmetry: LiePointSymmetry,
    boundary_flux: Sequence[_Exact] | None = None,
) -> NoetherCurrent:
    """Construct the certified Noether current of a first-jet Lagrangian.

    Pass ``boundary_flux=(B_t, B_x)`` for a divergence symmetry or omit it
    for strict invariance. The returned current satisfies the off-shell
    identity ``D_t(density) + D_x(flux) = -characteristic * euler_lagrange``
    on its reported domain.
    """
    return _native.noether_conservation_law(jet_space, lagrangian, symmetry, boundary_flux)


def hirota_d(f: _Exact, g: _Exact, t: _SymbolLike, x: _SymbolLike, m: int, n: int) -> Expr:
    """Apply the exact bilinear derivative ``D_t**m D_x**n(f · g)``."""
    return _native.hirota_d(f, g, t, x, m, n)


def soliton_one(equation: _SolitonEquation, term: ExponentialTerm) -> list[ExponentialTerm]:
    """Construct the unit and wave terms of a regular one-soliton tau function."""
    return _native.soliton_one(equation, term)


def soliton_two(
    equation: _SolitonEquation, term1: ExponentialTerm, term2: ExponentialTerm
) -> list[ExponentialTerm]:
    """Construct the unit, two wave, and interaction terms of a two-soliton tau function."""
    return _native.soliton_two(equation, term1, term2)


def soliton_bilinear_residual(
    equation: _SolitonEquation, terms: Sequence[ExponentialTerm]
) -> list[ExponentialTerm]:
    """Return the nonzero terms of the exact bilinear residual.

    An empty list certifies the bilinear identity, not that tau is nonvanishing.
    """
    return _native.soliton_bilinear_residual(equation, terms)


def solve_characteristics(
    velocity: Sequence[_Exact],
    profile: _Exact,
    *,
    coordinates: Sequence[_SymbolLike] = ("x", "t", "u"),
) -> CharacteristicSolution:
    """Solve a supported first-order PDE by characteristics.

    The equation is ``b*u_x + a*u_t = c``. The supported flows include
    constant or spatially linear homogeneous drift, linear damping, affine
    forcing along straight characteristics, and inviscid Burgers transport.
    For Burgers, the result can be a local implicit relation.

    Parameters
    ----------
    velocity : sequence of Expr, str, int, or Fraction
        The characteristic velocities ``(b, a, c)`` in coordinate order.
    profile : Expr, str, int, or Fraction
        Differentiable initial value ``u(x, 0)`` as a function of space.
    coordinates : sequence of Expr or str, optional
        Symbols for space, time, and the dependent variable, in that order.
        The default is ``("x", "t", "u")``.

    Returns
    -------
    CharacteristicSolution
        An explicit solution or a relation set equal to zero, with its
        domain conditions.

    Examples
    --------
    With speed two and initial profile ``x**2``, the value at ``(4, 1)`` is
    the initial value at ``x = 2``.

    >>> from symrs.pde import solve_characteristics
    >>> solution = solve_characteristics((2, 1, 0), "x^2")
    >>> solution.expression.subs({"x": 4, "t": 1}).as_rational()
    Fraction(4, 1)
    """
    return _native.solve_characteristics(velocity, profile, coordinates)


def separate_pde(
    kind: Literal["heat", "wave", "laplace"],
    eigenvalue: _Exact,
    *,
    coordinates: Sequence[_SymbolLike] = ("x", "t"),
    coefficient: _Exact | None = None,
) -> SeparatedEquation:
    """Separate the heat, wave, or Laplace equation into two factor ODEs.

    Substitute ``u = X(x)*Y(t)`` and choose the separation constant so that
    ``X'' + eigenvalue*X = 0``. The second ODE has the form
    ``Y^(order) + coefficient*Y = 0``, where ``order`` and the coefficient
    of ``Y`` depend on the PDE.

    Parameters
    ----------
    kind : {"heat", "wave", "laplace"}
        PDE family.
    eigenvalue : Expr, str, int, or Fraction
        Coefficient of the first factor in its ODE.
    coordinates : sequence of Expr or str, optional
        Symbols for the two independent variables, defaulting to
        ``("x", "t")``.
    coefficient : Expr, str, int, Fraction, or None, optional
        Thermal diffusivity for heat or wave speed for wave; defaults to
        one for either. Omit for Laplace.

    Returns
    -------
    SeparatedEquation
        The two factor operators, which can be applied to candidate
        factors to check their residuals.

    Examples
    --------
    >>> from symrs.pde import separate_pde
    >>> separated = separate_pde("heat", 4)
    >>> residuals = separated.factor_residuals("cos(2*x)", "exp(-4*t)")
    >>> [residual.as_rational() for residual in residuals]
    [Fraction(0, 1), Fraction(0, 1)]
    """
    return _native.separate_pde(kind, eigenvalue, coordinates, coefficient)


def polynomial_point_symmetries(
    equation: SolvedJetEquation, degree: int = 2
) -> list[LiePointSymmetry]:
    """Find a basis of polynomial Lie point symmetries of a PDE.

    The infinitesimals are polynomials in the space, time, and dependent
    variables. The determining system supports bounded polynomial jet
    equations and verifies each generator it returns.

    Parameters
    ----------
    equation : SolvedJetEquation
        Explicit PDE in formal derivative coordinates.
    degree : int, optional
        Maximum total degree of the infinitesimals, from zero to three.
        The default is two.

    Returns
    -------
    list of LiePointSymmetry
        Basis of the polynomial solutions of the determining equations.

    Examples
    --------
    >>> from symrs.pde import SolvedJetEquation, polynomial_point_symmetries
    >>> heat = SolvedJetEquation("u_xx")
    >>> basis = polynomial_point_symmetries(heat, degree=0)
    >>> len(basis)
    3
    """
    return _native.polynomial_point_symmetries(equation, degree)


def verify_conservation_law(equation: SolvedJetEquation, density: _Exact, flux: _Exact) -> bool:
    """Check whether a density and flux satisfy a local conservation law.

    This tests whether the total divergence ``D_t(density) + D_x(flux)``
    reduces to exact zero on the equation and expression domains. Use
    ``equation.conservation_residual(density, flux)`` to inspect the residual.

    Parameters
    ----------
    equation : SolvedJetEquation
        PDE used to eliminate the principal derivative and its consequences.
    density, flux : Expr, str, int, or Fraction
        Density and spatial flux in the equation's formal coordinates.

    Returns
    -------
    bool
        Whether the reduced divergence vanishes exactly.

    Examples
    --------
    >>> from symrs.pde import SolvedJetEquation, verify_conservation_law
    >>> heat = SolvedJetEquation("u_xx")
    >>> verify_conservation_law(heat, "u", "-u_x")
    True
    """
    return _native.verify_conservation_law(equation, density, flux)


def similarity_reduction(
    equation: SolvedJetEquation,
    symmetry: LiePointSymmetry,
    ansatz: SimilarityAnsatz,
    *,
    section: Sequence[_Exact],
    factor: _Exact = 1,
) -> SimilarityReduction:
    """Certify a similarity ansatz and derive its reduced ODE.

    On the certified domain, the PDE residual on the ansatz equals
    ``factor`` times the ODE residual evaluated at the similarity variable.

    Parameters
    ----------
    equation : SolvedJetEquation
        PDE to reduce.
    symmetry : LiePointSymmetry
        Point generator under which the ansatz must be invariant.
    ansatz : SimilarityAnsatz
        Proposed graph and similarity variable.
    section : sequence of Expr, str, int, or Fraction
        Coordinates ``(x(z), t(z))`` on which the similarity variable
        equals ``z`` and ``factor`` equals one.
    factor : Expr, str, int, or Fraction, optional
        Nonzero multiplier that accounts for the dependence outside the
        reduced ODE, defaulting to one.

    Returns
    -------
    SimilarityReduction
        The ansatz, reduced ODE residual, and certified domain conditions.

    Raises
    ------
    ValueError
        If the reduction cannot be certified.

    Examples
    --------
    Use the invariant ``z = x/t`` for the wave equation ``u_tt = 4*u_xx``.

    >>> from symrs import E
    >>> from symrs.pde import (
    ...     LiePointSymmetry, SimilarityAnsatz, SolvedJetEquation, similarity_reduction,
    ... )
    >>> wave = SolvedJetEquation("4*u_xx", principal="tt")
    >>> scaling = LiePointSymmetry("x", "t", 0)
    >>> result = similarity_reduction(
    ...     wave, scaling, SimilarityAnsatz("x/t"), section=("z", 1), factor="t^-2",
    ... )
    >>> expected = E("2*z*Fp + (z^2 - 4)*Fpp")
    >>> (result.ode_residual - expected).expand().as_rational()
    Fraction(0, 1)
    """
    return _native.similarity_reduction(equation, symmetry, ansatz, section, factor)


def fd_stencil(
    nodes: Sequence[_Exact], derivative: int, *, at: _Exact = 0
) -> FiniteDifferenceStencil:
    """Construct an exact one-dimensional Fornberg stencil.

    The nodes need not be evenly spaced. In the returned stencil, offsets
    and weights have the same ordering as the input nodes.

    Parameters
    ----------
    nodes : sequence of Expr, str, int, or Fraction
        Distinct node positions, given as unconditional exact rationals.
    derivative : int
        Derivative order, nonnegative and smaller than the number of nodes.
    at : Expr, str, int, or Fraction, optional
        Exact rational evaluation point, defaulting to zero.

    Returns
    -------
    FiniteDifferenceStencil
        Exact weights and offsets, with the leading Taylor error.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from symrs.pde import fd_stencil
    >>> stencil = fd_stencil((-1, 0, 1), 1)
    >>> stencil.weights == [Fraction(-1, 2), 0, Fraction(1, 2)]
    True
    >>> stencil.leading_error == (3, Fraction(1, 6))
    True
    """
    return _native.fd_stencil(nodes, derivative, at)


def fem_element(
    element: _Element,
    *,
    coordinates: Sequence[_SymbolLike] | None = None,
    affine: FemAffineMap | None = None,
    density: Polynomial | _Exact | None = None,
    conductivity: Polynomial | _Exact | None = None,
) -> FemElement:
    """Assemble exact local mass and stiffness matrices on an affine cell.

    The mass form integrates products of basis functions against the density.
    The stiffness form integrates their physical gradient inner products
    against the conductivity.
    Use ``element.load(source)`` to assemble a source vector on the same cell.
    The source is a polynomial in the physical coordinates or an exact
    rational constant, and entries are returned in node order.

    Parameters
    ----------
    element : {"interval_p1", "interval_p2", "triangle_p1", "triangle_p2", "quadrilateral_q1"}
        Reference element family and interpolation degree.
    coordinates : sequence of Expr or str or None, optional
        Physical coordinate symbols, defaulting to ``("x",)`` for intervals
        and ``("x", "y")`` for planar cells.
    affine : FemAffineMap or None, optional
        Map from the reference cell to physical coordinates. The default
        is the identity map.
    density, conductivity : Polynomial, Expr, str, int, Fraction, or None, optional
        Polynomial weights in the physical coordinates, or exact rational
        constants. Each defaults to one. Other polynomial symbols remain
        as parameters of the matrices.

    Returns
    -------
    FemElement
        Reference nodes and both exact local matrices.

    Examples
    --------
    >>> from symrs.pde import FemAffineMap, fem_element
    >>> element = fem_element("interval_p1", affine=FemAffineMap.interval(0, 1))
    >>> element.mass[0][0].as_rational(), element.stiffness[0][0].as_rational()
    (Fraction(1, 3), Fraction(1, 1))
    >>> from symrs.algebra import polynomial
    >>> [value.as_rational() for value in element.load(polynomial("x"))]
    [Fraction(1, 6), Fraction(1, 3)]
    """
    return _native.fem_element(element, coordinates, affine, density, conductivity)


@overload
def pdsolve(
    eq: ExprLike | Eq,
    func: Expr,
    *,
    ics: Mapping[Expr, ExprLike] | None = None,
    initial_time: ExprLike | None = None,
    initial_value: ExprLike | None = None,
    zero_boundaries: tuple[ExprLike, ExprLike] | None = None,
) -> PdeSolution:
    """Solve a supported PDE given an equation, applied function, and time-zero data."""
    ...


@overload
def pdsolve(
    x: SymbolLike,
    t: SymbolLike,
    u: SymbolLike,
    spatial_coeff: ExprLike,
    temporal_coeff: ExprLike,
    remainder: ExprLike,
    initial_amplitude: ExprLike,
    spatial_rate: ExprLike,
) -> PdeSolution:
    """Solve a transport-reaction PDE given its coefficients and exponential profile parameters."""
    ...


def pdsolve(*args: Any, **kwargs: Any) -> PdeSolution:
    """Solve an exact scalar PDE in space and time with time-zero data.

    The equation form ``pdsolve(eq, u(x, t), ics={u(x, 0): profile})``
    handles transport with constant or spatially linear homogeneous drift,
    constant reaction, or affine forcing along straight characteristics.
    For the heat equation, the profile can be a finite sum of sine and cosine
    modes; pass ``zero_boundaries=(left, right)`` to certify zero endpoint traces.
    For the wave equation, add ``u(x,t).diff(t).subs(t, 0): velocity``
    to ``ics``; the velocity must be polynomial. The return value records both
    the displacement and the initial velocity.

    Instead of ``ics``, first-order-in-time equations also accept
    ``initial_value=profile``. ``initial_time`` can only be zero.
    The separate eight-argument coefficient form remains the homogeneous
    constant-coefficient transport solver with a rational exponential profile.

    Examples
    --------
    >>> from symrs import diff, exp, pdsolve, symbols
    >>> x, t, u = symbols("x", "t", "u")
    >>> f = u(x, t)
    >>> solution = pdsolve(diff(f, t) + 2 * diff(f, x), f, ics={u(x, 0): exp(x)})
    >>> solution.expr == exp(x - 2 * t)
    True
    >>> solution.verify()
    True
    """
    equation_keywords = {"eq", "func", "ics", "initial_time", "initial_value", "zero_boundaries"}
    if equation_keywords & kwargs.keys() or (len(args) == 2 and "u" not in kwargs):
        return _pdsolve_equation(*args, **kwargs)
    return _solve_transport_pde(*args, **kwargs)


def _pdsolve_equation(
    eq: ExprLike | Eq,
    func: Expr,
    *,
    ics: Mapping[Expr, ExprLike] | None = None,
    initial_time: ExprLike | None = None,
    initial_value: ExprLike | None = None,
    zero_boundaries: tuple[ExprLike, ExprLike] | None = None,
) -> PdeSolution:
    linear, derivatives, independent = _linear_de_coefficients(
        eq.as_expr() if isinstance(eq, Eq) else E(eq), func
    )
    variables = func.function_args()
    if len(variables) != 2:
        raise ValueError("pdsolve expects a function of space and time, in that order")
    x, t = variables
    keys = derivatives.keys()
    homogeneous = linear.is_zero() and independent.is_zero()
    heat = homogeneous and keys == {(0, 2), (1, 1)}
    wave = homogeneous and keys == {(0, 2), (1, 2)}
    transport = keys <= {(0, 1), (1, 1)} and (1, 1) in keys
    if not (heat or wave or transport):
        raise NotImplementedError(
            "pdsolve supports transport and homogeneous heat or wave equations"
        )
    if zero_boundaries is not None and not heat:
        raise NotImplementedError("zero_boundaries is supported only for the heat equation")
    profile, velocity = _initial_pde_data(func, x, t, ics, initial_time, initial_value, wave=wave)
    u = _dependent_symbol(func, linear, independent, *derivatives.values(), profile)
    coords = (x, t, u)
    if transport:
        return _symrs._solve_transport_initial_value(
            coords,
            derivatives.get((0, 1), E(0)),
            derivatives[(1, 1)],
            linear * u + independent,
            profile,
        )
    denominator = _exact_rational(derivatives[(1, 2) if wave else (1, 1)])
    if not denominator:
        raise NotImplementedError(
            "heat and wave equations require a nonzero rational time coefficient"
        )
    coefficient = -derivatives[(0, 2)] / denominator
    if wave:
        assert velocity is not None
        return _symrs._solve_wave_initial_value(coords, coefficient, profile, velocity)
    if zero_boundaries is None:
        boundaries = None
    else:
        left, right = zero_boundaries
        boundaries = E(left), E(right)
    return _symrs._solve_heat_initial_value(coords, coefficient, profile, boundaries)


def _initial_pde_data(
    func: Expr,
    x: Expr,
    t: Expr,
    ics: Mapping[Expr, ExprLike] | None,
    initial_time: ExprLike | None,
    initial_value: ExprLike | None,
    *,
    wave: bool,
) -> tuple[Expr, Expr | None]:
    velocity = None
    if ics is not None:
        if initial_time is not None or initial_value is not None:
            raise TypeError("pass either ics or initial_time and initial_value, not both")
        values = [
            item
            for item in _initial_items(ics, 2 if wave else 1)
            if item[0].function_name() == func.function_name()
        ]
        if len(values) != 1:
            raise ValueError("initial conditions must give one value of the dependent function")
        ((key, initial_value),) = values
        position, initial_time = _initial_arguments(key, func)
        if position != x:
            raise ValueError("the initial profile key must be u(x, initial_time)")
        if wave:
            derivative = func.diff(t).subs({t: E(initial_time)})
            if derivative not in ics:
                raise ValueError("a wave IVP requires a time derivative at the same initial time")
            velocity = E(ics[derivative])
    elif wave:
        raise TypeError("a wave IVP requires both displacement and velocity in ics")
    elif initial_value is None:
        raise TypeError("pdsolve requires ics or initial_value")
    if initial_time is not None and _exact_rational(E(initial_time)) != 0:
        raise NotImplementedError("PDE initial data must be at time zero")
    return E(initial_value), velocity
