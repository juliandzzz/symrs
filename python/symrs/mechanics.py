"""Symbolic multibody mechanics, robotics kinematics, and DAE structural reduction.

Derive equations of motion via Euler-Lagrange, Hamiltonian, Kane, and
recursive Newton-Euler formulations, compute SO(3)/SE(3) product-of-exponentials
kinematics and analytical inverse kinematics, and structurally reduce DAEs
with Pantelides and BLT tearing. For control theory use `symrs.control`; for
sparse automatic differentiation and KKT codegen use `symrs.sparse_ad`.

Parse robot descriptions with ``UrdfModel.from_xml`` or ``UrdfModel.from_file``.
A nonbranching robot converts to an exact kinematics and dynamics chain.
Use ``KinematicChain.geometric_jacobian`` for the Cartesian velocity of the
tool origin in the base frame.

Use ``ReducedDae.solve_regular_scalar`` to isolate exact regular rates of a
specialized scalar polynomial residual. ``LagrangianSystem.hamiltonian`` also
supports scalar relativistic kinetics with rational coefficients.

``DaeSystem.reduce_at(point)`` selects a local dummy-derivative chart. Its
``solve`` method returns a new point with algebraic unknowns and rates.
``LieGroup.So3``, ``LieGroup.Se3`` and ``LieGroup.UnitQuaternion`` compile
right-trivialized derivatives as ``symrs.sparse_ad.StageProgram`` kernels.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, NamedTuple, Union

from . import _symrs
from .core import Expr

if TYPE_CHECKING:
    from ._domain_stubs import (
        BltBlock,
        BltDecomposition,
        DaeSystem,
        HamiltonianSystem,
        IncidenceGraph,
        IndexOneDae,
        KaneBody,
        KinematicChain,
        LagrangianSystem,
        LieGroup,
        ReducedDae,
        RigidTransform,
        Rotation,
        ScrewAxis,
        SerialLink,
        UnitQuaternion,
        UrdfJointLimits,
        UrdfModel,
        UrdfSerialChain,
        _MechanicsModule,
    )

    _native: _MechanicsModule = _symrs._mechanics
else:
    _native = _symrs._mechanics
    LagrangianSystem = _native.LagrangianSystem
    DaeSystem = _native.DaeSystem
    IndexOneDae = _native.IndexOneDae
    LieGroup = _native.LieGroup
    HamiltonianSystem = _native.HamiltonianSystem
    KaneBody = _native.KaneBody
    SerialLink = _native.SerialLink
    Rotation = _native.Rotation
    RigidTransform = _native.RigidTransform
    UnitQuaternion = _native.UnitQuaternion
    ScrewAxis = _native.ScrewAxis
    KinematicChain = _native.KinematicChain
    IncidenceGraph = _native.IncidenceGraph
    BltDecomposition = _native.BltDecomposition
    BltBlock = _native.BltBlock
    ReducedDae = _native.ReducedDae
    UrdfJointLimits = _native.UrdfJointLimits
    UrdfModel = _native.UrdfModel
    UrdfSerialChain = _native.UrdfSerialChain

__all__ = [
    "BltBlock",
    "BltDecomposition",
    "DaeSystem",
    "HamiltonianSystem",
    "IncidenceGraph",
    "IndexOneDae",
    "KaneBody",
    "KaneEquations",
    "KinematicChain",
    "LagrangianSystem",
    "LieGroup",
    "ReducedDae",
    "RigidTransform",
    "Rotation",
    "ScrewAxis",
    "SerialLink",
    "UnitQuaternion",
    "UrdfJointLimits",
    "UrdfModel",
    "UrdfSerialChain",
    "blt_decompose",
    "kane_equations",
    "newton_euler_inverse_dynamics",
    "pantelides_reduce",
    "planar_2r_ik",
    "planar_3r_ik",
    "spherical_wrist_ik",
]

_Scalar = Union[Expr, str, int, Fraction]
_Variable = Union[Expr, str]
_Matrix = Sequence[Sequence[_Scalar]]
_Vector3 = tuple[_Scalar, _Scalar, _Scalar]
_Branch = Literal["positive", "negative"]


class KaneEquations(NamedTuple):
    """Hold the generalized forces and residuals from Kane's method.

    Each component is ordered by the generalized speeds. To obtain the
    equations of motion, set each residual to zero.

    Attributes
    ----------
    active : list of Expr
        Generalized active forces.
    inertia : list of Expr
        Generalized inertia forces, including their sign.
    residuals : list of Expr
        Componentwise sum of active and inertia forces.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import KaneBody, kane_equations
    >>> inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> body = KaneBody(2, inertia, ("u", 0, 0), (0, 0, 0), (0, 0, 0), ("f", 0, 0))
    >>> equations = kane_equations(["q"], ["u"], [("u", "du")], [body], "t")
    >>> equations.residuals == [E("f - 2*du")]
    True
    """

    active: list[Expr]
    inertia: list[Expr]
    residuals: list[Expr]


def kane_equations(
    coordinates: Sequence[_Variable],
    coordinate_rates: Sequence[_Scalar],
    speeds: Sequence[tuple[_Variable, _Variable]],
    bodies: Sequence[KaneBody],
    time: _Variable,
) -> KaneEquations:
    """Form Kane's equations of motion for a multibody system.

    The method projects the applied and inertial forces and moments
    onto the partial velocities associated with each generalized speed.

    Parameters
    ----------
    coordinates : sequence of Expr or str
        Generalized coordinate symbols.
    coordinate_rates : sequence of scalar expressions
        Expressions for the coordinate time derivatives, in coordinate order.
    speeds : sequence of tuple of Expr or str
        Ordered (speed, time derivative) symbol pairs.
    bodies : sequence of KaneBody
        Bodies whose active and inertia forces contribute to the equations.
    time : Expr or str
        Symbol for time, distinct from all coordinates and speed symbols.

    Returns
    -------
    KaneEquations
        Active forces, inertia forces, and their componentwise sums,
        in the order of `speeds`.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import KaneBody, kane_equations
    >>> inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> body = KaneBody(2, inertia, ("u", 0, 0), (0, 0, 0), (0, 0, 0), ("f", 0, 0))
    >>> equations = kane_equations(["q"], ["u"], [("u", "du")], [body], "t")
    >>> equations.residuals == [E("f - 2*du")]
    True
    """
    return KaneEquations(
        *_native.kane_equations(coordinates, coordinate_rates, speeds, bodies, time)
    )


def newton_euler_inverse_dynamics(
    links: Sequence[SerialLink],
    coordinates: Sequence[_Scalar],
    velocities: Sequence[_Scalar],
    accelerations: Sequence[_Scalar],
    gravity: _Vector3,
    tip_load: tuple[_Vector3, _Vector3] | None = None,
) -> list[Expr]:
    """Compute the joint efforts for a prescribed motion and tip load.

    Recursive Newton-Euler dynamics propagates motion from the base
    to the tip and accumulates the wrenches back toward the base.

    Parameters
    ----------
    links : sequence of SerialLink
        Links from the fixed base to the tip.
    coordinates : sequence of scalar expressions
        Joint displacements, one per link in order.
    velocities : sequence of scalar expressions
        Joint velocities in the same order.
    accelerations : sequence of scalar expressions
        Joint accelerations in the same order.
    gravity : tuple of three scalar expressions
        Gravitational acceleration in the fixed base frame.
    tip_load : tuple of two 3-vectors or None, optional
        (Moment, force) wrench to balance, expressed in the last link
        frame. The default is no tip load.

    Returns
    -------
    list of Expr
        Required joint torques or forces in link order.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import RigidTransform, ScrewAxis, SerialLink
    >>> from symrs.mechanics import newton_euler_inverse_dynamics
    >>> axis = ScrewAxis.prismatic((1, 0, 0))
    >>> inertia = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    >>> link = SerialLink(axis, RigidTransform.identity(), 2, (0, 0, 0), inertia)
    >>> newton_euler_inverse_dynamics([link], [0], [0], ["a"], (0, 0, 0)) == [E("2*a")]
    True
    """
    return _native.newton_euler_inverse_dynamics(
        links, coordinates, velocities, accelerations, gravity, tip_load
    )


def planar_2r_ik(
    pose: tuple[_Scalar, _Scalar], lengths: tuple[_Scalar, _Scalar], branch: _Branch = "positive"
) -> list[Expr]:
    """Solve the position inverse kinematics of a planar two-joint arm.

    Both joints are revolute, and both links point along the positive
    x-axis in the zero-angle configuration.

    Parameters
    ----------
    pose : tuple of two scalar expressions
        Target tip position (x, y).
    lengths : tuple of two scalar expressions
        Positive link lengths in base-to-tip order.
    branch : {'positive', 'negative'}, optional
        Sign of the second joint angle, defaulting to `"positive"`.

    Returns
    -------
    list of Expr
        First and second joint angles in radians on the selected branch. At
        the folded origin with equal links, the first angle is set to zero.

    Raises
    ------
    ValueError
        If the pose is unreachable, a link length is invalid, or the
        origin is requested and equality of the link lengths is unknown.

    Examples
    --------
    >>> from math import pi
    >>> from symrs.mechanics import planar_2r_ik
    >>> angles = planar_2r_ik((1, 1), (1, 1))
    >>> [round(angle.eval_f64({}) / pi, 6) for angle in angles]
    [0.0, 0.5]
    """
    return _native.planar_2r_ik(pose, lengths, branch)


def planar_3r_ik(
    pose: tuple[_Scalar, _Scalar, _Scalar],
    lengths: tuple[_Scalar, _Scalar, _Scalar],
    branch: _Branch = "positive",
) -> list[Expr]:
    """Solve the pose inverse kinematics of a planar three-joint arm.

    All joints are revolute. The solver subtracts the third link at
    the requested orientation and solves the resulting two-joint problem.

    Parameters
    ----------
    pose : tuple of three scalar expressions
        Target tip x, y, and orientation in radians measured from the
        positive x-axis.
    lengths : tuple of three scalar expressions
        Positive link lengths in base-to-tip order.
    branch : {'positive', 'negative'}, optional
        Sign of the second joint angle, defaulting to `"positive"`.

    Returns
    -------
    list of Expr
        Three joint angles in radians in base-to-tip order.

    Examples
    --------
    >>> from math import pi
    >>> from symrs.mechanics import planar_3r_ik
    >>> angles = planar_3r_ik((2, 1, 0), (1, 1, 1))
    >>> [round(angle.eval_f64({}) / pi, 6) for angle in angles]
    [0.0, 0.5, -0.5]
    """
    return _native.planar_3r_ik(pose, lengths, branch)


def spherical_wrist_ik(rotation: Rotation, branch: _Branch = "positive") -> list[Expr]:
    """Recover Z-Y-Z joint angles for a spherical wrist.

    The returned angles (alpha, beta, gamma) give the rotation
    Rz(alpha) Ry(beta) Rz(gamma). At a known polar singularity, the
    solver chooses gamma = 0.

    Parameters
    ----------
    rotation : Rotation
        Desired wrist orientation.
    branch : {'positive', 'negative'}, optional
        Sign of the middle angle, defaulting to `"positive"`.

    Returns
    -------
    list of Expr
        The three successive joint angles in radians.

    Examples
    --------
    >>> from math import pi
    >>> from symrs.mechanics import Rotation, spherical_wrist_ik
    >>> rotation = Rotation.from_matrix([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    >>> angles = spherical_wrist_ik(rotation)
    >>> [round(angle.eval_f64({}) / pi, 6) for angle in angles]
    [0.0, 0.5, 0.0]
    """
    return _native.spherical_wrist_ik(rotation, branch)


def blt_decompose(graph: IncidenceGraph) -> BltDecomposition:
    """Partition an incidence graph and order its well-determined blocks.

    Block lower triangular (BLT) decomposition uses structural
    matching and dependencies, not numerical equation values.

    Parameters
    ----------
    graph : IncidenceGraph
        Bipartite graph of equation-variable incidences.

    Returns
    -------
    BltDecomposition
        Structural partitions and causal blocks, including tearing data.

    Examples
    --------
    >>> from symrs.mechanics import IncidenceGraph, blt_decompose
    >>> graph = IncidenceGraph(2, 2, [(0, 0), (1, 0), (1, 1)])
    >>> [block.evaluation_order for block in blt_decompose(graph).blocks]
    [[(0, 0)], [(1, 1)]]
    """
    return graph.blt_decompose()


def pantelides_reduce(
    residuals: Sequence[_Scalar], chains: Sequence[Sequence[_Variable]], time: _Variable = "t"
) -> ReducedDae:
    """Reduce the structural index of a differential-algebraic system.

    The Pantelides algorithm differentiates selected equations to obtain
    a matching against the highest derivatives. Earlier equations remain
    constraints on consistent initial values; a structural match does
    not establish analytic regularity.

    Parameters
    ----------
    residuals : sequence of scalar expressions
        Equation expressions to set to zero, one per variable chain.
    chains : sequence of sequences of Expr or str
        One nonempty derivative chain per variable, from the base symbol
        through its supplied derivatives; include extra derivatives if
        reduction may need them. Algebraic variables can use singleton
        chains. Symbols must be distinct across all chains and time.
    time : Expr or str, optional
        Independent time symbol. Defaults to `"t"`.

    Returns
    -------
    ReducedDae
        Reduced residuals, highest derivative symbols, and consistency data.

    Examples
    --------
    >>> from symrs import E
    >>> from symrs.mechanics import pantelides_reduce
    >>> reduced = pantelides_reduce(["ddx + lam", "x - 1"], [["x", "dx", "ddx"], ["lam"]])
    >>> reduced.structural_index, reduced.reduced_index
    (3, 1)
    >>> reduced.consistency_residuals(1) == [E("x - 1"), E("dx")]
    True
    """
    return _native.pantelides_reduce(residuals, chains, time)
