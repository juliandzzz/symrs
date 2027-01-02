"""Native exact mathematics and numerical-analysis extension contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from typing import Literal, NoReturn

from ._symrs import Expr, ExprLike, Polynomial, SymbolLike

_Scalar = ExprLike | str
_ComplexPair = tuple[_Scalar, _Scalar]

class Permutation:
    """A bijection of zero-based point indices."""

    def __init__(self, images: Sequence[int]) -> None:
        """Initialize the Permutation from the supplied data.

        Parameters
        ----------
        images : Sequence[int]
            Zero-based images in domain order; each index must occur exactly once.
        """
        ...

    @property
    def images(self) -> list[int]:
        """Return the stored images.

        Returns
        -------
        list[int]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def degree(self) -> int:
        """Return the stored degree.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def is_even(self) -> bool:
        """Test whether this object is even.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def apply(self, point: int) -> int:
        """Compute the apply.

        Parameters
        ----------
        point : int
            Coordinates of the point in the declared order.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def compose(self, right: Permutation) -> Permutation:
        """Apply the compose operation to these objects.

        Parameters
        ----------
        right : Permutation
            Right for this computation.

        Returns
        -------
        Permutation
            A new object representing the result.
        """
        ...

    def inverse(self) -> Permutation:
        """Compute the inverse.

        Returns
        -------
        Permutation
            A new object representing the result.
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

class FiniteGroup:
    """An exact finite permutation group represented by a stabilizer chain."""

    def __new__(cls, _unconstructible: NoReturn, /) -> FiniteGroup: ...
    @staticmethod
    def from_generators(degree: int, generators: Sequence[Permutation]) -> FiniteGroup:
        """Construct the from generators case.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.
        generators : Sequence[Permutation]
            Generators for this computation.

        Returns
        -------
        FiniteGroup
            A new object representing the result.
        """
        ...

    @staticmethod
    def symmetric(degree: int) -> FiniteGroup:
        """Construct the symmetric case.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        FiniteGroup
            A new object representing the result.
        """
        ...

    @staticmethod
    def alternating(degree: int) -> FiniteGroup:
        """Construct the alternating case.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        FiniteGroup
            A new object representing the result.
        """
        ...

    @staticmethod
    def cyclic(degree: int) -> FiniteGroup:
        """Construct the cyclic case.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        FiniteGroup
            A new object representing the result.
        """
        ...

    @staticmethod
    def dihedral(degree: int) -> FiniteGroup:
        """Construct the dihedral case.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        FiniteGroup
            A new object representing the result.
        """
        ...

    @property
    def degree(self) -> int:
        """Return the stored degree.

        Returns
        -------
        int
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

    def contains(self, permutation: Permutation) -> bool:
        """Compute the contains.

        Parameters
        ----------
        permutation : Permutation
            Permutation for this computation.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def orbits(self) -> list[list[int]]:
        """Compute the orbits.

        Returns
        -------
        list[list[int]]
            The result of the computation in the documented representation.
        """
        ...

    def conjugacy_classes(self) -> list[tuple[Permutation, int]]:
        """Compute the conjugacy classes.

        Returns
        -------
        list[tuple[Permutation, int]]
            The result of the computation in the documented representation.
        """
        ...

    def character_table(self) -> CharacterTable:
        """Compute the character table.

        Returns
        -------
        CharacterTable
            The result of the computation in the documented representation.
        """
        ...

    def sylow_subgroup(self, prime: int) -> FiniteGroup:
        """Compute the sylow subgroup.

        Parameters
        ----------
        prime : int
            Prime for this computation.

        Returns
        -------
        FiniteGroup
            A new object representing the result.
        """
        ...

    def burnside_orbit_count(self, colors: int) -> int:
        """Count colorings modulo the group action by Burnside's lemma.

        Parameters
        ----------
        colors : int
            Number of colors, or distinct symbols for the color inventory.

        Returns
        -------
        int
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

class CharacterTable:
    """An exact table of irreducible characters and conjugacy classes."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CharacterTable: ...
    @property
    def classes(self) -> list[tuple[Permutation, int]]:
        """Return the stored classes.

        Returns
        -------
        list[tuple[Permutation, int]]
            The result of the computation in the documented representation.
        """
        ...

    def verify_row_orthogonality(self) -> bool:
        """Verify row orthogonality exactly.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def verify_column_orthogonality(self) -> bool:
        """Verify column orthogonality exactly.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    @property
    def irreducibles(self) -> list[list[tuple[int, list[Fraction]]]]:
        """Return cyclotomic conductors and ascending power-basis coefficients.

        Returns
        -------
        list[list[tuple[int, list[Fraction]]]]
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

class FiniteRelation:
    """A binary relation on a finite labeled ground set."""

    def __init__(self, size: int, pairs: Sequence[tuple[int, int]]) -> None:
        """Initialize the FiniteRelation from the supplied data.

        Parameters
        ----------
        size : int
            Number of indexed elements.
        pairs : Sequence[tuple[int, int]]
            Pairs of zero-based indices or paired coordinate symbols.
        """
        ...

    @staticmethod
    def with_labels(labels: Sequence[str], pairs: Sequence[tuple[int, int]]) -> FiniteRelation:
        """Construct the with labels case.

        Parameters
        ----------
        labels : Sequence[str]
            Distinct element labels in index order.
        pairs : Sequence[tuple[int, int]]
            Pairs of zero-based indices or paired coordinate symbols.

        Returns
        -------
        FiniteRelation
            A new object representing the result.
        """
        ...

    @property
    def labels(self) -> list[str]:
        """Return the stored labels.

        Returns
        -------
        list[str]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def pairs(self) -> list[tuple[int, int]]:
        """Return the stored pairs.

        Returns
        -------
        list[tuple[int, int]]
            The result of the computation in the documented representation.
        """
        ...

    def contains(self, x: int, y: int) -> bool:
        """Compute the contains.

        Parameters
        ----------
        x : int
            X for this computation.
        y : int
            Y for this computation.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_reflexive(self) -> bool:
        """Test whether this object is reflexive.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_symmetric(self) -> bool:
        """Test whether this object is symmetric.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_transitive(self) -> bool:
        """Test whether this object is transitive.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_partial_order(self) -> bool:
        """Test whether this object is partial order.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_equivalence(self) -> bool:
        """Test whether this object is equivalence.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def converse(self) -> FiniteRelation:
        """Compute the converse.

        Returns
        -------
        FiniteRelation
            A new object representing the result.
        """
        ...

    def reflexive_closure(self) -> FiniteRelation:
        """Compute the reflexive closure.

        Returns
        -------
        FiniteRelation
            A new object representing the result.
        """
        ...

    def symmetric_closure(self) -> FiniteRelation:
        """Compute the symmetric closure.

        Returns
        -------
        FiniteRelation
            A new object representing the result.
        """
        ...

    def transitive_closure(self) -> FiniteRelation:
        """Compute the transitive closure.

        Returns
        -------
        FiniteRelation
            A new object representing the result.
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

class Poset:
    """A finite partial order on zero-based element indices."""

    def __init__(self, relation: FiniteRelation) -> None:
        """Initialize the Poset from the supplied data.

        Parameters
        ----------
        relation : FiniteRelation
            Relation for this computation.
        """
        ...

    @staticmethod
    def from_edges(size: int, edges: Sequence[tuple[int, int]]) -> Poset:
        """Construct the from edges case.

        Parameters
        ----------
        size : int
            Number of indexed elements.
        edges : Sequence[tuple[int, int]]
            Edges for this computation.

        Returns
        -------
        Poset
            A new object representing the result.
        """
        ...

    def __len__(self) -> int:
        """Return the number of indexed elements.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def leq(self, x: int, y: int) -> bool:
        """Compute the leq.

        Parameters
        ----------
        x : int
            X for this computation.
        y : int
            Y for this computation.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def hasse_edges(self) -> list[tuple[int, int]]:
        """Compute the hasse edges.

        Returns
        -------
        list[tuple[int, int]]
            The result of the computation in the documented representation.
        """
        ...

    def linear_extensions(self) -> list[list[int]]:
        """Compute the linear extensions.

        Returns
        -------
        list[list[int]]
            The result of the computation in the documented representation.
        """
        ...

    def linear_extension_count(self) -> int:
        """Compute the linear extension count.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def dilworth_decomposition(self) -> tuple[list[list[int]], list[int]]:
        """Compute the dilworth decomposition.

        Returns
        -------
        tuple[list[list[int]], list[int]]
            The result of the computation in the documented representation.
        """
        ...

    def mobius(self, lower: int, upper: int) -> Fraction | None:
        """Return the incidence Möbius function on a comparable interval.

        Parameters
        ----------
        lower : int
            Lower for this computation.
        upper : int
            Whether to use the upper boundary value.

        Returns
        -------
        Fraction | None
            The computed value, or None when no value applies.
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

class Lattice:
    """A finite lattice with computable meets and joins."""

    def __init__(self, poset: Poset) -> None:
        """Initialize the Lattice from the supplied data.

        Parameters
        ----------
        poset : Poset
            Poset for this computation.
        """
        ...

    @property
    def poset(self) -> Poset:
        """Return the stored poset.

        Returns
        -------
        Poset
            The result of the computation in the documented representation.
        """
        ...

    @property
    def bottom(self) -> int:
        """Return the stored bottom.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def top(self) -> int:
        """Return the stored top.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def meet(self, x: int, y: int) -> int | None:
        """Compute the meet.

        Parameters
        ----------
        x : int
            X for this computation.
        y : int
            Y for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def join(self, x: int, y: int) -> int | None:
        """Compute the join.

        Parameters
        ----------
        x : int
            X for this computation.
        y : int
            Y for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def is_distributive(self) -> bool:
        """Test whether this object is distributive.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_modular(self) -> bool:
        """Test whether this object is modular.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_boolean(self) -> bool:
        """Test whether this object is boolean.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def birkhoff(self) -> tuple[list[int], list[list[int]]]:
        """Return join irreducibles and the order ideal for each lattice element.

        Returns
        -------
        tuple[list[int], list[list[int]]]
            The result of the computation in the documented representation.
        """
        ...

    def lfp(self, mapping: Sequence[int]) -> tuple[int, list[int]]:
        """Iterate a monotone endomorphism from bottom to its least fixed point.

        Parameters
        ----------
        mapping : Sequence[int]
            Images of the monotone map in lattice-index order.

        Returns
        -------
        tuple[int, list[int]]
            The result of the computation in the documented representation.
        """
        ...

    def gfp(self, mapping: Sequence[int]) -> tuple[int, list[int]]:
        """Iterate a monotone endomorphism from top to its greatest fixed point.

        Parameters
        ----------
        mapping : Sequence[int]
            Images of the monotone map in lattice-index order.

        Returns
        -------
        tuple[int, list[int]]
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

class HeytingAlgebra:
    """A finite lattice with intuitionistic implication."""

    def __init__(self, lattice: Lattice) -> None:
        """Initialize the HeytingAlgebra from the supplied data.

        Parameters
        ----------
        lattice : Lattice
            Lattice for this computation.
        """
        ...

    def implies(self, a: int, b: int) -> int | None:
        """Compute the implies.

        Parameters
        ----------
        a : int
            A for this computation.
        b : int
            B for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def pseudocomplement(self, a: int) -> int | None:
        """Compute the pseudocomplement.

        Parameters
        ----------
        a : int
            A for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def verify_axioms(self) -> bool:
        """Verify axioms exactly.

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

class GaloisConnection:
    """A verified monotone adjunction between finite posets."""

    def __init__(
        self, left: Poset, right: Poset, forward: Sequence[int], backward: Sequence[int]
    ) -> None:
        """Initialize the GaloisConnection from the supplied data.

        Parameters
        ----------
        left : Poset
            Left for this computation.
        right : Poset
            Right for this computation.
        forward : Sequence[int]
            Forward for this computation.
        backward : Sequence[int]
            Backward for this computation.
        """
        ...

    def forward(self, index: int) -> int | None:
        """Compute the forward.

        Parameters
        ----------
        index : int
            Index for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def backward(self, index: int) -> int | None:
        """Compute the backward.

        Parameters
        ----------
        index : int
            Index for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def closure(self, index: int) -> int | None:
        """Compute the closure.

        Parameters
        ----------
        index : int
            Index for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def kernel(self, index: int) -> int | None:
        """Compute the kernel.

        Parameters
        ----------
        index : int
            Index for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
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

class FormalContext:
    """Finite object-attribute incidence for formal concept analysis."""

    def __init__(self, objects: int, attributes: int, incidence: Sequence[tuple[int, int]]) -> None:
        """Initialize the FormalContext from the supplied data.

        Parameters
        ----------
        objects : int
            Objects for this computation.
        attributes : int
            Attributes for this computation.
        incidence : Sequence[tuple[int, int]]
            Incidence for this computation.
        """
        ...

    def concept_lattice(self) -> tuple[Lattice, list[tuple[list[int], list[int]]]]:
        """Compute formal concepts and their lattice ordered by extent inclusion.

        Returns
        -------
        tuple[Lattice, list[tuple[list[int], list[int]]]]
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

class Egf:
    """A truncated exponential generating function storing labeled counts."""

    def __init__(self, coefficients: Sequence[_Scalar]) -> None:
        """Initialize the Egf from the supplied data.

        Parameters
        ----------
        coefficients : Sequence[_Scalar]
            Exact coefficients in ascending order unless stated otherwise.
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
    def coefficients(self) -> list[Fraction]:
        """Return the stored coefficients.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def multiply(self, other: Egf) -> Egf:
        """Apply the multiply operation to these objects.

        Parameters
        ----------
        other : Egf
            Other for this computation.

        Returns
        -------
        Egf
            A new object representing the result.
        """
        ...

    def compose(self, other: Egf) -> Egf:
        """Apply the compose operation to these objects.

        Parameters
        ----------
        other : Egf
            Other for this computation.

        Returns
        -------
        Egf
            A new object representing the result.
        """
        ...

    def exp(self) -> Egf:
        """Compute the exp.

        Returns
        -------
        Egf
            A new object representing the result.
        """
        ...

    def log(self) -> Egf:
        """Compute the log.

        Returns
        -------
        Egf
            A new object representing the result.
        """
        ...

    def revert(self) -> Egf:
        """Compute the revert.

        Returns
        -------
        Egf
            A new object representing the result.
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

class Ogf:
    """A truncated ordinary generating function over the rationals."""

    def __init__(self, coefficients: Sequence[_Scalar]) -> None:
        """Initialize the Ogf from the supplied data.

        Parameters
        ----------
        coefficients : Sequence[_Scalar]
            Exact coefficients in ascending order unless stated otherwise.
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
    def coefficients(self) -> list[Fraction]:
        """Return the stored coefficients.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def add(self, other: Ogf) -> Ogf:
        """Apply the add operation to these objects.

        Parameters
        ----------
        other : Ogf
            Other for this computation.

        Returns
        -------
        Ogf
            A new object representing the result.
        """
        ...

    def multiply(self, other: Ogf) -> Ogf:
        """Apply the multiply operation to these objects.

        Parameters
        ----------
        other : Ogf
            Other for this computation.

        Returns
        -------
        Ogf
            A new object representing the result.
        """
        ...

    def inverse(self) -> Ogf:
        """Compute the inverse.

        Returns
        -------
        Ogf
            A new object representing the result.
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

class CycleIndex:
    """Pólya's exact cycle index of a permutation action."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CycleIndex: ...
    @staticmethod
    def from_group(group: FiniteGroup) -> CycleIndex:
        """Construct the from group case.

        Parameters
        ----------
        group : FiniteGroup
            Group for this computation.

        Returns
        -------
        CycleIndex
            A new object representing the result.
        """
        ...

    def count_colorings(self, colors: int) -> int:
        """Compute the count colorings.

        Parameters
        ----------
        colors : int
            Number of colors, or distinct symbols for the color inventory.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def terms(self) -> list[tuple[list[int], Fraction]]:
        """Compute the terms.

        Returns
        -------
        list[tuple[list[int], Fraction]]
            The result of the computation in the documented representation.
        """
        ...

    def inventory(self, colors: Sequence[SymbolLike]) -> Expr:
        """Compute the inventory.

        Parameters
        ----------
        colors : Sequence[SymbolLike]
            Number of colors, or distinct symbols for the color inventory.

        Returns
        -------
        Expr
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

class SpeciesCycleIndex:
    """A truncated cycle index of a combinatorial species."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SpeciesCycleIndex: ...
    @staticmethod
    def primitive(name: str, order: int) -> SpeciesCycleIndex:
        """Construct the primitive case.

        Parameters
        ----------
        name : str
            Name for this computation.
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    @staticmethod
    def sets_of_size(size: int, order: int) -> SpeciesCycleIndex:
        """Construct the sets of size case.

        Parameters
        ----------
        size : int
            Number of indexed elements.
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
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

    def plus(self, other: SpeciesCycleIndex) -> SpeciesCycleIndex:
        """Apply the plus operation to these objects.

        Parameters
        ----------
        other : SpeciesCycleIndex
            Other for this computation.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    def times(self, other: SpeciesCycleIndex) -> SpeciesCycleIndex:
        """Apply the times operation to these objects.

        Parameters
        ----------
        other : SpeciesCycleIndex
            Other for this computation.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    def compose(self, other: SpeciesCycleIndex) -> SpeciesCycleIndex:
        """Apply the compose operation to these objects.

        Parameters
        ----------
        other : SpeciesCycleIndex
            Other for this computation.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    def cartesian(self, other: SpeciesCycleIndex) -> SpeciesCycleIndex:
        """Apply the cartesian operation to these objects.

        Parameters
        ----------
        other : SpeciesCycleIndex
            Other for this computation.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    def point(self) -> SpeciesCycleIndex:
        """Compute the point.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    def derivative(self) -> SpeciesCycleIndex:
        """Compute the derivative.

        Returns
        -------
        SpeciesCycleIndex
            A new object representing the result.
        """
        ...

    def egf(self) -> Egf:
        """Compute the egf.

        Returns
        -------
        Egf
            The result of the computation in the documented representation.
        """
        ...

    def ogf(self) -> Ogf:
        """Compute the ogf.

        Returns
        -------
        Ogf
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

class SingularityTransfer:
    """Universal coefficients for power-logarithm singularity transfer."""

    def __new__(cls, _unconstructible: NoReturn, /) -> SingularityTransfer: ...
    def coefficient_weights(
        self, power: int, logarithm: int, alpha: _Scalar, beta: _Scalar
    ) -> list[Fraction]:
        """Compute the coefficient weights.

        Parameters
        ----------
        power : int
            Power for this computation.
        logarithm : int
            Logarithm for this computation.
        alpha : _Scalar
            Alpha for this computation.
        beta : _Scalar
            Beta for this computation.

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

def singularity_transfer(power_order: int, logarithmic_order: int) -> SingularityTransfer:
    """Compute the singularity transfer.

    Parameters
    ----------
    power_order : int
        Power order for this computation.
    logarithmic_order : int
        Logarithmic order for this computation.

    Returns
    -------
    SingularityTransfer
        The result of the computation in the documented representation.
    """
    ...

def smith_normal_form(
    matrix: Sequence[Sequence[int]],
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    """Compute Smith form S and unimodular transforms U, V with S = U A V.

    Parameters
    ----------
    matrix : Sequence[Sequence[int]]
        Matrix rows in their original order.

    Returns
    -------
    tuple[list[list[int]], list[list[int]], list[list[int]]]
        Tuple ``(S, U, V)`` with Smith normal form ``S`` and unimodular
        transforms ``U, V`` satisfying ``U @ A @ V == S`` (unlike
        ``Matrix.smith_normal_form()``, which returns ``(U, S, V)``).
    """
    ...

def hermite_normal_form(
    matrix: Sequence[Sequence[int]], *, column: bool = False
) -> tuple[list[list[int]], list[list[int]]]:
    """Compute the Hermite form and its unimodular basis transform.

    Parameters
    ----------
    matrix : Sequence[Sequence[int]]
        Matrix rows in their original order.
    column : bool
        Compute column Hermite form rather than row Hermite form.

    Returns
    -------
    tuple[list[list[int]], list[list[int]]]
        The result of the computation in the documented representation.
    """
    ...

def jordan_normal_form(
    entries: Sequence[Sequence[_Scalar]],
) -> tuple[list[list[Expr]], list[list[Expr]]]:
    """Compute Jordan form J and a basis P with A P = P J.

    Parameters
    ----------
    entries : Sequence[Sequence[_Scalar]]
        Matrix or stencil entries in row order.

    Returns
    -------
    tuple[list[list[Expr]], list[list[Expr]]]
        The result of the computation in the documented representation.
    """
    ...

def rational_canonical_form(
    matrix: Sequence[Sequence[_Scalar]],
) -> tuple[list[list[Expr]], list[list[Expr]], list[list[Expr]]]:
    """Compute Frobenius form F, basis P, and inverse P⁻¹.

    Parameters
    ----------
    matrix : Sequence[Sequence[_Scalar]]
        Matrix rows in their original order.

    Returns
    -------
    tuple[list[list[Expr]], list[list[Expr]], list[list[Expr]]]
        The result of the computation in the documented representation.
    """
    ...

class PlaneCurve:
    """An affine plane curve with an exact polynomial equation."""

    def __init__(self, equation: _Scalar, x: SymbolLike, y: SymbolLike) -> None:
        """Initialize the PlaneCurve from the supplied data.

        Parameters
        ----------
        equation : _Scalar
            Equation for this computation.
        x : SymbolLike
            X for this computation.
        y : SymbolLike
            Y for this computation.
        """
        ...

    def singularities(self) -> list[PlaneSingularity]:
        """Compute the singularities.

        Returns
        -------
        list[PlaneSingularity]
            The result of the computation in the documented representation.
        """
        ...

    def puiseux_branches(self, point: tuple[_Scalar, _Scalar], order: int) -> list[PuiseuxBranch]:
        """Compute the puiseux branches.

        Parameters
        ----------
        point : tuple[_Scalar, _Scalar]
            Coordinates of the point in the declared order.
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        list[PuiseuxBranch]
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

class PuiseuxBranch:
    """A geometric branch with a truncated local parametrization."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PuiseuxBranch: ...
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
    def ramification_index(self) -> int:
        """Return the stored ramification index.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def x_terms(self) -> list[tuple[int, Expr]]:
        """Return the stored x terms.

        Returns
        -------
        list[tuple[int, Expr]]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def y_terms(self) -> list[tuple[int, Expr]]:
        """Return the stored y terms.

        Returns
        -------
        list[tuple[int, Expr]]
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

class PlaneSingularity:
    """A closed singular point of an affine plane curve."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PlaneSingularity: ...
    @property
    def multiplicity(self) -> int:
        """Return the stored multiplicity.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def delta(self) -> int:
        """Return the stored delta.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def geometric_branches(self) -> int:
        """Return the stored geometric branches.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def is_ordinary(self) -> bool:
        """Return the stored is ordinary.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def residue_representation(self, variable: SymbolLike) -> tuple[Expr, list[Expr]]:
        """Compute the residue representation.

        Parameters
        ----------
        variable : SymbolLike
            Independent symbol of the computation.

        Returns
        -------
        tuple[Expr, list[Expr]]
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

class ProjectiveIntersection:
    """The exact closed-point intersection cycle of two plane curves."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ProjectiveIntersection: ...
    @property
    def bezout_number(self) -> int:
        """Return the stored bezout number.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def point_lengths(self) -> list[tuple[int, int, int]]:
        """Return the stored point lengths.

        Returns
        -------
        list[tuple[int, int, int]]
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

def projective_plane_genus(equation: _Scalar, axes: Sequence[SymbolLike]) -> int:
    """Compute the projective plane genus.

    Parameters
    ----------
    equation : _Scalar
        Equation for this computation.
    axes : Sequence[SymbolLike]
        Distinct coordinate symbols in their intended order.

    Returns
    -------
    int
        The result of the computation in the documented representation.
    """
    ...

def projective_curve_intersection(
    first: _Scalar, second: _Scalar, axes: Sequence[SymbolLike]
) -> ProjectiveIntersection:
    """Compute Bézout multiplicities for curves without a common component.

    Parameters
    ----------
    first : _Scalar
        First for this computation.
    second : _Scalar
        Second for this computation.
    axes : Sequence[SymbolLike]
        Distinct coordinate symbols in their intended order.

    Returns
    -------
    ProjectiveIntersection
        The result of the computation in the documented representation.
    """
    ...

class FusionRing:
    """A based ring of nonnegative fusion multiplicities."""

    def __init__(self, duals: Sequence[int], coefficients: Sequence[int]) -> None:
        """Initialize the FusionRing from the supplied data.

        Parameters
        ----------
        duals : Sequence[int]
            Duals for this computation.
        coefficients : Sequence[int]
            Exact coefficients in ascending order unless stated otherwise.
        """
        ...

    @staticmethod
    def fibonacci() -> FusionRing:
        """Construct the fibonacci case.

        Returns
        -------
        FusionRing
            A new object representing the result.
        """
        ...

    @staticmethod
    def ising() -> FusionRing:
        """Construct the ising case.

        Returns
        -------
        FusionRing
            A new object representing the result.
        """
        ...

    @staticmethod
    def cyclic(order: int) -> FusionRing:
        """Construct the cyclic case.

        Parameters
        ----------
        order : int
            Requested inclusive truncation or maximum differentiation order.

        Returns
        -------
        FusionRing
            A new object representing the result.
        """
        ...

    @staticmethod
    def su2(level: int) -> FusionRing:
        """Construct the su2 case.

        Parameters
        ----------
        level : int
            Level for this computation.

        Returns
        -------
        FusionRing
            A new object representing the result.
        """
        ...

    @property
    def rank(self) -> int:
        """Return the stored rank.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def coefficient(self, a: int, b: int, c: int) -> int | None:
        """Compute the coefficient.

        Parameters
        ----------
        a : int
            A for this computation.
        b : int
            B for this computation.
        c : int
            C for this computation.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
        """
        ...

    def fusion_matrix(self, a: int) -> list[list[int]] | None:
        """Compute the fusion matrix.

        Parameters
        ----------
        a : int
            A for this computation.

        Returns
        -------
        list[list[int]] | None
            The computed value, or None when no value applies.
        """
        ...

    def quantum_dimensions(self) -> list[Expr]:
        """Compute the quantum dimensions.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    def total_quantum_dimension(self) -> Expr:
        """Compute the total quantum dimension.

        Returns
        -------
        Expr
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

class ModularData:
    """Exact modular S and T matrices with a fusion ring."""

    def __init__(
        self,
        ring: FusionRing,
        conductor: int,
        s: Sequence[Sequence[_Scalar]],
        twists: Sequence[_Scalar],
    ) -> None:
        """Initialize the ModularData from the supplied data.

        Parameters
        ----------
        ring : FusionRing
            Ring for this computation.
        conductor : int
            Conductor for this computation.
        s : Sequence[Sequence[_Scalar]]
            S for this computation.
        twists : Sequence[_Scalar]
            Twists for this computation.
        """
        ...

    @staticmethod
    def fibonacci() -> ModularData:
        """Construct the fibonacci case.

        Returns
        -------
        ModularData
            A new object representing the result.
        """
        ...

    @staticmethod
    def ising() -> ModularData:
        """Construct the ising case.

        Returns
        -------
        ModularData
            A new object representing the result.
        """
        ...

    @staticmethod
    def semion() -> ModularData:
        """Construct the semion case.

        Returns
        -------
        ModularData
            A new object representing the result.
        """
        ...

    @staticmethod
    def primitive_root(conductor: int) -> Expr:
        """Construct the primitive root case.

        Parameters
        ----------
        conductor : int
            Conductor for this computation.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def s(self) -> list[list[Expr]]:
        """Return the stored s.

        Returns
        -------
        list[list[Expr]]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def t(self) -> list[list[Expr]]:
        """Return the stored t.

        Returns
        -------
        list[list[Expr]]
            The result of the computation in the documented representation.
        """
        ...

    def verlinde_coefficient(self, a: int, b: int, c: int) -> Expr:
        """Compute the fusion coefficient from the modular S matrix.

        Parameters
        ----------
        a : int
            A for this computation.
        b : int
            B for this computation.
        c : int
            C for this computation.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def verify_unitarity(self) -> bool:
        """Verify unitarity exactly.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def verify_verlinde(self) -> bool:
        """Verify verlinde exactly.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def partition_function(self, genus: int) -> Expr:
        """Evaluate the closed-surface two-dimensional TQFT partition function.

        Parameters
        ----------
        genus : int
            Genus for this computation.

        Returns
        -------
        Expr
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

class BraidedFusionCategory:
    """An exact multiplicity-free braided fusion category."""

    def __new__(cls, _unconstructible: NoReturn, /) -> BraidedFusionCategory: ...
    @staticmethod
    def fibonacci() -> BraidedFusionCategory:
        """Construct the fibonacci case.

        Returns
        -------
        BraidedFusionCategory
            A new object representing the result.
        """
        ...

    @staticmethod
    def ising() -> BraidedFusionCategory:
        """Construct the ising case.

        Returns
        -------
        BraidedFusionCategory
            A new object representing the result.
        """
        ...

    @staticmethod
    def semion() -> BraidedFusionCategory:
        """Construct the semion case.

        Returns
        -------
        BraidedFusionCategory
            A new object representing the result.
        """
        ...

    def verify_pentagon(self) -> bool:
        """Verify the associator pentagon in every admissible channel.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def verify_hexagon(self) -> bool:
        """Verify the braiding identities for the braiding and its reverse.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def r_symbol(self, a: int, b: int, c: int) -> Expr | None:
        """Compute the r symbol.

        Parameters
        ----------
        a : int
            A for this computation.
        b : int
            B for this computation.
        c : int
            C for this computation.

        Returns
        -------
        Expr | None
            The computed value, or None when no value applies.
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

class HopfAlgebra:
    """A finite-dimensional Hopf algebra with exact coefficients."""

    def __new__(cls, _unconstructible: NoReturn, /) -> HopfAlgebra: ...
    @staticmethod
    def sweedler() -> HopfAlgebra:
        """Construct the sweedler case.

        Returns
        -------
        HopfAlgebra
            A new object representing the result.
        """
        ...

    @staticmethod
    def group_algebra(product: Sequence[Sequence[int]]) -> HopfAlgebra:
        """Construct the group algebra case.

        Parameters
        ----------
        product : Sequence[Sequence[int]]
            Product for this computation.

        Returns
        -------
        HopfAlgebra
            A new object representing the result.
        """
        ...

    @property
    def dimension(self) -> int:
        """Return the stored dimension.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def verify_axioms(self) -> bool:
        """Verify axioms exactly.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def unit(self) -> dict[int, Expr]:
        """Compute the unit.

        Returns
        -------
        dict[int, Expr]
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

class UqSl2:
    """The quantized enveloping algebra of sl(2) in PBW coordinates."""

    def __init__(self, q: _Scalar) -> None:
        """Initialize the UqSl2 from the supplied data.

        Parameters
        ----------
        q : _Scalar
            Q for this computation.
        """
        ...

    def pbw_multiply(
        self, left: tuple[int, int, int], right: tuple[int, int, int]
    ) -> dict[tuple[int, int, int], Expr]:
        """Compute the pbw multiply.

        Parameters
        ----------
        left : tuple[int, int, int]
            Left for this computation.
        right : tuple[int, int, int]
            Right for this computation.

        Returns
        -------
        dict[tuple[int, int, int], Expr]
            The result of the computation in the documented representation.
        """
        ...

    def verify_hopf_axioms_on(self, monomials: Sequence[tuple[int, int, int]]) -> bool:
        """Verify hopf axioms on exactly.

        Parameters
        ----------
        monomials : Sequence[tuple[int, int, int]]
            Monomials for this computation.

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

def q_number(n: int, q: _Scalar) -> Expr:
    """Compute the q number.

    Parameters
    ----------
    n : int
        N for this computation.
    q : _Scalar
        Q for this computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

def q_serre_relations(
    family: str, rank: int, q: _Scalar
) -> list[tuple[int, int, list[tuple[int, int, Expr]]]]:
    """Compute the q serre relations.

    Parameters
    ----------
    family : str
        Simple Lie algebra series identifier.
    rank : int
        Rank in the chosen root-system family.
    q : _Scalar
        Q for this computation.

    Returns
    -------
    list[tuple[int, int, list[tuple[int, int, Expr]]]]
        The result of the computation in the documented representation.
    """
    ...

def quantum_r_matrix(q_half: _Scalar, left: int, right: int) -> list[list[Expr]]:
    """Compute the quantum r matrix.

    Parameters
    ----------
    q_half : _Scalar
        Exact square root of the deformation parameter.
    left : int
        Left for this computation.
    right : int
        Right for this computation.

    Returns
    -------
    list[list[Expr]]
        The result of the computation in the documented representation.
    """
    ...

def verify_quantum_yang_baxter(q_half: _Scalar, left: int, middle: int, right: int) -> bool:
    """Verify quantum yang baxter exactly.

    Parameters
    ----------
    q_half : _Scalar
        Exact square root of the deformation parameter.
    left : int
        Left for this computation.
    middle : int
        Middle for this computation.
    right : int
        Right for this computation.

    Returns
    -------
    bool
        Whether the stated test succeeds.
    """
    ...

def q_clebsch_gordan(
    q_half: _Scalar, left: int, right: int, channel: int, column: int
) -> dict[tuple[int, int], Expr] | None:
    """Return a coupled vector as exact coefficients in the uncoupled tensor basis.

    Parameters
    ----------
    q_half : _Scalar
        Exact square root of the deformation parameter.
    left : int
        Left for this computation.
    right : int
        Right for this computation.
    channel : int
        Channel for this computation.
    column : int
        Compute column Hermite form rather than row Hermite form.

    Returns
    -------
    dict[tuple[int, int], Expr] | None
        The computed value, or None when no value applies.
    """
    ...

class Grassmann:
    """A sparse element of an exact exterior algebra."""

    def __init__(self, value: _Scalar) -> None:
        """Initialize the Grassmann from the supplied data.

        Parameters
        ----------
        value : _Scalar
            Value for this computation.
        """
        ...

    @staticmethod
    def generator(index: int) -> Grassmann:
        """Construct the generator case.

        Parameters
        ----------
        index : int
            Index for this computation.

        Returns
        -------
        Grassmann
            A new object representing the result.
        """
        ...

    def __add__(self, other: Grassmann) -> Grassmann:
        """Compute the add.

        Parameters
        ----------
        other : Grassmann
            Other for this computation.

        Returns
        -------
        Grassmann
            A new object representing the result.
        """
        ...

    def __mul__(self, other: Grassmann) -> Grassmann:
        """Compute the mul.

        Parameters
        ----------
        other : Grassmann
            Other for this computation.

        Returns
        -------
        Grassmann
            A new object representing the result.
        """
        ...

    @property
    def body(self) -> Expr:
        """Return the stored body.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def terms(self) -> dict[int, Expr]:
        """Compute the terms.

        Returns
        -------
        dict[int, Expr]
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

class SuperMatrix:
    """A square graded matrix over Grassmann coefficients."""

    def __init__(self, even: int, entries: Sequence[Sequence[_Scalar]]) -> None:
        """Initialize the SuperMatrix from the supplied data.

        Parameters
        ----------
        even : int
            Even for this computation.
        entries : Sequence[Sequence[_Scalar]]
            Matrix or stencil entries in row order.
        """
        ...

    @staticmethod
    def from_grassmann(even: int, entries: Sequence[Sequence[Grassmann]]) -> SuperMatrix:
        """Construct the from grassmann case.

        Parameters
        ----------
        even : int
            Even for this computation.
        entries : Sequence[Sequence[Grassmann]]
            Matrix or stencil entries in row order.

        Returns
        -------
        SuperMatrix
            A new object representing the result.
        """
        ...

    @property
    def dimensions(self) -> tuple[int, int]:
        """Return the stored dimensions.

        Returns
        -------
        tuple[int, int]
            The result of the computation in the documented representation.
        """
        ...

    def entry(self, row: int, column: int) -> Grassmann | None:
        """Compute the entry.

        Parameters
        ----------
        row : int
            Row for this computation.
        column : int
            Compute column Hermite form rather than row Hermite form.

        Returns
        -------
        Grassmann | None
            The computed value, or None when no value applies.
        """
        ...

    def supertrace(self) -> Grassmann:
        """Compute the supertrace.

        Returns
        -------
        Grassmann
            The result of the computation in the documented representation.
        """
        ...

    def berezinian(self) -> Grassmann:
        """Compute the berezinian.

        Returns
        -------
        Grassmann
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

class LieSuperalgebra:
    """A matrix Lie superalgebra with a homogeneous basis."""

    def __new__(cls, _unconstructible: NoReturn, /) -> LieSuperalgebra: ...
    @staticmethod
    def gl(even: int, odd: int) -> LieSuperalgebra:
        """Construct the gl case.

        Parameters
        ----------
        even : int
            Even for this computation.
        odd : int
            Use the odd rather than even extension.

        Returns
        -------
        LieSuperalgebra
            A new object representing the result.
        """
        ...

    @staticmethod
    def osp(m: int, n: int) -> LieSuperalgebra:
        """Construct the osp case.

        Parameters
        ----------
        m : int
            M for this computation.
        n : int
            N for this computation.

        Returns
        -------
        LieSuperalgebra
            A new object representing the result.
        """
        ...

    @property
    def dimension(self) -> int:
        """Return the stored dimension.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def super_bracket(self, a: int, b: int) -> dict[int, int] | None:
        """Compute the super bracket.

        Parameters
        ----------
        a : int
            A for this computation.
        b : int
            B for this computation.

        Returns
        -------
        dict[int, int] | None
            The computed value, or None when no value applies.
        """
        ...

    def generator_matrix(self, i: int) -> SuperMatrix:
        """Compute the generator matrix.

        Parameters
        ----------
        i : int
            I for this computation.

        Returns
        -------
        SuperMatrix
            The result of the computation in the documented representation.
        """
        ...

    def enveloping(self) -> EnvelopingAlgebra:
        """Compute the enveloping.

        Returns
        -------
        EnvelopingAlgebra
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

class EnvelopingAlgebra:
    """A universal enveloping algebra with exact PBW normal ordering."""

    def __new__(cls, _unconstructible: NoReturn, /) -> EnvelopingAlgebra: ...
    @staticmethod
    def sl2() -> EnvelopingAlgebra:
        """Construct the sl2 case.

        Returns
        -------
        EnvelopingAlgebra
            A new object representing the result.
        """
        ...

    @staticmethod
    def sl3() -> EnvelopingAlgebra:
        """Construct the sl3 case.

        Returns
        -------
        EnvelopingAlgebra
            A new object representing the result.
        """
        ...

    @staticmethod
    def so3() -> EnvelopingAlgebra:
        """Construct the so3 case.

        Returns
        -------
        EnvelopingAlgebra
            A new object representing the result.
        """
        ...

    @property
    def dimension(self) -> int:
        """Return the stored dimension.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def pbw_reduce(self, word: Sequence[int]) -> list[tuple[list[int], Fraction]]:
        """Compute the pbw reduce.

        Parameters
        ----------
        word : Sequence[int]
            Word for this computation.

        Returns
        -------
        list[tuple[list[int], Fraction]]
            The result of the computation in the documented representation.
        """
        ...

    def canonical_quadratic_casimir(self) -> list[tuple[list[int], Fraction]]:
        """Compute the canonical quadratic casimir.

        Returns
        -------
        list[tuple[list[int], Fraction]]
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

class WkbExpansion:
    """A formal WKB series for a scalar second-order linear equation."""

    def __new__(cls, _unconstructible: NoReturn, /) -> WkbExpansion: ...
    @property
    def logarithmic_derivative_coefficients(self) -> list[Expr]:
        """Return the stored logarithmic derivative coefficients.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    def exponent_coefficient(self, n: int) -> Expr:
        """Compute the exponent coefficient.

        Parameters
        ----------
        n : int
            N for this computation.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def approximation(self, epsilon: _Scalar) -> Expr:
        """Compute the approximation.

        Parameters
        ----------
        epsilon : _Scalar
            Epsilon for this computation.

        Returns
        -------
        Expr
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

def wkb_expansion(
    potential: _Scalar, variable: SymbolLike, order: int, *, branch: str = "plus"
) -> WkbExpansion:
    """Construct the logarithmic-derivative expansion for a WKB branch.

    Parameters
    ----------
    potential : _Scalar
        Potential for this computation.
    variable : SymbolLike
        Independent symbol of the computation.
    order : int
        Requested inclusive truncation or maximum differentiation order.
    branch : str
        Branch for this computation.

    Returns
    -------
    WkbExpansion
        The result of the computation in the documented representation.
    """
    ...

class IntegralExpansion:
    """A saddle-point expansion with exponential rate and leading power."""

    def __new__(cls, _unconstructible: NoReturn, /) -> IntegralExpansion: ...
    @property
    def exponential_rate(self) -> Expr:
        """Return the stored exponential rate.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def prefactor(self) -> Expr:
        """Return the stored prefactor.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def leading_power(self) -> Fraction:
        """Return the stored leading power.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    @property
    def step_power(self) -> Fraction:
        """Return the stored step power.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    @property
    def coefficients(self) -> list[Expr]:
        """Return the stored coefficients.

        Returns
        -------
        list[Expr]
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

def laplace_interior(
    amplitude: _Scalar, phase: _Scalar, variable: SymbolLike, point: _Scalar, order: int
) -> IntegralExpansion:
    """Expand an integral near a nondegenerate interior Laplace maximum.

    Parameters
    ----------
    amplitude : _Scalar
        Amplitude for this computation.
    phase : _Scalar
        Phase for this computation.
    variable : SymbolLike
        Independent symbol of the computation.
    point : _Scalar
        Coordinates of the point in the declared order.
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    IntegralExpansion
        The result of the computation in the documented representation.
    """
    ...

def stationary_phase(
    amplitude: _Scalar, phase: _Scalar, variable: SymbolLike, point: _Scalar, order: int
) -> IntegralExpansion:
    """Compute the stationary-phase expansion at a nondegenerate interior saddle.

    Parameters
    ----------
    amplitude : _Scalar
        Amplitude for this computation.
    phase : _Scalar
        Phase for this computation.
    variable : SymbolLike
        Independent symbol of the computation.
    point : _Scalar
        Coordinates of the point in the declared order.
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    IntegralExpansion
        The result of the computation in the documented representation.
    """
    ...

def stirling_coefficients(order: int) -> list[Expr]:
    """Return the Stirling coefficients of Gamma after removing its leading factor.

    Parameters
    ----------
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    list[Expr]
        The result of the computation in the documented representation.
    """
    ...

def dominant_balances(
    residual: _Scalar, dependent: SymbolLike, epsilon: SymbolLike
) -> list[tuple[Fraction, Fraction, Expr]]:
    """Find the Newton-polygon balances of an algebraic perturbation.

    Parameters
    ----------
    residual : _Scalar
        Residual for this computation.
    dependent : SymbolLike
        Dependent for this computation.
    epsilon : SymbolLike
        Epsilon for this computation.

    Returns
    -------
    list[tuple[Fraction, Fraction, Expr]]
        The result of the computation in the documented representation.
    """
    ...

def borel_transform(coefficients: Sequence[_Scalar]) -> list[Fraction]:
    """Divide the coefficient of each degree by its factorial.

    Parameters
    ----------
    coefficients : Sequence[_Scalar]
        Exact coefficients in ascending order unless stated otherwise.

    Returns
    -------
    list[Fraction]
        The result of the computation in the documented representation.
    """
    ...

def borel_ray_poles(
    transform: _Scalar, variable: SymbolLike, direction: _ComplexPair
) -> list[tuple[Expr, tuple[Fraction, Fraction], int]]:
    """Find every pole of a rational Borel germ on a given ray.

    Parameters
    ----------
    transform : _Scalar
        Reduced univariate rational Borel transform.
    variable : SymbolLike
        Borel variable.
    direction : _ComplexPair
        Nonzero direction as exact real and imaginary parts.

    Returns
    -------
    list[tuple[Expr, tuple[Fraction, Fraction], int]]
        Defining polynomial, exact isolating interval, and pole order for
        each positive ray parameter. Multiply the parameter by the direction
        to obtain the corresponding complex pole.
    """
    ...

def borel_pade(
    coefficients: Sequence[_Scalar],
    variable: SymbolLike,
    numerator_degree: int,
    denominator_degree: int,
) -> Expr:
    """Compute a rational Padé approximant to the Borel transform of a formal series.

    Parameters
    ----------
    coefficients : Sequence[_Scalar]
        Exact coefficients in ascending order unless stated otherwise.
    variable : SymbolLike
        Independent symbol of the computation.
    numerator_degree : int
        Numerator degree for this computation.
    denominator_degree : int
        Denominator degree for this computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

class GevreyTransseries:
    """A truncated formal sum of exponential actions with polynomial sectors."""

    def __init__(
        self, order: int, max_action: _Scalar, sectors: Sequence[tuple[_Scalar, Sequence[_Scalar]]]
    ) -> None:
        """Initialize the GevreyTransseries from the supplied data.

        Parameters
        ----------
        order : int
            Requested inclusive truncation or maximum differentiation order.
        max_action : _Scalar
            Max action for this computation.
        sectors : Sequence[tuple[_Scalar, Sequence[_Scalar]]]
            Sectors for this computation.
        """
        ...

    def add(self, other: GevreyTransseries) -> GevreyTransseries:
        """Apply the add operation to these objects.

        Parameters
        ----------
        other : GevreyTransseries
            Other for this computation.

        Returns
        -------
        GevreyTransseries
            A new object representing the result.
        """
        ...

    def mul(self, other: GevreyTransseries) -> GevreyTransseries:
        """Apply the mul operation to these objects.

        Parameters
        ----------
        other : GevreyTransseries
            Other for this computation.

        Returns
        -------
        GevreyTransseries
            A new object representing the result.
        """
        ...

    def sectors(self) -> list[tuple[Fraction, list[Fraction]]]:
        """Compute the sectors.

        Returns
        -------
        list[tuple[Fraction, list[Fraction]]]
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

def slow_manifold_expansion(
    slow_variables: Sequence[SymbolLike],
    fast_variables: Sequence[SymbolLike],
    slow_field: Sequence[_Scalar],
    fast_field: Sequence[_Scalar],
    epsilon: SymbolLike,
    leading: Sequence[_Scalar],
    order: int,
) -> list[list[Expr]]:
    """Compute the formal invariance jet of a fast-slow critical manifold.

    Parameters
    ----------
    slow_variables : Sequence[SymbolLike]
        Slow variables for this computation.
    fast_variables : Sequence[SymbolLike]
        Fast variables for this computation.
    slow_field : Sequence[_Scalar]
        Slow field for this computation.
    fast_field : Sequence[_Scalar]
        Fast field for this computation.
    epsilon : SymbolLike
        Epsilon for this computation.
    leading : Sequence[_Scalar]
        Leading for this computation.
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    list[list[Expr]]
        The result of the computation in the documented representation.
    """
    ...

class ChebyshevSeries:
    """An exact expansion in the first-kind Chebyshev basis."""

    def __init__(self, monomial_coefficients: Sequence[_Scalar]) -> None:
        """Initialize the ChebyshevSeries from the supplied data.

        Parameters
        ----------
        monomial_coefficients : Sequence[_Scalar]
            Coefficients in ascending powers of the argument.
        """
        ...

    @property
    def coefficients(self) -> list[Fraction]:
        """Return the stored coefficients.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    def monomial_coefficients(self) -> list[Fraction]:
        """Compute the monomial coefficients.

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

def chebyshev_interpolant(expression: _Scalar, variable: SymbolLike, nodes: int) -> list[float]:
    """Return Chebyshev interpolation coefficients on [-1, 1] as binary64 values.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    variable : SymbolLike
        Independent symbol of the computation.
    nodes : int
        Nodes for this computation.

    Returns
    -------
    list[float]
        The result of the computation in the documented representation.
    """
    ...

class PadeApproximant:
    """A rational approximant with unit constant denominator."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PadeApproximant: ...
    @property
    def numerator(self) -> list[Expr]:
        """Return the stored numerator.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def denominator(self) -> list[Expr]:
        """Return the stored denominator.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    def to_expr(self, variable: SymbolLike) -> Expr:
        """Compute the to expr.

        Parameters
        ----------
        variable : SymbolLike
            Independent symbol of the computation.

        Returns
        -------
        Expr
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

def pade_approximant(
    coefficients: Sequence[_Scalar], numerator_degree: int, denominator_degree: int
) -> PadeApproximant:
    """Compute the rational Padé approximant to a truncated Taylor series.

    Parameters
    ----------
    coefficients : Sequence[_Scalar]
        Exact coefficients in ascending order unless stated otherwise.
    numerator_degree : int
        Numerator degree for this computation.
    denominator_degree : int
        Denominator degree for this computation.

    Returns
    -------
    PadeApproximant
        The result of the computation in the documented representation.
    """
    ...

class BSpline:
    """An exact univariate B-spline on its knot support."""

    def __new__(cls, _unconstructible: NoReturn, /) -> BSpline: ...
    def evaluate(self, x: _Scalar) -> Fraction | None:
        """Compute the evaluate.

        Parameters
        ----------
        x : _Scalar
            X for this computation.

        Returns
        -------
        Fraction | None
            The computed value, or None when no value applies.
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

def bspline_basis(knots: Sequence[_Scalar], degree: int, index: int) -> BSpline:
    """Compute the bspline basis.

    Parameters
    ----------
    knots : Sequence[_Scalar]
        Knots for this computation.
    degree : int
        Degree of the action, basis, polynomial, or form.
    index : int
        Index for this computation.

    Returns
    -------
    BSpline
        The result of the computation in the documented representation.
    """
    ...

class BarycentricInterpolator:
    """A polynomial interpolant evaluated in exact rational barycentric form."""

    def __init__(self, points: Sequence[tuple[_Scalar, _Scalar]]) -> None:
        """Initialize the BarycentricInterpolator from the supplied data.

        Parameters
        ----------
        points : Sequence[tuple[_Scalar, _Scalar]]
            Points for this computation.
        """
        ...

    def evaluate(self, x: _Scalar) -> Fraction:
        """Compute the evaluate.

        Parameters
        ----------
        x : _Scalar
            X for this computation.

        Returns
        -------
        Fraction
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

class RemezApproximation:
    """A numerical minimax candidate with a sampled error certificate."""

    def __new__(cls, _unconstructible: NoReturn, /) -> RemezApproximation: ...
    def evaluate(self, x: float) -> float | None:
        """Compute the evaluate.

        Parameters
        ----------
        x : float
            X for this computation.

        Returns
        -------
        float | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def max_abs_error(self) -> float:
        """Return the stored max abs error.

        Returns
        -------
        float
            The result of the computation in the documented representation.
        """
        ...

    @property
    def alternation(self) -> list[tuple[float, float]] | None:
        """Return the stored alternation.

        Returns
        -------
        list[tuple[float, float]] | None
            The computed value, or None when no value applies.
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

def remez_minimax(
    target: Callable[[float], float],
    interval: tuple[float, float],
    numerator_degree: int,
    *,
    denominator_degree: int = 0,
) -> RemezApproximation:
    """Fit a polynomial or pole-free rational function by numerical Remez exchange.

    Parameters
    ----------
    target : Callable[[float], float]
        Real function to sample on the fitting interval.
    interval : tuple[float, float]
        Endpoints in increasing order.
    numerator_degree : int
        Numerator degree for this computation.
    denominator_degree : int
        Denominator degree for this computation.

    Returns
    -------
    RemezApproximation
        The result of the computation in the documented representation.
    """
    ...

class FourierSeries:
    """Exact projections onto the trigonometric harmonics of a real period."""

    def __init__(
        self, expression: _Scalar, variable: SymbolLike, lower: _Scalar, upper: _Scalar
    ) -> None:
        """Initialize the FourierSeries from the supplied data.

        Parameters
        ----------
        expression : _Scalar
            Exact symbolic expression.
        variable : SymbolLike
            Independent symbol of the computation.
        lower : _Scalar
            Lower for this computation.
        upper : _Scalar
            Whether to use the upper boundary value.
        """
        ...

    @staticmethod
    def half_range(
        expression: _Scalar, variable: SymbolLike, length: _Scalar, *, odd: bool = False
    ) -> FourierSeries:
        """Extend a function on [0, L] evenly or oddly to a period of length 2L.

        Parameters
        ----------
        expression : _Scalar
            Exact symbolic expression.
        variable : SymbolLike
            Independent symbol of the computation.
        length : _Scalar
            Length for this computation.
        odd : bool
            Use the odd rather than even extension.

        Returns
        -------
        FourierSeries
            A new object representing the result.
        """
        ...

    def real_coefficients(self, mode: int) -> tuple[Expr, Expr]:
        """Compute the real coefficients.

        Parameters
        ----------
        mode : int
            Fourier mode index or independent mode symbol.

        Returns
        -------
        tuple[Expr, Expr]
            The result of the computation in the documented representation.
        """
        ...

    def symbolic_real_coefficients(self, mode: SymbolLike) -> tuple[Expr, Expr]:
        """Compute the symbolic real coefficients.

        Parameters
        ----------
        mode : SymbolLike
            Fourier mode index or independent mode symbol.

        Returns
        -------
        tuple[Expr, Expr]
            The result of the computation in the documented representation.
        """
        ...

    def partial_sum(self, degree: int) -> Expr:
        """Compute the partial sum.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def fejer_sum(self, degree: int) -> Expr:
        """Compute the fejer sum.

        Parameters
        ----------
        degree : int
            Degree of the action, basis, polynomial, or form.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def complex_coefficient(self, mode: int) -> Expr:
        """Compute the complex coefficient.

        Parameters
        ----------
        mode : int
            Fourier mode index or independent mode symbol.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    def parseval(self) -> tuple[Expr, Expr, Expr]:
        """Return the mean square, constant contribution, and nonconstant energy.

        Returns
        -------
        tuple[Expr, Expr, Expr]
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

def distributional_derivative(expression: _Scalar, variable: SymbolLike, order: int) -> Expr:
    """Compute the distributional derivative.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    variable : SymbolLike
        Independent symbol of the computation.
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

def principal_value_reciprocal(expression: _Scalar, variable: SymbolLike) -> Expr:
    """Compute the principal value reciprocal.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    variable : SymbolLike
        Independent symbol of the computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

def hilbert_transform(expression: _Scalar, variable: SymbolLike) -> Expr:
    """Compute the hilbert transform.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    variable : SymbolLike
        Independent symbol of the computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

def sokhotski_plemelj(expression: _Scalar, variable: SymbolLike, *, upper: bool = True) -> Expr:
    """Compute the sokhotski plemelj.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    variable : SymbolLike
        Independent symbol of the computation.
    upper : bool
        Whether to use the upper boundary value.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

def piecewise_jump_derivative(
    left: _Scalar, right: _Scalar, variable: SymbolLike, cut: _Scalar, order: int
) -> Expr:
    """Compute the delta terms produced by one piecewise jump.

    Parameters
    ----------
    left : _Scalar
        Left for this computation.
    right : _Scalar
        Right for this computation.
    variable : SymbolLike
        Independent symbol of the computation.
    cut : _Scalar
        Exact breakpoint separating the two smooth branches.
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

class Mobius:
    """A fractional-linear transformation over the Gaussian rationals."""

    def __init__(self, a: _ComplexPair, b: _ComplexPair, c: _ComplexPair, d: _ComplexPair) -> None:
        """Initialize the Mobius from the supplied data.

        Parameters
        ----------
        a : _ComplexPair
            A for this computation.
        b : _ComplexPair
            B for this computation.
        c : _ComplexPair
            C for this computation.
        d : _ComplexPair
            D for this computation.
        """
        ...

    def apply(self, z: _ComplexPair | None) -> Expr | None:
        """Compute the apply.

        Parameters
        ----------
        z : _ComplexPair | None
            Z for this computation.

        Returns
        -------
        Expr | None
            The computed value, or None when no value applies.
        """
        ...

    def compose(self, inner: Mobius) -> Mobius:
        """Apply the compose operation to these objects.

        Parameters
        ----------
        inner : Mobius
            Inner for this computation.

        Returns
        -------
        Mobius
            A new object representing the result.
        """
        ...

    def inverse(self) -> Mobius:
        """Compute the inverse.

        Returns
        -------
        Mobius
            A new object representing the result.
        """
        ...

    @property
    def kind(self) -> str:
        """Return the stored kind.

        Returns
        -------
        str
            The result of the computation in the documented representation.
        """
        ...

    def fixed_points(self) -> list[Expr | None] | None:
        """Compute the fixed points.

        Returns
        -------
        list[Expr | None] | None
            The computed value, or None when no value applies.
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

class Contour:
    """A positively oriented polygon or oriented half-plane boundary."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Contour: ...
    @staticmethod
    def rectangle(lower_left: _ComplexPair, upper_right: _ComplexPair) -> Contour:
        """Construct the rectangle case.

        Parameters
        ----------
        lower_left : _ComplexPair
            Lower left for this computation.
        upper_right : _ComplexPair
            Upper right for this computation.

        Returns
        -------
        Contour
            A new object representing the result.
        """
        ...

    @staticmethod
    def polygon(vertices: Sequence[_ComplexPair]) -> Contour:
        """Construct the polygon case.

        Parameters
        ----------
        vertices : Sequence[_ComplexPair]
            Vertices for this computation.

        Returns
        -------
        Contour
            A new object representing the result.
        """
        ...

    @staticmethod
    def left_half_plane(origin: _ComplexPair, direction: _ComplexPair) -> Contour:
        """Construct the left half plane case.

        Parameters
        ----------
        origin : _ComplexPair
            Origin for this computation.
        direction : _ComplexPair
            Direction for this computation.

        Returns
        -------
        Contour
            A new object representing the result.
        """
        ...

    def zero_count(self, polynomial: Sequence[_ComplexPair]) -> int:
        """Compute the zero count.

        Parameters
        ----------
        polynomial : Sequence[_ComplexPair]
            Polynomial for this computation.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def argument_principle(
        self, numerator: Sequence[_ComplexPair], denominator: Sequence[_ComplexPair]
    ) -> int:
        """Compute the argument principle.

        Parameters
        ----------
        numerator : Sequence[_ComplexPair]
            Numerator for this computation.
        denominator : Sequence[_ComplexPair]
            Denominator for this computation.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def rouche_count(
        self, base: Sequence[_ComplexPair], perturbation: Sequence[_ComplexPair]
    ) -> int:
        """Compute the rouche count.

        Parameters
        ----------
        base : Sequence[_ComplexPair]
            Base for this computation.
        perturbation : Sequence[_ComplexPair]
            Perturbation for this computation.

        Returns
        -------
        int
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

def schwarz_christoffel_integrand(
    variable: SymbolLike, prevertices: Sequence[tuple[_Scalar | None, _Scalar]]
) -> Expr:
    """Compute the schwarz christoffel integrand.

    Parameters
    ----------
    variable : SymbolLike
        Independent symbol of the computation.
    prevertices : Sequence[tuple[_Scalar | None, _Scalar]]
        Prevertices for this computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

def joukowski(z: _Scalar) -> Expr:
    """Compute the joukowski.

    Parameters
    ----------
    z : _Scalar
        Z for this computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...

class FenchelConjugate:
    """An extended-real conjugate represented by branches or an exact graph."""

    def __new__(cls, _unconstructible: NoReturn, /) -> FenchelConjugate: ...
    @property
    def branches(self) -> list[tuple[str, Expr]] | None:
        """Return the stored branches.

        Returns
        -------
        list[tuple[str, Expr]] | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def graph(self) -> tuple[str, str, str] | None:
        """Return the stored graph.

        Returns
        -------
        tuple[str, str, str] | None
            The computed value, or None when no value applies.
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

class Subdifferential:
    """A convex subdifferential as a point, box, region, or empty set."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Subdifferential: ...
    @property
    def kind(self) -> str:
        """Return the stored kind.

        Returns
        -------
        str
            The result of the computation in the documented representation.
        """
        ...

    @property
    def point(self) -> list[Expr] | None:
        """Return the stored point.

        Returns
        -------
        list[Expr] | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def intervals(self) -> list[tuple[Expr | None, Expr | None]] | None:
        """Return the stored intervals.

        Returns
        -------
        list[tuple[Expr | None, Expr | None]] | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def region(self) -> str | None:
        """Return the stored region.

        Returns
        -------
        str | None
            The computed value, or None when no value applies.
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

def fenchel_conjugate(
    expression: _Scalar, primal: Sequence[SymbolLike], dual: Sequence[SymbolLike]
) -> FenchelConjugate:
    """Compute the fenchel conjugate.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    primal : Sequence[SymbolLike]
        Primal for this computation.
    dual : Sequence[SymbolLike]
        Dual for this computation.

    Returns
    -------
    FenchelConjugate
        The result of the computation in the documented representation.
    """
    ...

def subdifferential(
    expression: _Scalar,
    primal: Sequence[SymbolLike],
    point: Sequence[_Scalar],
    dual: Sequence[SymbolLike],
) -> Subdifferential:
    """Compute the subdifferential.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    primal : Sequence[SymbolLike]
        Primal for this computation.
    point : Sequence[_Scalar]
        Coordinates of the point in the declared order.
    dual : Sequence[SymbolLike]
        Dual for this computation.

    Returns
    -------
    Subdifferential
        The result of the computation in the documented representation.
    """
    ...

def analyze_dcp(
    expression: _Scalar, coordinates: Sequence[SymbolLike]
) -> tuple[str, str, list[str]]:
    """Compute the analyze dcp.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    coordinates : Sequence[SymbolLike]
        Coordinates for this computation.

    Returns
    -------
    tuple[str, str, list[str]]
        The result of the computation in the documented representation.
    """
    ...

def is_convex_polynomial(expression: _Scalar, coordinates: Sequence[SymbolLike]) -> bool:
    """Test whether this object is convex polynomial.

    Parameters
    ----------
    expression : _Scalar
        Exact symbolic expression.
    coordinates : Sequence[SymbolLike]
        Coordinates for this computation.

    Returns
    -------
    bool
        Whether the stated test succeeds.
    """
    ...

class PontryaginConditions:
    """Necessary Hamiltonian and co-state conditions for optimal control."""

    def __new__(cls, _unconstructible: NoReturn, /) -> PontryaginConditions: ...
    @property
    def hamiltonian(self) -> Expr:
        """Return the stored hamiltonian.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def costate_rhs(self) -> list[Expr]:
        """Return the stored costate rhs.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def stationarity(self) -> list[Expr]:
        """Return the stored stationarity.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def terminal_costate(self) -> list[Expr | None]:
        """Return the stored terminal costate.

        Returns
        -------
        list[Expr | None]
            The computed value, or None when no value applies.
        """
        ...

    @property
    def terminal_time_residual(self) -> Expr | None:
        """Return the stored terminal time residual.

        Returns
        -------
        Expr | None
            The computed value, or None when no value applies.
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

def pontryagin_conditions(
    state: Sequence[SymbolLike],
    control: Sequence[SymbolLike],
    costate: Sequence[SymbolLike],
    time: SymbolLike,
    dynamics: Sequence[_Scalar],
    running_cost: _Scalar,
    *,
    terminal_cost: _Scalar | None = None,
    free_terminal_state: Sequence[bool] | None = None,
    free_terminal_time: bool = False,
) -> PontryaginConditions:
    """Compute the pontryagin conditions.

    Parameters
    ----------
    state : Sequence[SymbolLike]
        State for this computation.
    control : Sequence[SymbolLike]
        Control for this computation.
    costate : Sequence[SymbolLike]
        Costate for this computation.
    time : SymbolLike
        Time for this computation.
    dynamics : Sequence[_Scalar]
        Dynamics for this computation.
    running_cost : _Scalar
        Running cost for this computation.
    terminal_cost : _Scalar | None
        Terminal cost for this computation.
    free_terminal_state : Sequence[bool] | None
        Free terminal state for this computation.
    free_terminal_time : bool
        Free terminal time for this computation.

    Returns
    -------
    PontryaginConditions
        The result of the computation in the documented representation.
    """
    ...

class Polyhedron:
    """A rational polyhedron stored by points, rays, and lineality."""

    def __new__(cls, _unconstructible: NoReturn, /) -> Polyhedron: ...
    def dual_cone(self) -> Polyhedron:
        """Compute the dual cone.

        Returns
        -------
        Polyhedron
            A new object representing the result.
        """
        ...

    @staticmethod
    def from_halfspaces(
        dimension: int, inequalities: Sequence[tuple[Sequence[_Scalar], _Scalar]]
    ) -> Polyhedron:
        """Construct the from halfspaces case.

        Parameters
        ----------
        dimension : int
            Dimension for this computation.
        inequalities : Sequence[tuple[Sequence[_Scalar], _Scalar]]
            Inequalities for this computation.

        Returns
        -------
        Polyhedron
            A new object representing the result.
        """
        ...

    @staticmethod
    def from_generators(
        dimension: int,
        vertices: Sequence[Sequence[_Scalar]],
        *,
        rays: Sequence[Sequence[_Scalar]] = (),
        lineality: Sequence[Sequence[_Scalar]] = (),
        max_coefficient_bits: int | None = None,
        max_operations: int | None = None,
    ) -> Polyhedron:
        """Construct the from generators case.

        Parameters
        ----------
        dimension : int
            Dimension for this computation.
        vertices : Sequence[Sequence[_Scalar]]
            Vertices for this computation.
        rays : Sequence[Sequence[_Scalar]]
            Rays for this computation.
        lineality : Sequence[Sequence[_Scalar]]
            Lineality for this computation.

        Returns
        -------
        Polyhedron
            A new object representing the result.
        """
        ...

    @property
    def dimension(self) -> int:
        """Return the stored dimension.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def is_empty(self) -> bool:
        """Test whether this object is empty.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    def is_bounded(self) -> bool:
        """Test whether this object is bounded.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    @property
    def vertices(self) -> list[list[Fraction]]:
        """Return the stored vertices.

        Returns
        -------
        list[list[Fraction]]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def rays(self) -> list[list[Fraction]]:
        """Return the stored rays.

        Returns
        -------
        list[list[Fraction]]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def lineality(self) -> list[list[Fraction]]:
        """Return the stored lineality.

        Returns
        -------
        list[list[Fraction]]
            The result of the computation in the documented representation.
        """
        ...

    def halfspaces(self) -> list[tuple[list[Fraction], Fraction]]:
        """Compute the halfspaces.

        Returns
        -------
        list[tuple[list[Fraction], Fraction]]
            The result of the computation in the documented representation.
        """
        ...

    def face_lattice(self) -> FaceLattice:
        """Compute the face lattice.

        Returns
        -------
        FaceLattice
            The result of the computation in the documented representation.
        """
        ...

    def ehrhart(self) -> EhrhartQuasiPolynomial:
        """Compute the ehrhart.

        Returns
        -------
        EhrhartQuasiPolynomial
            The result of the computation in the documented representation.
        """
        ...

    def volume(self) -> Fraction:
        """Compute the volume.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    def lattice_point_count(self, dilation: int) -> int:
        """Compute the lattice point count.

        Parameters
        ----------
        dilation : int
            Dilation for this computation.

        Returns
        -------
        int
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

class FaceLattice:
    """The faces and immediate inclusions of a bounded polyhedron."""

    def __new__(cls, _unconstructible: NoReturn, /) -> FaceLattice: ...
    @property
    def faces(self) -> list[tuple[int | None, list[int]]]:
        """Return the stored faces.

        Returns
        -------
        list[tuple[int | None, list[int]]]
            The computed value, or None when no value applies.
        """
        ...

    @property
    def covers(self) -> list[tuple[int, int]]:
        """Return the stored covers.

        Returns
        -------
        list[tuple[int, int]]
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

class EhrhartQuasiPolynomial:
    """An exact lattice-point count as a function of dilation."""

    def __new__(cls, _unconstructible: NoReturn, /) -> EhrhartQuasiPolynomial: ...
    @property
    def period(self) -> int:
        """Return the stored period.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def evaluate(self, dilation: int) -> int:
        """Compute the evaluate.

        Parameters
        ----------
        dilation : int
            Dilation for this computation.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def relative_interior(self, dilation: int) -> int:
        """Compute the relative interior.

        Parameters
        ----------
        dilation : int
            Dilation for this computation.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    def coefficients(self, residue: int) -> list[Fraction] | None:
        """Compute the coefficients.

        Parameters
        ----------
        residue : int
            Residue for this computation.

        Returns
        -------
        list[Fraction] | None
            The computed value, or None when no value applies.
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

class MilpResult:
    """An exact mixed-integer optimization outcome."""

    def __new__(cls, _unconstructible: NoReturn, /) -> MilpResult: ...
    @property
    def status(self) -> str:
        """Return the stored status.

        Returns
        -------
        str
            The result of the computation in the documented representation.
        """
        ...

    @property
    def primal(self) -> list[Fraction] | None:
        """Return the stored primal.

        Returns
        -------
        list[Fraction] | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def objective_value(self) -> Fraction | None:
        """Return the stored objective value.

        Returns
        -------
        Fraction | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def dual_upper_bound(self) -> Fraction | None:
        """Return the stored dual upper bound.

        Returns
        -------
        Fraction | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def proof_steps(self) -> int | None:
        """Return the stored proof steps.

        Returns
        -------
        int | None
            The computed value, or None when no value applies.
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

def solve_milp(
    matrix: Sequence[Sequence[_Scalar]],
    rhs: Sequence[_Scalar],
    objective: Sequence[_Scalar],
    integer: Sequence[bool],
) -> MilpResult:
    """Maximize a linear objective subject to standard-form equalities ``A x = b`` and ``x >= 0``.

    Parameters
    ----------
    matrix : Sequence[Sequence[_Scalar]]
        Matrix rows in their original order.
    rhs : Sequence[_Scalar]
        Right-hand-side equality targets in the same order as the constraint rows.
    objective : Sequence[_Scalar]
        Linear objective coefficients in variable order.
    integer : Sequence[bool]
        One boolean per variable, true for integer variables.

    Returns
    -------
    MilpResult
        The result of the computation in the documented representation.
    """
    ...

def is_totally_unimodular(matrix: Sequence[Sequence[int]]) -> bool:
    """Test whether this object is totally unimodular.

    Parameters
    ----------
    matrix : Sequence[Sequence[int]]
        Matrix rows in their original order.

    Returns
    -------
    bool
        Whether the stated test succeeds.
    """
    ...

class MinCostFlowResult:
    """A minimum-cost maximum flow and its matching exact bounds."""

    def __new__(cls, _unconstructible: NoReturn, /) -> MinCostFlowResult: ...
    @property
    def cost(self) -> Fraction:
        """Return the stored cost.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    @property
    def value(self) -> Fraction:
        """Return the stored value.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    @property
    def cost_lower_bound(self) -> Fraction:
        """Return the stored cost lower bound.

        Returns
        -------
        Fraction
            The result of the computation in the documented representation.
        """
        ...

    @property
    def edge_flows(self) -> list[Fraction]:
        """Return the stored edge flows.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def potentials(self) -> list[Fraction]:
        """Return the stored potentials.

        Returns
        -------
        list[Fraction]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def source_side(self) -> list[bool]:
        """Return the stored source side.

        Returns
        -------
        list[bool]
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

def min_cost_flow(
    vertices: int, source: int, sink: int, edges: Sequence[tuple[int, int, _Scalar, _Scalar]]
) -> MinCostFlowResult:
    """Compute the min cost flow.

    Parameters
    ----------
    vertices : int
        Vertices for this computation.
    source : int
        Source for this computation.
    sink : int
        Sink for this computation.
    edges : Sequence[tuple[int, int, _Scalar, _Scalar]]
        Edges for this computation.

    Returns
    -------
    MinCostFlowResult
        The result of the computation in the documented representation.
    """
    ...

def kantorovich_transport(
    supply: Sequence[_Scalar], demand: Sequence[_Scalar], cost: Sequence[Sequence[_Scalar]]
) -> tuple[list[list[Fraction]], Fraction]:
    """Minimize transport cost over couplings of two exact finite marginals.

    Parameters
    ----------
    supply : Sequence[_Scalar]
        Supply for this computation.
    demand : Sequence[_Scalar]
        Demand for this computation.
    cost : Sequence[Sequence[_Scalar]]
        Cost for this computation.

    Returns
    -------
    tuple[list[list[Fraction]], Fraction]
        The result of the computation in the documented representation.
    """
    ...

class TropicalMatrix:
    """An exact min-plus or max-plus matrix."""

    def __init__(
        self, entries: Sequence[Sequence[_Scalar | None]], *, max_plus: bool = False
    ) -> None:
        """Initialize the TropicalMatrix from the supplied data.

        Parameters
        ----------
        entries : Sequence[Sequence[_Scalar | None]]
            Matrix or stencil entries in row order.
        max_plus : bool
            Use max-plus rather than min-plus arithmetic.
        """
        ...

    @property
    def entries(self) -> list[list[Fraction | None]]:
        """Return the stored entries.

        Returns
        -------
        list[list[Fraction | None]]
            The computed value, or None when no value applies.
        """
        ...

    def multiply(self, right: TropicalMatrix) -> TropicalMatrix:
        """Apply the multiply operation to these objects.

        Parameters
        ----------
        right : TropicalMatrix
            Right for this computation.

        Returns
        -------
        TropicalMatrix
            A new object representing the result.
        """
        ...

    def cycle_mean(self) -> Fraction | None:
        """Compute the cycle mean.

        Returns
        -------
        Fraction | None
            The computed value, or None when no value applies.
        """
        ...

    def eigenspaces(self) -> list[tuple[Fraction, list[list[Fraction | None]]]]:
        """Compute all finite tropical eigenvalues and generator vectors.

        Returns
        -------
        list[tuple[Fraction, list[list[Fraction | None]]]]
            Eigenvalues in extremal order and their generating eigenvectors.
            In a vector, None denotes the semiring additive identity.
        """
        ...

    def kleene_star(self) -> TropicalMatrix:
        """Compute the finite tropical path closure, including the identity.

        Returns
        -------
        TropicalMatrix
            A new object representing the result.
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

class TropicalPolynomial:
    """An envelope of affine tropical Laurent monomials."""

    def __init__(
        self,
        dimension: int,
        terms: Sequence[tuple[Sequence[int], _Scalar]],
        *,
        max_plus: bool = False,
    ) -> None:
        """Initialize the TropicalPolynomial from the supplied data.

        Parameters
        ----------
        dimension : int
            Dimension for this computation.
        terms : Sequence[tuple[Sequence[int], _Scalar]]
            Terms for this computation.
        max_plus : bool
            Use max-plus rather than min-plus arithmetic.
        """
        ...

    def evaluate(self, point: Sequence[_Scalar]) -> tuple[Fraction | None, list[int]]:
        """Compute the evaluate.

        Parameters
        ----------
        point : Sequence[_Scalar]
            Coordinates of the point in the declared order.

        Returns
        -------
        tuple[Fraction | None, list[int]]
            The computed value, or None when no value applies.
        """
        ...

    def bend_locus(
        self,
    ) -> list[
        tuple[tuple[int, int], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]
    ]:
        """Compute the bend locus.

        Returns
        -------
        list[tuple[tuple[int, int], list[list[Fraction]], list[list[Fraction]], list[list[Fraction]]]]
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

def linearize_equilibrium(
    field: Sequence[_Scalar], state: Sequence[SymbolLike], point: Sequence[_Scalar]
) -> list[list[Expr]]:
    """Verify that the point is an equilibrium and compute its Jacobian.

    Parameters
    ----------
    field : Sequence[_Scalar]
        Field for this computation.
    state : Sequence[SymbolLike]
        State for this computation.
    point : Sequence[_Scalar]
        Coordinates of the point in the declared order.

    Returns
    -------
    list[list[Expr]]
        The result of the computation in the documented representation.
    """
    ...

def classify_linearization(entries: Sequence[Sequence[_Scalar]]) -> str:
    """Compute the classify linearization.

    Parameters
    ----------
    entries : Sequence[Sequence[_Scalar]]
        Matrix or stencil entries in row order.

    Returns
    -------
    str
        The result of the computation in the documented representation.
    """
    ...

def center_manifold(
    state: Sequence[SymbolLike], field: Sequence[_Scalar], center_dimension: int, order: int
) -> CenterManifoldJet:
    """Compute the center manifold.

    Parameters
    ----------
    state : Sequence[SymbolLike]
        State for this computation.
    field : Sequence[_Scalar]
        Field for this computation.
    center_dimension : int
        Center dimension for this computation.
    order : int
        Requested inclusive truncation or maximum differentiation order.

    Returns
    -------
    CenterManifoldJet
        The result of the computation in the documented representation.
    """
    ...

def floquet_piecewise_constant(
    segments: Sequence[tuple[Sequence[Sequence[_Scalar]], _Scalar]],
) -> ExactFloquet:
    """Compute exact Floquet data over one chronological period.

    Parameters
    ----------
    segments : Sequence[tuple[Sequence[Sequence[_Scalar]], _Scalar]]
        Segments for this computation.

    Returns
    -------
    ExactFloquet
        The result of the computation in the documented representation.
    """
    ...

class CenterManifoldJet:
    """A formal local center manifold and its verified invariance jet."""

    def __new__(cls, _unconstructible: NoReturn, /) -> CenterManifoldJet: ...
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
    def graph(self) -> list[Expr]:
        """Return the stored graph.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def reduced_field(self) -> list[Expr]:
        """Return the stored reduced field.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def invariance_residual(self) -> list[Expr]:
        """Return the stored invariance residual.

        Returns
        -------
        list[Expr]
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

class ExactFloquet:
    """An exact period propagator, multipliers, and Floquet exponents."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ExactFloquet: ...
    @property
    def period(self) -> Expr:
        """Return the stored period.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def monodromy(self) -> list[list[Expr]]:
        """Return the stored monodromy.

        Returns
        -------
        list[list[Expr]]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def modes(self) -> list[tuple[Expr, Expr, int]]:
        """Return the stored modes.

        Returns
        -------
        list[tuple[Expr, Expr, int]]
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

class GreenKernel:
    """A verified Sturm-Liouville Green kernel with a unit flux jump."""

    def __new__(cls, _unconstructible: NoReturn, /) -> GreenKernel: ...
    @property
    def x_le_source(self) -> Expr:
        """Return the stored x le source.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def x_ge_source(self) -> Expr:
        """Return the stored x ge source.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def normalization(self) -> Expr:
        """Return the stored normalization.

        Returns
        -------
        Expr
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

def sturm_liouville_green(
    coordinate: SymbolLike,
    source: SymbolLike,
    interval: Sequence[_Scalar],
    p: _Scalar,
    q: _Scalar,
    basis: Sequence[_Scalar],
    *,
    neumann: tuple[bool, bool] = (False, False),
) -> GreenKernel:
    """Construct a Green kernel from two exact homogeneous solutions.

    Parameters
    ----------
    coordinate : SymbolLike
        Coordinate for this computation.
    source : SymbolLike
        Source for this computation.
    interval : Sequence[_Scalar]
        Endpoints in increasing order.
    p : _Scalar
        P for this computation.
    q : _Scalar
        Q for this computation.
    basis : Sequence[_Scalar]
        Basis for this computation.
    neumann : tuple[bool, bool]
        Whether each endpoint has Neumann rather than Dirichlet conditions.

    Returns
    -------
    GreenKernel
        The result of the computation in the documented representation.
    """
    ...

class FundamentalSolution:
    """A radial distribution solving a constant-coefficient PDE with delta source."""

    def __new__(cls, _unconstructible: NoReturn, /) -> FundamentalSolution: ...
    @property
    def dimension(self) -> int:
        """Return the stored dimension.

        Returns
        -------
        int
            The result of the computation in the documented representation.
        """
        ...

    @property
    def regular_part(self) -> tuple[str, Expr] | None:
        """Return the stored regular part.

        Returns
        -------
        tuple[str, Expr] | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def shell(self) -> Expr | None:
        """Return the stored shell.

        Returns
        -------
        Expr | None
            The computed value, or None when no value applies.
        """
        ...

    @property
    def support(self) -> str:
        """Return the stored support.

        Returns
        -------
        str
            The result of the computation in the documented representation.
        """
        ...

    def classical_residual(self) -> Expr | None:
        """Compute the classical residual.

        Returns
        -------
        Expr | None
            The computed value, or None when no value applies.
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

def laplace_fundamental_solution(dimension: int, radius: SymbolLike) -> FundamentalSolution:
    """Compute the laplace fundamental solution.

    Parameters
    ----------
    dimension : int
        Dimension for this computation.
    radius : SymbolLike
        Radius for this computation.

    Returns
    -------
    FundamentalSolution
        The result of the computation in the documented representation.
    """
    ...

def heat_fundamental_solution(
    dimension: int, radius: SymbolLike, time: SymbolLike, diffusivity: _Scalar
) -> FundamentalSolution:
    """Compute the heat fundamental solution.

    Parameters
    ----------
    dimension : int
        Dimension for this computation.
    radius : SymbolLike
        Radius for this computation.
    time : SymbolLike
        Time for this computation.
    diffusivity : _Scalar
        Diffusivity for this computation.

    Returns
    -------
    FundamentalSolution
        The result of the computation in the documented representation.
    """
    ...

class VariationalJet:
    """Independent coordinates for symmetric field derivatives."""

    def __init__(
        self,
        axes: Sequence[SymbolLike],
        fields: Sequence[SymbolLike],
        parameters: Sequence[SymbolLike] = (),
    ) -> None:
        """Initialize the VariationalJet from the supplied data.

        Parameters
        ----------
        axes : Sequence[SymbolLike]
            Distinct coordinate symbols in their intended order.
        fields : Sequence[SymbolLike]
            Fields for this computation.
        parameters : Sequence[SymbolLike]
            Parameters for this computation.
        """
        ...

    def coordinate(self, field: SymbolLike, orders: Sequence[int]) -> Expr:
        """Compute the coordinate.

        Parameters
        ----------
        field : SymbolLike
            Field for this computation.
        orders : Sequence[int]
            Orders for this computation.

        Returns
        -------
        Expr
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

class VariationalProblem:
    """An exact finite-order variational problem in jet coordinates."""

    def __init__(self, jet: VariationalJet, order: int, density: _Scalar) -> None:
        """Initialize the VariationalProblem from the supplied data.

        Parameters
        ----------
        jet : VariationalJet
            Jet for this computation.
        order : int
            Requested inclusive truncation or maximum differentiation order.
        density : _Scalar
            Density for this computation.
        """
        ...

    def euler_lagrange(self) -> list[Expr]:
        """Compute the higher-order Euler-Lagrange residuals.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    def endpoint_terms(self) -> tuple[list[list[Expr]], Expr]:
        """Return endpoint jet momenta and the coefficient of endpoint-time variation.

        Returns
        -------
        tuple[list[list[Expr]], Expr]
            The result of the computation in the documented representation.
        """
        ...

    def jacobi(self, direction: Sequence[_Scalar]) -> list[Expr]:
        """Apply the Jacobi operator to a field variation.

        Parameters
        ----------
        direction : Sequence[_Scalar]
            Direction for this computation.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    def isoperimetric_euler_lagrange(
        self, constraints: Sequence[tuple[SymbolLike, _Scalar]]
    ) -> list[Expr]:
        """Compute the isoperimetric euler lagrange.

        Parameters
        ----------
        constraints : Sequence[tuple[SymbolLike, _Scalar]]
            Constraints for this computation.

        Returns
        -------
        list[Expr]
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

class PhaseSpace:
    """Distinct paired position and frequency coordinates."""

    def __init__(self, pairs: Sequence[tuple[SymbolLike, SymbolLike]]) -> None:
        """Initialize the PhaseSpace from the supplied data.

        Parameters
        ----------
        pairs : Sequence[tuple[SymbolLike, SymbolLike]]
            Pairs of zero-based indices or paired coordinate symbols.
        """
        ...

    def compose(self, left: _Scalar, right: _Scalar, order: int, *, weyl: bool = False) -> Expr:
        """Apply the compose operation to these objects.

        Parameters
        ----------
        left : _Scalar
            Left for this computation.
        right : _Scalar
            Right for this computation.
        order : int
            Requested inclusive truncation or maximum differentiation order.
        weyl : bool
            Use Weyl rather than Kohn-Nirenberg quantization.

        Returns
        -------
        Expr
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

class ClassicalSymbol:
    """A formal sum of symbol components graded by frequency degree."""

    def __init__(self, phase: PhaseSpace, expression: _Scalar) -> None:
        """Initialize the ClassicalSymbol from the supplied data.

        Parameters
        ----------
        phase : PhaseSpace
            Phase for this computation.
        expression : _Scalar
            Exact symbolic expression.
        """
        ...

    def as_expr(self) -> Expr:
        """Compute the as expr.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def principal_symbol(self) -> tuple[int, Expr] | None:
        """Return the stored principal symbol.

        Returns
        -------
        tuple[int, Expr] | None
            The computed value, or None when no value applies.
        """
        ...

    def left_parametrix(self, order: int, *, weyl: bool = False) -> ClassicalSymbol:
        """Construct an elliptic formal left inverse away from the zero section.

        Parameters
        ----------
        order : int
            Requested inclusive truncation or maximum differentiation order.
        weyl : bool
            Use Weyl rather than Kohn-Nirenberg quantization.

        Returns
        -------
        ClassicalSymbol
            A new object representing the result.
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

class FredholmKernel:
    """A finite-rank Fredholm kernel with its exact moment matrix."""

    def __init__(
        self,
        x: SymbolLike,
        t: SymbolLike,
        bounds: tuple[_Scalar, _Scalar],
        factors: Sequence[tuple[_Scalar, _Scalar]],
    ) -> None:
        """Initialize the FredholmKernel from the supplied data.

        Parameters
        ----------
        x : SymbolLike
            X for this computation.
        t : SymbolLike
            T for this computation.
        bounds : tuple[_Scalar, _Scalar]
            Bounds for this computation.
        factors : Sequence[tuple[_Scalar, _Scalar]]
            Factors for this computation.
        """
        ...

    def solve(self, forcing: _Scalar, coupling: _Scalar) -> FredholmSolution:
        """Compute the solve.

        Parameters
        ----------
        forcing : _Scalar
            Forcing for this computation.
        coupling : _Scalar
            Kernel coupling; omission selects the first-kind equation.

        Returns
        -------
        FredholmSolution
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

class FredholmSolution:
    """A particular solution with nullspace and compatibility data."""

    def __new__(cls, _unconstructible: NoReturn, /) -> FredholmSolution: ...
    @property
    def is_unique(self) -> bool:
        """Return the stored is unique.

        Returns
        -------
        bool
            Whether the stated test succeeds.
        """
        ...

    @property
    def particular(self) -> Expr:
        """Return the stored particular.

        Returns
        -------
        Expr
            The result of the computation in the documented representation.
        """
        ...

    @property
    def homogeneous_basis(self) -> list[Expr]:
        """Return the stored homogeneous basis.

        Returns
        -------
        list[Expr]
            The result of the computation in the documented representation.
        """
        ...

    @property
    def compatibility(self) -> list[Expr]:
        """Return the stored compatibility.

        Returns
        -------
        list[Expr]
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

class VolterraConvolution:
    """A difference kernel represented by its exact Laplace image."""

    def __init__(self, time: SymbolLike, frequency: SymbolLike, kernel: _Scalar) -> None:
        """Initialize the VolterraConvolution from the supplied data.

        Parameters
        ----------
        time : SymbolLike
            Time for this computation.
        frequency : SymbolLike
            Frequency for this computation.
        kernel : _Scalar
            Kernel for this computation.
        """
        ...

    def solve_laplace(self, forcing: _Scalar, coupling: _Scalar | None = None) -> Expr:
        """Compute the solve laplace.

        Parameters
        ----------
        forcing : _Scalar
            Forcing for this computation.
        coupling : _Scalar | None
            Kernel coupling; omission selects the first-kind equation.

        Returns
        -------
        Expr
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

def volterra_neumann_resolvent(
    kernel: _Scalar, x: SymbolLike, t: SymbolLike, coupling: _Scalar, terms: int
) -> Expr:
    """Compute the volterra neumann resolvent.

    Parameters
    ----------
    kernel : _Scalar
        Kernel for this computation.
    x : SymbolLike
        X for this computation.
    t : SymbolLike
        T for this computation.
    coupling : _Scalar
        Kernel coupling; omission selects the first-kind equation.
    terms : int
        Terms for this computation.

    Returns
    -------
    Expr
        The result of the computation in the documented representation.
    """
    ...


class RealBall:
    """An exact closed interval with outward rounding for arithmetic."""
    def __init__(self, midpoint: _Scalar, radius: _Scalar | None = None, *, precision: int = 128) -> None: ...
    @staticmethod
    def from_bounds(lower: _Scalar, upper: _Scalar, *, precision: int = 128) -> RealBall: ...
    @property
    def midpoint(self) -> Fraction: ...
    @property
    def radius(self) -> Fraction: ...
    @property
    def lower(self) -> Fraction: ...
    @property
    def upper(self) -> Fraction: ...
    @property
    def width(self) -> Fraction: ...
    @property
    def precision(self) -> int: ...
    def contains(self, value: _Scalar) -> bool: ...
    def __contains__(self, value: _Scalar) -> bool: ...
    def encloses(self, other: RealBall) -> bool: ...
    def overlaps(self, other: RealBall) -> bool: ...
    def hull(self, other: RealBall) -> RealBall: ...
    def intersect(self, other: RealBall) -> RealBall | None: ...
    def rounded(self, precision: int) -> RealBall: ...
    def sqrt(self) -> RealBall: ...
    def exp(self) -> RealBall: ...
    def ln(self) -> RealBall: ...
    def atan(self) -> RealBall: ...
    def sinh(self) -> RealBall: ...
    def cosh(self) -> RealBall: ...
    def zeta(self) -> RealBall: ...
    def sin(self) -> RealBall: ...
    def cos(self) -> RealBall: ...
    def tan(self) -> RealBall: ...
    def asin(self) -> RealBall: ...
    def acos(self) -> RealBall: ...
    def tanh(self) -> RealBall: ...
    def polylog(self, order: int) -> RealBall: ...
    def gamma(self) -> RealBall: ...
    def ln_gamma(self) -> RealBall: ...
    def elliptic_k(self) -> RealBall: ...
    def elliptic_e(self) -> RealBall: ...
    def bessel_j(self, order: RealBall) -> RealBall: ...
    def erf(self) -> RealBall: ...
    def erfc(self) -> RealBall: ...
    def erfi(self) -> RealBall: ...
    def __add__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __radd__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __sub__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __rsub__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __mul__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __rmul__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __truediv__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __rtruediv__(self, other: RealBall | int | Fraction) -> RealBall: ...
    def __pow__(self, exponent: int, modulo: None = None) -> RealBall: ...
    def __neg__(self) -> RealBall: ...
    def __abs__(self) -> RealBall: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...

class ComplexBall:
    """A closed complex rectangle with exact real and imaginary projections."""
    def __init__(self, real: RealBall, imaginary: RealBall | None = None) -> None: ...
    @staticmethod
    def from_exact(real: _Scalar, imaginary: _Scalar | None = None, *, precision: int = 128) -> ComplexBall: ...
    @property
    def real(self) -> RealBall: ...
    @property
    def imaginary(self) -> RealBall: ...
    @property
    def precision(self) -> int: ...
    @property
    def midpoint(self) -> tuple[Fraction, Fraction]: ...
    def contains(self, real: _Scalar, imaginary: _Scalar | None = None) -> bool: ...
    def encloses(self, other: ComplexBall) -> bool: ...
    def overlaps(self, other: ComplexBall) -> bool: ...
    def hull(self, other: ComplexBall) -> ComplexBall: ...
    def intersect(self, other: ComplexBall) -> ComplexBall | None: ...
    def rounded(self, precision: int) -> ComplexBall: ...
    def conjugate(self) -> ComplexBall: ...
    def sqrt(self) -> ComplexBall: ...
    def norm_squared(self) -> RealBall: ...
    def zeta(self) -> ComplexBall: ...
    def exp(self) -> ComplexBall: ...
    def ln(self) -> ComplexBall: ...
    def sin(self) -> ComplexBall: ...
    def cos(self) -> ComplexBall: ...
    def tan(self) -> ComplexBall: ...
    def sinh(self) -> ComplexBall: ...
    def cosh(self) -> ComplexBall: ...
    def tanh(self) -> ComplexBall: ...
    def atan(self) -> ComplexBall: ...
    def polylog(self, order: int) -> ComplexBall: ...
    def gamma(self) -> ComplexBall: ...
    def ln_gamma(self) -> ComplexBall: ...
    def elliptic_k(self) -> ComplexBall: ...
    def elliptic_e(self) -> ComplexBall: ...
    def bessel_j(self, order: ComplexBall) -> ComplexBall: ...
    def erf(self) -> ComplexBall: ...
    def erfc(self) -> ComplexBall: ...
    def erfi(self) -> ComplexBall: ...
    def __add__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __radd__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __sub__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __rsub__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __mul__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __rmul__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __truediv__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __rtruediv__(self, other: ComplexBall | RealBall | int | Fraction) -> ComplexBall: ...
    def __pow__(self, exponent: int, modulo: None = None) -> ComplexBall: ...
    def __neg__(self) -> ComplexBall: ...
    def __abs__(self) -> RealBall: ...
    def _repr_latex_(self) -> str: ...
    def _repr_html_(self) -> str: ...

def evaluate_ball(
    expression: _Scalar | Polynomial,
    bindings: dict[SymbolLike, RealBall] | None = None,
    *,
    precision: int = 128,
) -> RealBall: ...
def evaluate_complex_ball(
    expression: _Scalar,
    bindings: dict[SymbolLike, ComplexBall | RealBall] | None = None,
    *,
    precision: int = 128,
) -> ComplexBall: ...
def interval_newton_step(region: RealBall, value_at_center: RealBall, derivative: RealBall) -> RealBall: ...

class RadiiPolynomialCertificate:
    """Exact bounds establishing a strict radii-polynomial inequality."""
    @property
    def radius(self) -> Fraction: ...
    @property
    def displacement_upper(self) -> Fraction: ...
    @property
    def contraction_upper(self) -> Fraction: ...
    @property
    def polynomial_at_radius(self) -> RealBall: ...
    def _repr_html_(self) -> str: ...

class FiniteRootCertificate:
    """Proof that a real polynomial system has a unique zero in the specified box."""
    @property
    def center(self) -> list[Fraction]: ...
    @property
    def proof(self) -> RadiiPolynomialCertificate: ...
    def enclosures(self, *, precision: int = 128) -> list[RealBall]: ...
    def _repr_html_(self) -> str: ...

class ChebyshevIvpCertificate:
    """A certified analytic solution near a supplied Chebyshev approximation."""
    @property
    def candidate(self) -> list[Fraction]: ...
    @property
    def time_span(self) -> tuple[Fraction, Fraction]: ...
    @property
    def weight(self) -> RealBall: ...
    @property
    def proof(self) -> RadiiPolynomialCertificate: ...
    def evaluate(self, time: _Scalar, *, precision: int = 128) -> RealBall: ...
    def tail_upper_from(self, first_mode: int) -> Fraction: ...
    def _repr_html_(self) -> str: ...

def certify_radii_polynomial(
    y0: RealBall,
    z0: RealBall,
    z1: RealBall,
    radius: _Scalar,
    *,
    z2: Sequence[RealBall] | None = None,
) -> RadiiPolynomialCertificate: ...
def certify_finite_fixed_point(
    equations: Sequence[_Scalar],
    variables: Sequence[SymbolLike],
    center: Sequence[_Scalar],
    radius: _Scalar,
    *,
    precision: int = 128,
) -> FiniteRootCertificate: ...
def certify_polynomial_ivp(
    rhs: Sequence[Sequence[_Scalar]],
    initial: _Scalar,
    time_span: tuple[_Scalar, _Scalar],
    candidate: Sequence[_Scalar],
    radius: _Scalar,
    *,
    weight: RealBall,
) -> ChebyshevIvpCertificate: ...

class NonElementaryCertificate:
    """An exact residue or differential-equation obstruction to elementary integration."""
    @property
    def reason(self) -> Literal["nonconstant_residues", "hyperexponential_rde", "primitive_polynomial"]: ...
    @property
    def generator(self) -> str: ...
    @property
    def variable(self) -> str: ...
    @property
    def integrand(self) -> Expr: ...
    def verify(self) -> bool: ...
    def _repr_html_(self) -> str: ...

class RischResult:
    """An elementary or special-function antiderivative, replayable obstruction, or unsupported case."""
    @property
    def status(self) -> Literal["elementary", "special", "non_elementary", "unsupported"]: ...
    @property
    def antiderivative(self) -> Expr | None: ...
    @property
    def certificate(self) -> NonElementaryCertificate | None: ...
    @property
    def unsupported_reason(self) -> str | None: ...
    def _repr_html_(self) -> str: ...

def risch(
    expr: _Scalar,
    var: SymbolLike,
    *,
    special: bool = False,
    max_extensions: int | None = None,
    max_degree: int | None = None,
    max_rde_degree: int | None = None,
) -> RischResult:
    """Decide elementary integrability, optionally trying special-function primitives.

    The default search returns an elementary primitive, a non-elementarity
    certificate, or an unsupported result. With ``special=True``, a special
    primitive can replace a negative or inconclusive decision. Both modes
    respect explicit limits; exhausting a limit is not a proof.
    """


def polyhedral_homotopy(equations: Iterable[_Scalar], variables: Iterable[SymbolLike], *, max_paths: int | None = None, precision_bits: int | None = None) -> list[CertifiedRoot]: ...
class CertifiedRoot:
    @property
    def coordinates(self) -> list[ComplexBall]: ...
    def disjoint(self, other: CertifiedRoot) -> bool: ...
    def _repr_html_(self) -> str: ...
class PolynomialForm:
    def __init__(self, degree: int, terms: Sequence[tuple[Sequence[int], _Scalar]]) -> None: ...
    @property
    def degree(self) -> int: ...
    @property
    def terms(self) -> list[tuple[list[int], Expr]]: ...
    def _repr_latex_(self) -> str: ...
class ExteriorDifferentialSystem:
    def __init__(self, coordinates: Iterable[SymbolLike], generators: Sequence[PolynomialForm]) -> None: ...
    @staticmethod
    def cauchy_riemann() -> ExteriorDifferentialSystem: ...
    @staticmethod
    def heat() -> ExteriorDifferentialSystem: ...
    @staticmethod
    def wave() -> ExteriorDifferentialSystem: ...
    @staticmethod
    def frobenius() -> ExteriorDifferentialSystem: ...
    @property
    def coordinates(self) -> list[Expr]: ...
    @property
    def generators(self) -> list[PolynomialForm]: ...
    def polar_space(self, point: Iterable[_Scalar], flag: Iterable[Iterable[_Scalar]], *, max_work: int | None = None) -> PolarSpace: ...
    def cartan_test(self, point: Iterable[_Scalar], flag: Iterable[Iterable[_Scalar]], independence: Sequence[int], *, max_work: int | None = None) -> CartanReport: ...
    def _repr_html_(self) -> str: ...
class PolarSpace:
    @property
    def codimension(self) -> int: ...
    @property
    def basis(self) -> list[list[Fraction]]: ...
    def _repr_html_(self) -> str: ...
class CartanReport:
    @property
    def codimension(self) -> int | None: ...
    @property
    def polar_codimensions(self) -> list[int]: ...
    @property
    def characters(self) -> list[int]: ...
    @property
    def cartan_bound(self) -> int: ...
    @property
    def verdict(self) -> Literal['ordinary', 'deficient', 'unsupported_nonlinear_integral_locus', 'unsupported_integral_locus_rank']: ...
    def _repr_html_(self) -> str: ...
class DifferentialRing:
    def __init__(self, axes: Iterable[SymbolLike], fields: Iterable[SymbolLike], *, ranking: Literal['orderly', 'elimination'] = 'orderly') -> None: ...
    def coordinate(self, field: SymbolLike, orders: Sequence[int]) -> Expr: ...
    def _repr_html_(self) -> str: ...
class CharacteristicSet:
    @property
    def equations(self) -> list[Expr]: ...
    @property
    def is_unit(self) -> bool: ...
    @property
    def non_degeneracy_conditions(self) -> list[Expr]: ...
    def reduce(self, expression: _Scalar, *, max_steps: int | None = None, max_order: int | None = None) -> Expr: ...
    def _repr_html_(self) -> str: ...
class DifferentialComponent:
    @property
    def chain(self) -> CharacteristicSet: ...
    @property
    def inequations(self) -> list[Expr]: ...
    def _repr_html_(self) -> str: ...
def characteristic_set(ring: DifferentialRing, equations: Iterable[_Scalar], *, max_steps: int | None = None, max_order: int | None = None) -> CharacteristicSet: ...
def decompose(ring: DifferentialRing, equations: Iterable[_Scalar], inequations: Iterable[_Scalar] | None = None, *, max_steps: int | None = None, max_order: int | None = None) -> list[DifferentialComponent]: ...


class ThomasDecomposition:
    """Disjoint Janet systems with specialization tree rooted at node zero."""

    def __new__(cls, _unconstructible: NoReturn, /) -> ThomasDecomposition: ...
    @property
    def components(self) -> list[DifferentialComponent]: ...
    @property
    def nodes(self) -> list[tuple[Literal["split"], Expr, int, int] | tuple[Literal["component"], int] | tuple[Literal["inconsistent"], list[Expr]]]: ...
    def _repr_html_(self) -> str: ...

class RosenfeldGroebner:
    """Regular components with cached saturated bases."""

    def __new__(cls, _unconstructible: NoReturn, /) -> RosenfeldGroebner: ...
    @property
    def components(self) -> list[DifferentialComponent]: ...
    def contains(self, expression: _Scalar, *, max_steps: int | None = None, max_order: int | None = None) -> bool: ...
    def normal_forms(self, expression: _Scalar, *, max_steps: int | None = None, max_order: int | None = None) -> list[Expr]: ...
    def _repr_html_(self) -> str: ...

def rifsimp(ring: DifferentialRing, equations: Iterable[_Scalar], inequations: Iterable[_Scalar] | None = None, *, max_steps: int | None = None, max_order: int | None = None) -> ThomasDecomposition: ...
def rosenfeld_groebner(ring: DifferentialRing, equations: Iterable[_Scalar], inequations: Iterable[_Scalar] | None = None, *, max_steps: int | None = None, max_order: int | None = None) -> RosenfeldGroebner: ...

class MoserReduction:
    """Certified gauge Y = T Z and reduced system dZ/dx = B Z."""

    def __new__(cls, _unconstructible: NoReturn, /) -> MoserReduction: ...
    @property
    def gauge(self) -> list[list[Expr]]: ...
    @property
    def reduced(self) -> list[list[Expr]]: ...
    @property
    def initial_rank(self) -> int: ...
    @property
    def poincare_rank(self) -> int: ...
    @property
    def initial_leading_rank(self) -> int: ...
    @property
    def leading_rank(self) -> int: ...
    @property
    def steps(self) -> int: ...
    @property
    def initial_measure(self) -> Fraction: ...
    @property
    def measure(self) -> Fraction: ...
    def verify(self, matrix: Sequence[Sequence[_Scalar]], variable: SymbolLike) -> bool: ...
    def _repr_html_(self) -> str: ...

def moser_reduce(matrix: Sequence[Sequence[_Scalar]], variable: SymbolLike, point: _Scalar | None = None) -> MoserReduction: ...
def super_reduce(matrix: Sequence[Sequence[_Scalar]], variable: SymbolLike, point: _Scalar | None = None) -> MoserReduction: ...

class HopfRootedTree:
    def __init__(self, children: Sequence[HopfRootedTree] = ()) -> None: ...
    @staticmethod
    def through_order(max_order: int) -> list[HopfRootedTree]: ...
    @property
    def order(self) -> int: ...
    @property
    def children(self) -> list[HopfRootedTree]: ...
    @property
    def tree_factorial(self) -> int: ...
    @property
    def symmetry_factor(self) -> int: ...
    def _repr_latex_(self) -> str: ...
    def _repr_svg_(self) -> str: ...

class RungeKuttaTableau:
    def __init__(self, a: Sequence[Sequence[_Scalar]], b: Sequence[_Scalar], c: Sequence[_Scalar] | None = None) -> None: ...
    def b_series(self, max_order: int) -> BSeries: ...
    def symplectic_conditions(self) -> dict[tuple[int, int], Expr]: ...
    def _repr_latex_(self) -> str: ...

class BSeries:
    @staticmethod
    def from_coefficients(max_order: int, coefficients: dict[HopfRootedTree, _Scalar]) -> BSeries: ...
    @staticmethod
    def identity(max_order: int) -> BSeries: ...
    @staticmethod
    def exact_flow(max_order: int) -> BSeries: ...
    @property
    def max_order(self) -> int: ...
    def coefficient(self, tree: HopfRootedTree) -> Expr | None: ...
    def terms(self) -> dict[HopfRootedTree, Expr]: ...
    def compose(self, inner: BSeries) -> BSeries: ...
    def inverse(self) -> BSeries: ...
    def order_conditions(self) -> dict[HopfRootedTree, Expr]: ...
    def modified_equation(self) -> dict[HopfRootedTree, Expr]: ...
    def symplectic_conditions(self) -> dict[tuple[HopfRootedTree, HopfRootedTree], Expr]: ...
    def reversibility_conditions(self) -> dict[HopfRootedTree, Expr]: ...
    def _repr_latex_(self) -> str: ...

class DecoratedTree:
    def __init__(self, label: str, branches: Sequence[tuple[str, DecoratedTree]] = ()) -> None: ...
    @property
    def label(self) -> str: ...
    @property
    def order(self) -> int: ...
    @property
    def branches(self) -> list[tuple[str, DecoratedTree]]: ...
    def _repr_html_(self) -> str: ...
    def _repr_svg_(self) -> str: ...

class BirkhoffDecomposition:
    @property
    def preparation(self) -> dict[int, Fraction]: ...
    @property
    def counterterm(self) -> dict[int, Fraction]: ...
    @property
    def renormalized(self) -> dict[int, Fraction]: ...
    def _repr_html_(self) -> str: ...

def shuffle_product(left: Sequence[int], right: Sequence[int], *, alphabet_size: int) -> dict[tuple[int, ...], Fraction]: ...
def birkhoff_decompose(tree: DecoratedTree, bare: dict[DecoratedTree, dict[int, _Scalar]]) -> BirkhoffDecomposition: ...


_OreAction = (
    tuple[Literal["differential", "shift", "euler"], SymbolLike]
    | tuple[Literal["q_shift"], SymbolLike, _Scalar]
)
_OreOrder = Literal["top", "pot"] | Sequence[int]

class OreAlgebra:
    """An Ore operator algebra over rational functions with exact algebraic constants."""
    def __init__(self, variables: Sequence[SymbolLike], actions: Sequence[_OreAction], *, order: _OreOrder = "top") -> None: ...
    def generator(self, index: int) -> OrePolynomial: ...
    def scalar(self, coefficient: _Scalar) -> OrePolynomial: ...
    def polynomial(self, terms: Sequence[tuple[Sequence[int], _Scalar]]) -> OrePolynomial: ...
    def groebner_basis(self, generators: Sequence[OrePolynomial]) -> OreGroebnerBasis: ...
    def _repr_latex_(self) -> str: ...

class OrePolynomial:
    @property
    def terms(self) -> list[tuple[list[int], Expr]]: ...
    @property
    def is_zero(self) -> bool: ...
    def apply(self, expression: _Scalar) -> Expr: ...
    def __add__(self, other: OrePolynomial) -> OrePolynomial: ...
    def __sub__(self, other: OrePolynomial) -> OrePolynomial: ...
    def __mul__(self, other: OrePolynomial) -> OrePolynomial: ...
    def _repr_latex_(self) -> str: ...

class OreGroebnerBasis:
    @property
    def polynomials(self) -> list[OrePolynomial]: ...
    def normal_form(self, operator: OrePolynomial) -> OrePolynomial: ...
    def dimension(self) -> int | None: ...
    def rank(self) -> int | None: ...
    def standard_monomials(self) -> list[list[int]] | None: ...
    def creative_telescoping(
        self,
        eliminate: Sequence[int | tuple[int, _Scalar]],
        *,
        max_order: int | None = None,
        max_numerator_degree: int | None = None,
    ) -> OreTelescoper | None: ...
    def _repr_latex_(self) -> str: ...

class OreTelescoper:
    @property
    def operator(self) -> OrePolynomial: ...
    @property
    def delta_parts(self) -> list[tuple[int, OrePolynomial]]: ...
    def verify(self, basis: OreGroebnerBasis) -> bool: ...
    def _repr_html_(self) -> str: ...


_SymmetricBasis = Literal["monomial", "power_sum", "elementary", "complete", "schur"]
_IndexedInput = Sequence[tuple[Sequence[int], _Scalar]]
_IndexedExpansion = list[tuple[list[int], Fraction]]
_CompositionCoproduct = list[tuple[list[int], list[int], Fraction]]

class SymmetricFunction:
    """An exact homogeneous symmetric function in a named basis."""
    def __init__(self, basis: _SymmetricBasis, partition: Sequence[int]) -> None: ...
    @staticmethod
    def from_terms(basis: _SymmetricBasis, terms: _IndexedInput) -> SymmetricFunction: ...
    @property
    def basis(self) -> _SymmetricBasis: ...
    @property
    def degree(self) -> int: ...
    @property
    def terms(self) -> _IndexedExpansion: ...
    def coefficient(self, partition: Sequence[int]) -> Fraction: ...
    def convert(self, basis: _SymmetricBasis) -> SymmetricFunction: ...
    def multiply(self, other: SymmetricFunction) -> SymmetricFunction: ...
    def hall_pairing(self, other: SymmetricFunction) -> Fraction: ...
    def omega(self) -> SymmetricFunction: ...
    def adams(self, order: int) -> SymmetricFunction: ...
    def plethysm(self, inner: SymmetricFunction) -> SymmetricFunction: ...
    def _repr_latex_(self) -> str: ...

class MacdonaldPolynomial:
    """A symmetric polynomial with exact rational-function coefficients in q and t."""
    @property
    def terms(self) -> list[tuple[list[int], Expr]]: ...
    def coefficient(self, partition: Sequence[int]) -> Expr | None: ...
    def evaluate(self, q: _Scalar, t: _Scalar) -> SymmetricFunction: ...
    def _repr_latex_(self) -> str: ...

def littlewood_richardson(left: Sequence[int], right: Sequence[int], outer: Sequence[int]) -> int: ...
def skew_schur(outer: Sequence[int], inner: Sequence[int]) -> SymmetricFunction: ...
def macdonald_p(partition: Sequence[int]) -> MacdonaldPolynomial: ...
def hall_littlewood_p(partition: Sequence[int]) -> MacdonaldPolynomial: ...

class QSym:
    """A quasisymmetric function in the monomial or fundamental basis."""
    def __init__(self, composition: Sequence[int]) -> None: ...
    @staticmethod
    def from_terms(terms: _IndexedInput, *, basis: Literal["monomial", "fundamental"] = "monomial") -> QSym: ...
    @property
    def terms(self) -> _IndexedExpansion: ...
    def fundamental_terms(self) -> _IndexedExpansion: ...
    def multiply(self, other: QSym) -> QSym: ...
    def coproduct(self) -> _CompositionCoproduct: ...
    def antipode(self) -> QSym: ...
    def pair(self, other: NSym) -> Fraction: ...
    def _repr_latex_(self) -> str: ...

class NSym:
    """A noncommutative symmetric function in the complete basis."""
    def __init__(self, composition: Sequence[int]) -> None: ...
    @staticmethod
    def from_terms(terms: _IndexedInput) -> NSym: ...
    @property
    def terms(self) -> _IndexedExpansion: ...
    def multiply(self, other: NSym) -> NSym: ...
    def coproduct(self) -> _CompositionCoproduct: ...
    def antipode(self) -> NSym: ...
    def _repr_latex_(self) -> str: ...

class CoxeterGroup:
    """A Coxeter group with exact length and Bruhat-order operations."""
    def __init__(self, matrix: Sequence[Sequence[int]], *, max_elements: int | None = None) -> None: ...
    @staticmethod
    def from_cartan(matrix: Sequence[Sequence[int]], *, max_elements: int | None = None) -> CoxeterGroup: ...
    @staticmethod
    def of_type(family: str, rank: int | None = None, *, max_elements: int | None = None) -> CoxeterGroup: ...
    @property
    def matrix(self) -> list[list[int]]: ...
    @property
    def rank(self) -> int: ...
    @property
    def is_finite(self) -> bool: ...
    def identity(self) -> CoxeterElement: ...
    def generator(self, index: int) -> CoxeterElement: ...
    def element(self, word: Sequence[int]) -> CoxeterElement: ...
    def multiply(self, left: CoxeterElement, right: CoxeterElement) -> CoxeterElement: ...
    def inverse(self, element: CoxeterElement) -> CoxeterElement: ...
    def right_multiply(self, element: CoxeterElement, index: int) -> CoxeterElement: ...
    def root_sign(self, element: CoxeterElement, index: int) -> int: ...
    def left_descents(self, element: CoxeterElement) -> list[int]: ...
    def right_descents(self, element: CoxeterElement) -> list[int]: ...
    def bruhat_leq(self, lower: CoxeterElement, upper: CoxeterElement) -> bool: ...
    def bruhat_interval(self, lower: CoxeterElement, upper: CoxeterElement) -> list[CoxeterElement]: ...
    def elements(self) -> list[CoxeterElement]: ...
    def elements_up_to_length(self, maximum: int) -> list[CoxeterElement]: ...
    def poincare_polynomial(self) -> Expr: ...
    def poincare_truncation(self, maximum: int) -> Expr: ...
    def _repr_latex_(self) -> str: ...

class CoxeterElement:
    @property
    def reduced_word(self) -> list[int]: ...
    @property
    def length(self) -> int: ...
    def _repr_latex_(self) -> str: ...

class HeckeAlgebra:
    """An equal-parameter Hecke algebra over the integral Laurent ring."""
    def __init__(self, group: CoxeterGroup) -> None: ...
    def zero(self) -> HeckeElement: ...
    def one(self) -> HeckeElement: ...
    def basis(self, element: CoxeterElement) -> HeckeElement: ...
    def element(self, terms: Sequence[tuple[CoxeterElement, Sequence[tuple[int, int]]]]) -> HeckeElement: ...
    def multiply(self, left: HeckeElement, right: HeckeElement) -> HeckeElement: ...
    def bar(self, element: HeckeElement) -> HeckeElement: ...
    def r_polynomial(self, lower: CoxeterElement, upper: CoxeterElement) -> Expr: ...
    def canonical_basis(self, element: CoxeterElement) -> HeckeElement: ...
    def kazhdan_lusztig_polynomial(self, lower: CoxeterElement, upper: CoxeterElement) -> Expr: ...
    def _repr_latex_(self) -> str: ...

class HeckeElement:
    @property
    def terms(self) -> list[tuple[CoxeterElement, list[tuple[int, int]]]]: ...
    def coefficient(self, element: CoxeterElement) -> list[tuple[int, int]]: ...
    def _repr_latex_(self) -> str: ...

class ExchangeMatrix:
    """A skew-symmetrizable integer exchange matrix."""
    def __init__(self, rows: Sequence[Sequence[int]]) -> None: ...
    @staticmethod
    def type_a(rank: int) -> ExchangeMatrix: ...
    @property
    def rank(self) -> int: ...
    @property
    def rows(self) -> list[list[int]]: ...
    def mutate(self, direction: int) -> ExchangeMatrix: ...
    def _repr_latex_(self) -> str: ...

class ClusterSeed:
    """A cluster seed with optional principal coefficients."""
    def __init__(self, exchange_matrix: ExchangeMatrix, *, principal: bool = False) -> None: ...
    @property
    def rank(self) -> int: ...
    @property
    def exchange_matrix(self) -> ExchangeMatrix: ...
    @property
    def variables(self) -> list[ClusterLaurentPolynomial]: ...
    def c_vector(self, direction: int) -> list[int] | None: ...
    def g_vector(self, direction: int) -> list[int] | None: ...
    def f_polynomial(self, direction: int) -> ClusterLaurentPolynomial | None: ...
    def mutate(
        self,
        direction: int,
        *,
        max_terms: int | None = None,
        max_coefficient_bits: int | None = None,
        max_work: int | None = None,
    ) -> ClusterSeed: ...
    def _repr_latex_(self) -> str: ...

class ClusterLaurentPolynomial:
    @property
    def terms(self) -> list[tuple[list[int], int]]: ...
    def to_expr(self, variables: Sequence[SymbolLike]) -> Expr: ...
    def _repr_latex_(self) -> str: ...

class ExchangeGraph:
    """A finite mutation graph of seeds modulo permutation of mutable directions."""
    @staticmethod
    def enumerate(
        seed: ClusterSeed,
        *,
        max_terms: int | None = None,
        max_coefficient_bits: int | None = None,
        max_work: int | None = None,
        max_vertices: int | None = None,
    ) -> ExchangeGraph: ...
    @property
    def vertex_count(self) -> int: ...
    def seed(self, vertex: int) -> ClusterSeed: ...
    def mutations(self, vertex: int) -> list[tuple[int, int]]: ...
    def _repr_html_(self) -> str: ...
    def _repr_svg_(self) -> str: ...

class Associahedron:
    """The type A graph of triangulations and flips."""
    @staticmethod
    def type_a(rank: int, *, max_vertices: int | None = None) -> Associahedron: ...
    @property
    def polygon_vertices(self) -> int: ...
    @property
    def vertex_count(self) -> int: ...
    def triangulation(self, vertex: int) -> list[tuple[int, int]]: ...
    def flips(self, vertex: int) -> list[tuple[int, int]]: ...
    def _repr_html_(self) -> str: ...
    def _repr_svg_(self) -> str: ...
