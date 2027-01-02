"""Type contracts for computational algebraic topology."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Literal, Protocol, overload

from . import _topology_stubs as _types

_IntMatrixInput = tuple[int, int, Sequence[int]]
_IntMatrix = tuple[int, int, list[int]]
_RationalMatrixInput = tuple[int, int, Sequence[int | Fraction]]
_RationalMatrix = tuple[int, int, list[Fraction]]
_PolynomialMatrixInput = tuple[int, int, Sequence[Sequence[int | Fraction]]]
_PageTerm = tuple[_RationalMatrix, _RationalMatrix, tuple[int, int] | None]
_Bar = tuple[int, float, float | None]
_WordLetter = tuple[int, bool]
_Cell = tuple[int, int]
_MorsePair = tuple[_Cell, _Cell]
_SignedCrossing = tuple[int, tuple[int, int, int, int]]
_AdamsCochainInput = tuple[int, int, Sequence[bool]]
_AdamsCochain = tuple[int, int, list[bool]]

class SimplicialComplex:
    """A downward-closed simplicial complex on integer vertex labels.

    The nonempty faces in each degree are oriented by increasing vertex order and sorted lexicographically.

    Parameters
    ----------
    facets : Sequence[Sequence[int]]
        Nonempty simplices with distinct nonnegative vertex labels.
    """

    def __init__(self, facets: Sequence[Sequence[int]]) -> None:
        """Construct the downward closure of the given facets.

        Parameters
        ----------
        facets : Sequence[Sequence[int]]
            Nonempty simplices with distinct nonnegative vertex labels.
        """

    @staticmethod
    def sphere(dimension: int) -> SimplicialComplex:
        """Construct a triangulated sphere.

        Parameters
        ----------
        dimension : int
            The sphere dimension.

        Returns
        -------
        SimplicialComplex
            The boundary of a simplex of dimension one higher.
        """

    @staticmethod
    def torus() -> SimplicialComplex:
        """Construct the seven-vertex torus.

        Returns
        -------
        SimplicialComplex
            The Császár triangulation.
        """

    @staticmethod
    def klein_bottle() -> SimplicialComplex:
        """Construct a triangulated Klein bottle.

        Returns
        -------
        SimplicialComplex
            An eight-vertex triangulation.
        """

    @staticmethod
    def real_projective_plane() -> SimplicialComplex:
        """Construct the real projective plane.

        Returns
        -------
        SimplicialComplex
            A six-vertex triangulation of RP².
        """

    @staticmethod
    def complex_projective_plane() -> SimplicialComplex:
        """Construct the complex projective plane.

        Returns
        -------
        SimplicialComplex
            A nine-vertex triangulation of CP².
        """

    @staticmethod
    def dunce_hat() -> SimplicialComplex:
        """Construct a triangulated dunce hat.

        Returns
        -------
        SimplicialComplex
            The non-collapsible, contractible eight-vertex triangulation.
        """

    @property
    def dimension(self) -> int | None:
        """Return the largest simplex degree, or None for the empty complex."""

    @property
    def f_vector(self) -> list[int]:
        """Return the number of simplices in each degree, starting at zero."""

    def simplices(self, degree: int) -> list[list[int]]:
        """List oriented simplices in a degree.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        list[list[int]]
            Lexicographically ordered simplices, or an empty list.
        """

    def euler_characteristic(self) -> int:
        """Compute the Euler characteristic.

        Returns
        -------
        int
            The alternating sum of the simplex counts.
        """

    def cellular_chains(self) -> CellularChains:
        """Construct oriented integral cellular chains.

        Returns
        -------
        CellularChains
            The exact simplex-boundary operators.
        """

    def boundary_matrix(self, degree: int) -> _IntMatrix | None:
        """Read an integral boundary matrix.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        _IntMatrix | None
            The shape and row-major entries of the boundary, or None in degree zero or out of range.
        """

    def link(self, simplex: Sequence[int]) -> SimplicialComplex:
        """Compute the link of a simplex.

        Parameters
        ----------
        simplex : Sequence[int]
            Vertex labels of an existing simplex.

        Returns
        -------
        SimplicialComplex
            Faces disjoint from the simplex whose union with it is a face.
        """

    def star(self, simplex: Sequence[int]) -> SimplicialComplex:
        """Compute the closed star of a simplex.

        Parameters
        ----------
        simplex : Sequence[int]
            Vertex labels of an existing simplex.

        Returns
        -------
        SimplicialComplex
            The downward closure of all cofaces of the simplex.
        """

    def barycentric_subdivision(self) -> SimplicialComplex:
        """Subdivide each simplex barycentrically.

        Returns
        -------
        SimplicialComplex
            The order complex of nonempty faces.
        """

    def product(self, other: SimplicialComplex) -> SimplicialComplex:
        """Triangulate the product space.

        Parameters
        ----------
        other : SimplicialComplex
            The second simplicial complex.

        Returns
        -------
        SimplicialComplex
            The staircase triangulation of the product.
        """

    def _repr_svg_(self) -> str:
        """Render the diagram as notebook SVG."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class CellularChains:
    """Checked integral chain data for a finite cell decomposition.

    Positive-degree boundary matrices map columns in degree d to rows in degree d - 1.

    Parameters
    ----------
    cell_counts : Sequence[int]
        Number of cells per degree starting at zero.
    boundaries : Sequence[_IntMatrixInput]
        One row-major matrix per positive degree, starting at d1.
    """

    def __init__(self, cell_counts: Sequence[int], boundaries: Sequence[_IntMatrixInput]) -> None:
        """Validate boundary sizes and d² = 0.

        Parameters
        ----------
        cell_counts : Sequence[int]
            Number of cells per degree starting at zero.
        boundaries : Sequence[_IntMatrixInput]
            One row-major matrix per positive degree, starting at d1.
        """

    @property
    def cell_counts(self) -> list[int]:
        """Return the number of cells by degree."""

    def boundary_matrix(self, degree: int) -> _IntMatrix | None:
        """Read a boundary map.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        _IntMatrix | None
            The row-major boundary matrix, or None in degree zero or out of range.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""

class CWComplex:
    """A finite CW complex represented by its cellular chains.

    The fundamental group additionally needs endpoints and attaching words for the 2-skeleton.

    Parameters
    ----------
    chains : CellularChains
        Checked integral cellular chains.
    """

    def __init__(self, chains: CellularChains) -> None:
        """Construct a CW complex without attaching words.

        Parameters
        ----------
        chains : CellularChains
            Checked integral cellular chains.
        """

    @staticmethod
    def with_attaching_words(
        chains: CellularChains,
        edges: Sequence[Sequence[int]],
        words: Sequence[Sequence[_WordLetter]],
    ) -> CWComplex:
        """Attach checked 2-cells to an oriented graph.

        Parameters
        ----------
        chains : CellularChains
            Integral chain data consistent with the words.
        edges : Sequence[Sequence[int]]
            One (tail, head) vertex pair per edge.
        words : Sequence[Sequence[_WordLetter]]
            One word of (edge index, reversed) pairs per 2-cell.

        Returns
        -------
        CWComplex
            The CW complex with an explicit 2-skeleton.
        """

    def cellular_chains(self) -> CellularChains:
        """Read the integral chains.

        Returns
        -------
        CellularChains
            The chain data supplied at construction.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class HomologyGroup:
    """A finitely generated abelian group in invariant-factor form."""

    @property
    def betti(self) -> int:
        """Return the rank of the free summand."""

    @property
    def torsion(self) -> list[int]:
        """Return torsion orders greater than one in divisibility order."""

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class CohomologyRing:
    """Simplicial cohomology and cup products in the native generator bases.

    Over Z, torsion generators come first; their product coordinates are canonical residues.
    """

    def generator_count(self, degree: int) -> int:
        """Count generators in a degree.

        Parameters
        ----------
        degree : int
            A nonnegative cohomological degree.

        Returns
        -------
        int
            The total number of free and torsion generators.
        """

    def torsion(self, degree: int) -> list[int]:
        """Read torsion orders of integral cohomology.

        Parameters
        ----------
        degree : int
            A nonnegative cohomological degree.

        Returns
        -------
        list[int]
            Orders of the first generators, or an empty list over a field.
        """

    def product(self, p: int, i: int, q: int, j: int) -> list[int | Fraction]:
        """Multiply two basis generators with the cup product.

        Parameters
        ----------
        p : int
            Degree of the left generator.
        i : int
            Zero-based index of the left generator.
        q : int
            Degree of the right generator.
        j : int
            Zero-based index of the right generator.

        Returns
        -------
        list[int | Fraction]
            Coordinates in the native basis in degree p + q.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class Filtration:
    """A face-closed filtration of a finite simplicial complex.

    Every face must be supplied with a birth time no later than its cofaces.

    Parameters
    ----------
    simplices : Sequence[tuple[Sequence[int], float]]
        One pair of nonempty vertices and finite birth time for every simplex.
    """

    def __init__(self, simplices: Sequence[tuple[Sequence[int], float]]) -> None:
        """Validate and order all filtered simplices.

        Parameters
        ----------
        simplices : Sequence[tuple[Sequence[int], float]]
            One pair of nonempty vertices and finite birth time for every simplex.
        """

    @staticmethod
    def vietoris_rips(
        points: Sequence[Sequence[float]], max_dimension: int, max_diameter: float
    ) -> Filtration:
        """Build the Euclidean Vietoris-Rips filtration.

        Parameters
        ----------
        points : Sequence[Sequence[float]]
            Point coordinates with a common ambient dimension.
        max_dimension : int
            Maximum simplex dimension.
        max_diameter : float
            Nonnegative diameter cutoff.

        Returns
        -------
        Filtration
            Simplices born at their diameter.
        """

    @staticmethod
    def vietoris_rips_from_distances(
        distances: Sequence[Sequence[float]], max_dimension: int, max_scale: float
    ) -> Filtration:
        """Build a Vietoris-Rips filtration from a symmetric distance matrix."""

    @staticmethod
    def cech(
        points: Sequence[Sequence[float]], max_dimension: int, max_radius: float
    ) -> Filtration:
        """Build the Euclidean Čech filtration.

        Parameters
        ----------
        points : Sequence[Sequence[float]]
            Point coordinates with a common ambient dimension.
        max_dimension : int
            Maximum simplex dimension.
        max_radius : float
            Nonnegative ball-radius cutoff.

        Returns
        -------
        Filtration
            Simplices born at their smallest enclosing radius.
        """

    @property
    def simplices(self) -> list[tuple[list[int], float]]:
        """Return the simplices ordered by birth, dimension, then vertices."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class PersistentHomology:
    """A persistence diagram with finite and essential intervals.

    Parameters
    ----------
    intervals : Sequence[_Bar]
        Triples (degree, birth, death); use None for an essential interval.
    """

    def __init__(self, intervals: Sequence[_Bar]) -> None:
        """Construct a diagram from interval endpoints.

        Parameters
        ----------
        intervals : Sequence[_Bar]
            Triples (degree, birth, death); use None for an essential interval.
        """

    def barcode(self, degree: int | None = None) -> list[_Bar]:
        """Read the persistence intervals.

        Parameters
        ----------
        degree : int | None
            Optional homology degree filter.

        Returns
        -------
        list[_Bar]
            Triples (degree, birth, death) in the native order.
        """

    def bottleneck_distance(self, other: PersistentHomology) -> float:
        """Compute the bottleneck matching distance.

        Parameters
        ----------
        other : PersistentHomology
            The comparison diagram.

        Returns
        -------
        float
            The degreewise bottleneck distance, with infinity for unmatched essential counts.
        """

    def wasserstein_distance(self, other: PersistentHomology, order: float = 2.0) -> float:
        """Compute the Wasserstein matching distance.

        Parameters
        ----------
        other : PersistentHomology
            The comparison diagram.
        order : float
            Finite order at least one.

        Returns
        -------
        float
            The degree-respecting transport distance.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

    def _repr_svg_(self) -> str:
        """Render the diagram as notebook SVG."""
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class FundamentalGroup:
    """A presentation by zero-based generators and relator words.

    A letter (generator, inverse) sets inverse to True for a negative exponent.

    Parameters
    ----------
    generator_count : int
        Number of available generators.
    relators : Sequence[Sequence[_WordLetter]]
        One sequence of signed letters per relator.
    """

    def __init__(self, generator_count: int, relators: Sequence[Sequence[_WordLetter]]) -> None:
        """Validate the presentation.

        Parameters
        ----------
        generator_count : int
            Number of available generators.
        relators : Sequence[Sequence[_WordLetter]]
            One sequence of signed letters per relator.
        """

    @property
    def generator_count(self) -> int:
        """Return the number of presentation generators."""

    @property
    def relators(self) -> list[list[_WordLetter]]:
        """Return the cyclically normalized relator words."""

    def simplify(self) -> FundamentalGroup:
        """Apply the native Tietze simplifications.

        Returns
        -------
        FundamentalGroup
            An equivalent presentation, not necessarily minimal.
        """

    def abelianization(self) -> HomologyGroup:
        """Compute the abelianization.

        Returns
        -------
        HomologyGroup
            Its free rank and torsion orders.
        """

    def order(self, *, max_cosets: int | None = None, max_steps: int | None = None) -> int | None:
        """Return the exact group order if coset enumeration closes within limits."""

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""

class DiscreteMorseResult:
    """An acyclic discrete gradient field and its critical cells.

    A cell is a pair (degree, index), where index follows the simplex order in that degree.

    Parameters
    ----------
    complex : SimplicialComplex
        The original simplicial complex.
    pairs : Sequence[_MorsePair]
        Pairs (lower cell, upper cell) on distinct facet incidences.
    """

    def __init__(self, complex: SimplicialComplex, pairs: Sequence[_MorsePair]) -> None:
        """Validate a discrete gradient matching.

        Parameters
        ----------
        complex : SimplicialComplex
            The original simplicial complex.
        pairs : Sequence[_MorsePair]
            Pairs (lower cell, upper cell) on distinct facet incidences.
        """

    @staticmethod
    def greedy(complex: SimplicialComplex) -> DiscreteMorseResult:
        """Match incidences greedily while rejecting directed cycles.

        Parameters
        ----------
        complex : SimplicialComplex
            The original simplicial complex.

        Returns
        -------
        DiscreteMorseResult
            A verified gradient matching.
        """

    @staticmethod
    def coreduction(complex: SimplicialComplex) -> DiscreteMorseResult:
        """Build a matching by coreduction.

        Parameters
        ----------
        complex : SimplicialComplex
            The original simplicial complex.

        Returns
        -------
        DiscreteMorseResult
            A verified gradient matching.
        """

    @property
    def pairs(self) -> list[_MorsePair]:
        """Return the pairs (lower cell, upper cell) of the matching."""

    def critical_cells(self, degree: int) -> list[_Cell]:
        """List unmatched cells of a degree.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        list[_Cell]
            The critical cells in original simplex order.
        """

    def morse_complex(self) -> CellularChains:
        """Compute the integral Morse differential.

        Returns
        -------
        CellularChains
            The cellular chains on the critical cells.
        """

    def verifies_homology(self) -> bool:
        """Compare exact integral homology with the original complex.

        Returns
        -------
        bool
            Whether the free ranks and torsion factors agree in every degree.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class ChainComplex:
    """A finite free integral chain complex in nonnegative degrees.

    Parameters
    ----------
    dimensions : Sequence[int]
        Ranks of the chain groups starting in degree zero.
    boundaries : Sequence[_IntMatrixInput]
        One matrix per positive degree; d0 is implicit.
    """

    def __init__(self, dimensions: Sequence[int], boundaries: Sequence[_IntMatrixInput]) -> None:
        """Check every boundary shape and verify d² = 0.

        Parameters
        ----------
        dimensions : Sequence[int]
            Ranks of the chain groups starting in degree zero.
        boundaries : Sequence[_IntMatrixInput]
            One matrix per positive degree; d0 is implicit.
        """

    @property
    def dimensions(self) -> list[int]:
        """Return the ranks of the stored chain groups."""

    def boundary(self, degree: int) -> _IntMatrix:
        """Read a chain boundary.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        _IntMatrix
            The boundary in row-major form, including its shape.
        """

    def homology(self, degree: int) -> ExtTorResult:
        """Compute the exact homology module.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        ExtTorResult
            The free rank and torsion factors.
        """

    def mapping_cone(
        self, target: ChainComplex, components: Sequence[_IntMatrixInput]
    ) -> ChainComplex:
        """Validate a chain map and form its mapping cone.

        Parameters
        ----------
        target : ChainComplex
            The target chain complex.
        components : Sequence[_IntMatrixInput]
            One matrix per degree through the longer complex, starting at degree zero.

        Returns
        -------
        ChainComplex
            The chain complex of the mapping cone.
        """

    def induced_map(
        self, target: ChainComplex, components: Sequence[_IntMatrixInput], degree: int
    ) -> _IntMatrix:
        """Validate a chain map and compute its map on homology.

        Parameters
        ----------
        target : ChainComplex
            The target chain complex.
        components : Sequence[_IntMatrixInput]
            Chain-map matrices starting in degree zero.
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        _IntMatrix
            The induced matrix in the native homology generator bases.
        """

    def cone_sequence_is_exact(
        self, target: ChainComplex, components: Sequence[_IntMatrixInput]
    ) -> bool:
        """Verify exactness of the mapping-cone sequence on homology.

        Parameters
        ----------
        target : ChainComplex
            The target chain complex.
        components : Sequence[_IntMatrixInput]
            Chain-map matrices starting in degree zero.

        Returns
        -------
        bool
            Whether all consecutive maps are exact at their common term.
        """

    def _repr_latex_(self) -> str:
        """Render the mathematical object as notebook LaTeX."""

class ExtTorResult:
    """Invariant-factor form of an exact module over Z or Q[x]."""

    @property
    def ring(self) -> Literal["Z", "Q[x]"]:
        """Return the coefficient ring."""

    @property
    def free_rank(self) -> int:
        """Return the number of free generators."""

    @property
    def invariant_factors(self) -> list[int] | list[list[Fraction]]:
        """Return the nonunit invariant factors; polynomials use ascending coefficients."""

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class DoubleComplex:
    """A bounded first-quadrant double complex over Q.

    Horizontal and vertical maps lower p and q, respectively. They commute; the total differential is d_h + (-1)^p d_v.

    Parameters
    ----------
    columns : Sequence[Sequence[tuple[_RationalMatrixInput, _RationalMatrixInput]]]
        Each `columns[p][q]` pair contains the horizontal and vertical matrices out of that bidegree.
    """

    def __init__(
        self, columns: Sequence[Sequence[tuple[_RationalMatrixInput, _RationalMatrixInput]]]
    ) -> None:
        """Validate the two differentials and their commutation.

        Parameters
        ----------
        columns : Sequence[Sequence[tuple[_RationalMatrixInput, _RationalMatrixInput]]]
            Each `columns[p][q]` pair contains the horizontal and vertical matrices out of that bidegree.
        """

    def dimension(self, p: int, q: int) -> int:
        """Read a bidegree dimension.

        Parameters
        ----------
        p : int
            Horizontal degree.
        q : int
            Vertical degree.

        Returns
        -------
        int
            The rank in that bidegree, or zero when absent.
        """

    def total_betti(self, degree: int) -> int:
        """Compute homology of the total complex.

        Parameters
        ----------
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        int
            The rational Betti number.
        """

    def spectral_sequence(self) -> SpectralSequence:
        """Compute the column-filtered spectral sequence.

        Returns
        -------
        SpectralSequence
            All pages E0 through a guaranteed stable page.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class SpectralSequence:
    """The pages of the column filtration through stabilization."""

    @property
    def stable_page(self) -> int:
        """Return the number of the final computed stable page."""

    def dimension(self, r: int, p: int, q: int) -> int:
        """Read a bidegree dimension on a computed page.

        Parameters
        ----------
        r : int
            Page number, at most stable_page.
        p : int
            Horizontal degree.
        q : int
            Vertical degree.

        Returns
        -------
        int
            The dimension over Q.
        """

    def term(self, r: int, p: int, q: int) -> _PageTerm | None:
        """Read the representatives and differential of a spectral term.

        Parameters
        ----------
        r : int
            Page number, at most stable_page.
        p : int
            Horizontal degree.
        q : int
            Vertical degree.

        Returns
        -------
        _PageTerm | None
            The representative matrix, differential matrix, and optional target bidegree; None for an absent term.
        """

    def _repr_html_(self) -> str:
        """Render the structured report as notebook HTML."""

class DeltaComplex:
    """A finite delta-complex given by its vertex count and face boundary maps."""

    def __init__(
        self, vertex_count: int, faces: Sequence[Sequence[Sequence[int]]]
    ) -> None: ...
    def faces(self, degree: int) -> list[list[int]]: ...
    def cellular_chains(self) -> CellularChains: ...
    def _repr_latex_(self) -> str: ...

class ExactFiltration:
    """A filtered simplicial complex with exact rational birth values."""

    def __init__(self, simplices: Sequence[tuple[Sequence[int], int | Fraction]]) -> None: ...
    @property
    def simplices(self) -> list[tuple[list[int], Fraction]]: ...
    def persistent_homology(
        self, prime: int = 2, *, clearing: bool = True
    ) -> ExactPersistentHomology: ...
    def _repr_html_(self) -> str: ...

class ExactPersistentHomology:
    """An exact rational persistence diagram."""

    def barcode(
        self, degree: int | None = None
    ) -> list[tuple[int, Fraction, Fraction | None]]: ...
    def _repr_html_(self) -> str: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...

class BraidWord:
    """An Artin braid word on ``strands`` strands; ``±k`` denotes ``sigma_k`` or its inverse."""

    def __init__(self, strands: int, letters: Sequence[int]) -> None: ...
    @property
    def strands(self) -> int: ...
    @property
    def letters(self) -> list[int]: ...
    def __mul__(self, other: BraidWord) -> BraidWord: ...
    def inverse(self) -> BraidWord: ...
    def stabilize(self, sign: int) -> BraidWord:
        """Add a strand with one positive or negative Markov crossing."""
    def equivalent(self, other: BraidWord) -> bool:
        """Test equality in the braid group, rather than equality of the written words."""
    def closure(self) -> LinkDiagram:
        """Close the braid to obtain an oriented planar link diagram."""
    def _repr_latex_(self) -> str: ...

class LinkDiagram:
    """A nonempty oriented planar diagram, with validation of signed crossing data."""

    @staticmethod
    def from_pd(crossings: Sequence[_SignedCrossing], *, free_circles: int = 0) -> LinkDiagram:
        """Build from (sign, (incoming under, incoming over, outgoing under, outgoing over))."""
    @property
    def crossing_count(self) -> int: ...
    @property
    def free_circles(self) -> int: ...
    @property
    def writhe(self) -> int: ...
    def pd_code(self) -> list[_SignedCrossing]:
        """Return signed crossings with canonical arc labels."""
    def khovanov(self) -> KhovanovComplex:
        """Build the normalized unreduced Khovanov cochain complex over the integers."""
    def _repr_html_(self) -> str: ...

class KhovanovComplex:
    """The unreduced integral Khovanov complex in cochain degree i and quantum degree j."""

    def differential(self, i: int, j: int) -> _IntMatrix | None:
        """Return the differential from (i, j) to (i+1, j), with target rows and source columns."""
    def euler_characteristic(self) -> dict[int, int]:
        """Return the graded Euler characteristic, keyed by q-exponent."""
    def integral_homology(self) -> dict[tuple[int, int], HomologyGroup]:
        """Return the nonzero integral groups, keyed by (i, j)."""
    def modular_homology(self, prime: int) -> dict[tuple[int, int], int]:
        """Return nonzero dimensions over the specified prime field, keyed by (i, j)."""
    def _repr_html_(self) -> str: ...

class Mod2Adem:
    """A mod-two Steenrod operation in the admissible Adem basis."""

    def __init__(self, word: Sequence[int]) -> None:
        """Reduce a product of squares given their exponents in product order."""
    @staticmethod
    def zero() -> Mod2Adem: ...
    @staticmethod
    def one() -> Mod2Adem: ...
    @staticmethod
    def sq(exponent: int) -> Mod2Adem: ...
    @staticmethod
    def basis(degree: int) -> list[Mod2Adem]:
        """Return the homogeneous Adem basis in the given cohomological degree."""
    @property
    def terms(self) -> list[list[int]]:
        """The admissible words with coefficient one; the empty word is the unit."""
    def __eq__(self, other: object) -> bool: ...
    def __add__(self, other: Mod2Adem) -> Mod2Adem: ...
    def __mul__(self, other: Mod2Adem) -> Mod2Adem: ...
    def coproduct(self) -> list[tuple[list[int], list[int]]]:
        """Return the pairs of Adem words whose tensor coefficient is one."""
    def to_milnor(self) -> Mod2Milnor: ...
    def _repr_latex_(self) -> str: ...
    def __ne__(self, other: object, /) -> bool: ...

class Mod2Milnor:
    """A mod-two Steenrod operation in the Milnor basis."""

    def __init__(self, exponents: Sequence[int]) -> None:
        """Construct the basis element dual to ξ₁^r₁ ξ₂^r₂ ⋯."""
    @staticmethod
    def zero() -> Mod2Milnor: ...
    @staticmethod
    def one() -> Mod2Milnor: ...
    @staticmethod
    def basis(degree: int) -> list[Mod2Milnor]:
        """Return the homogeneous Milnor basis in the given cohomological degree."""
    @property
    def terms(self) -> list[list[int]]:
        """The Milnor exponent vectors with coefficient one, without trailing zeroes."""
    def __eq__(self, other: object) -> bool: ...
    def __add__(self, other: Mod2Milnor) -> Mod2Milnor: ...
    def __mul__(self, other: Mod2Milnor) -> Mod2Milnor: ...
    def coproduct(self) -> list[tuple[list[int], list[int]]]:
        """Return the pairs of Milnor vectors whose tensor coefficient is one."""
    def to_adem(self) -> Mod2Adem: ...
    def _repr_latex_(self) -> str: ...
    def __ne__(self, other: object, /) -> bool: ...

class OddAdem:
    """A Steenrod operation over an odd prime field in the admissible basis."""

    def __init__(self, prime: int, word: Sequence[int | None]) -> None:
        """Reduce a word with ``None`` for β and a nonnegative integer a for P^a."""
    @staticmethod
    def zero(prime: int) -> OddAdem: ...
    @staticmethod
    def one(prime: int) -> OddAdem: ...
    @property
    def prime(self) -> int: ...
    @property
    def terms(self) -> list[tuple[list[int | None], int]]:
        """The admissible words and their nonzero coefficients modulo the prime."""
    def __eq__(self, other: object) -> bool: ...
    def __add__(self, other: OddAdem) -> OddAdem: ...
    def __mul__(self, other: OddAdem) -> OddAdem: ...
    def coproduct(self) -> list[tuple[list[int | None], list[int | None], int]]:
        """Return triples of two admissible words and their tensor coefficient."""
    def _repr_latex_(self) -> str: ...
    def __ne__(self, other: object, /) -> bool: ...

class AdamsResolution:
    """A bounded minimal free resolution over the mod-two Steenrod algebra."""

    @staticmethod
    def sphere(*, max_s: int | None = None, max_t: int | None = None) -> AdamsResolution:
        """Resolve the sphere module, with default inclusive bounds s=8 and t=20."""
    @staticmethod
    def from_square_actions(
        degrees: Sequence[int],
        actions: Sequence[tuple[int, int, int]],
        *,
        max_s: int | None = None,
        max_t: int | None = None,
    ) -> AdamsResolution:
        """Resolve a module given basis degrees and (square exponent, source index, target index)."""
    def dimension(self, s: int, t: int) -> int:
        """Return the E2 dimension in (filtration, internal degree); raise outside the bounds."""
    def ext_dimensions(self) -> dict[tuple[int, int], int]:
        """Return the nonzero E2 dimensions keyed by (s, t), not (stem, s)."""
    def generator_degrees(self, s: int) -> list[int] | None:
        """Return ordered free-generator degrees, or None outside the filtration bound."""
    def augmentation_target(self, generator: int) -> int | None:
        """Return the basis index of a filtration-zero generator's augmentation."""
    def differential(self, s: int, generator: int) -> list[tuple[int, list[int]]] | None:
        """Return (target generator index, admissible Sq word) terms in the preceding stage."""
    def yoneda_product(
        self, left: _AdamsCochainInput, right: _AdamsCochainInput, *, target: AdamsResolution | None = None
    ) -> _AdamsCochain:
        """Compose dual-basis classes (s, t, coordinates) with the sphere as the left resolution."""
    def _repr_html_(self) -> str: ...


_ChainSource = SimplicialComplex | DeltaComplex | CWComplex | CellularChains

class _TopologyModule(Protocol):
    """Define the interface of the native mathematical namespace."""

    SimplicialComplex: type[_types.SimplicialComplex]
    DeltaComplex: type[_types.DeltaComplex]
    CellularChains: type[_types.CellularChains]
    CWComplex: type[_types.CWComplex]
    HomologyGroup: type[_types.HomologyGroup]
    CohomologyRing: type[_types.CohomologyRing]
    Filtration: type[_types.Filtration]
    ExactFiltration: type[_types.ExactFiltration]
    ExactPersistentHomology: type[_types.ExactPersistentHomology]
    PersistentHomology: type[_types.PersistentHomology]
    FundamentalGroup: type[_types.FundamentalGroup]
    DiscreteMorseResult: type[_types.DiscreteMorseResult]
    ChainComplex: type[_types.ChainComplex]
    ExtTorResult: type[_types.ExtTorResult]
    DoubleComplex: type[_types.DoubleComplex]
    SpectralSequence: type[_types.SpectralSequence]
    AdamsResolution: type[_types.AdamsResolution]
    BraidWord: type[_types.BraidWord]
    KhovanovComplex: type[_types.KhovanovComplex]
    LinkDiagram: type[_types.LinkDiagram]
    Mod2Adem: type[_types.Mod2Adem]
    Mod2Milnor: type[_types.Mod2Milnor]
    OddAdem: type[_types.OddAdem]

    def kauffman_bracket(self, diagram: _types.LinkDiagram) -> dict[int, int]:
        """Return the Kauffman bracket in A, normalized to 1 on the unknot."""

    def jones_polynomial(self, diagram: _types.LinkDiagram) -> dict[int, int]:
        """Return the Jones polynomial, keyed by exponent of t^(1/2)."""

    def alexander_conway_polynomial(
        self, diagram: _types.LinkDiagram, *, conway: bool = False
    ) -> dict[int, int]:
        """Return the symmetric Alexander polynomial in t^(1/2), or the Conway polynomial in z."""

    def homfly_pt_polynomial(self, diagram: _types.LinkDiagram) -> dict[tuple[int, int], int]:
        """Return the HOMFLY-PT polynomial keyed by (v-exponent, z-exponent)."""

    @overload
    def khovanov_homology(
        self, diagram: _types.LinkDiagram, *, prime: None = None
    ) -> dict[tuple[int, int], _types.HomologyGroup]:
        """Return nonzero unreduced integral groups, keyed by (i, j)."""
    @overload
    def khovanov_homology(
        self, diagram: _types.LinkDiagram, *, prime: int
    ) -> dict[tuple[int, int], int]:
        """Return nonzero unreduced Khovanov dimensions over a prime field, keyed by (i, j)."""

    def adams_ext(
        self, *, max_s: int | None = None, max_t: int | None = None
    ) -> dict[tuple[int, int], int]:
        """Compute the sphere's mod-two Adams E2 page as nonzero ranks keyed by (s, t)."""

    def integer_homology(self, source: _ChainSource, degree: int) -> _types.HomologyGroup:
        """Compute integral homology using exact integer normal forms.

        Parameters
        ----------
        source : _ChainSource
            A simplicial or CW complex, or its checked integral cellular chains.
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        HomologyGroup
            The integral homology group.
        """

    def relative_homology(
        self,
        complex: _types.SimplicialComplex,
        subcomplex: _types.SimplicialComplex,
        degree: int,
    ) -> _types.HomologyGroup:
        """Compute integral relative homology H_k(X, A; Z) for a subcomplex A of X."""

    def cyclic_homology(
        self, source: _ChainSource, degree: int, modulus: int
    ) -> _types.HomologyGroup:
        """Compute homology with coefficients in Z/modulus Z."""

    def integer_cohomology(self, source: _ChainSource, degree: int) -> _types.HomologyGroup:
        """Compute integral cohomology using exact integer normal forms.

        Parameters
        ----------
        source : _ChainSource
            A simplicial or CW complex, or its checked integral cellular chains.
        degree : int
            A nonnegative homological degree.

        Returns
        -------
        HomologyGroup
            The integral cohomology group.
        """

    def field_homology(self, source: _ChainSource, degree: int, prime: int | None = None) -> int:
        """Compute homology over an exact field.

        Parameters
        ----------
        source : _ChainSource
            A simplicial or CW complex, or its checked integral cellular chains.
        degree : int
            A nonnegative homological degree.
        prime : int | None
            Prime characteristic; None selects the rationals.

        Returns
        -------
        int
            The dimension over the chosen field.
        """

    def field_cohomology(self, source: _ChainSource, degree: int, prime: int | None = None) -> int:
        """Compute cohomology over an exact field.

        Parameters
        ----------
        source : _ChainSource
            A simplicial or CW complex, or its checked integral cellular chains.
        degree : int
            A nonnegative homological degree.
        prime : int | None
            Prime characteristic; None selects the rationals.

        Returns
        -------
        int
            The dimension over the chosen field.
        """

    def integer_cohomology_ring(
        self, complex: _types.SimplicialComplex | _types.CWComplex
    ) -> _types.CohomologyRing:
        """Compute the integral simplicial cup-product ring.

        Parameters
        ----------
        complex : SimplicialComplex
            The ordered simplicial complex.

        Returns
        -------
        CohomologyRing
            The integral cohomology ring.
        """

    def field_cohomology_ring(
        self,
        complex: _types.SimplicialComplex | _types.CWComplex,
        prime: int | None = None,
    ) -> _types.CohomologyRing:
        """Compute the simplicial cup-product ring over an exact field.

        Parameters
        ----------
        complex : SimplicialComplex
            The ordered simplicial complex.
        prime : int | None
            Prime characteristic; None selects the rationals.

        Returns
        -------
        CohomologyRing
            The cohomology ring over the chosen field.
        """

    def persistent_homology(
        self, filtration: _types.Filtration, prime: int = 2, *, clearing: bool = True
    ) -> _types.PersistentHomology:
        """Reduce the filtered boundaries over a prime field.

        Parameters
        ----------
        filtration : Filtration
            The input filtration with ordered finite birth times.
        prime : int
            Prime field characteristic.
        clearing : bool
            Use clearing optimization instead of standard reduction.

        Returns
        -------
        PersistentHomology
            Ordinary persistence intervals; zero-length bars are omitted.
        """

    def fundamental_group(
        self, complex: _types.SimplicialComplex | _types.CWComplex
    ) -> _types.FundamentalGroup:
        """Compute the fundamental group via the 2-skeleton.

        Parameters
        ----------
        complex : SimplicialComplex | CWComplex
            A connected complex, with attaching words supplied for CW input.

        Returns
        -------
        FundamentalGroup
            A presentation defined up to equivalence.
        """

    def van_kampen(
        self,
        left: _types.FundamentalGroup,
        right: _types.FundamentalGroup,
        to_left: Sequence[Sequence[_WordLetter]],
        to_right: Sequence[Sequence[_WordLetter]],
    ) -> _types.FundamentalGroup:
        """Present the pushout by identifying images of common generators.

        Parameters
        ----------
        left : FundamentalGroup
            The left presentation.
        right : FundamentalGroup
            The right presentation.
        to_left : Sequence[Sequence[_WordLetter]]
            Images written as words in the left generators.
        to_right : Sequence[Sequence[_WordLetter]]
            Corresponding images in the right generators.

        Returns
        -------
        FundamentalGroup
            The group presentation of the pushout.
        """

    def simplicial_van_kampen(
        self,
        left: _types.SimplicialComplex,
        right: _types.SimplicialComplex,
        common: _types.SimplicialComplex,
    ) -> _types.FundamentalGroup:
        """Compute the group of a union along a connected common subcomplex.

        Parameters
        ----------
        left : SimplicialComplex
            The first simplicial complex.
        right : SimplicialComplex
            The second simplicial complex.
        common : SimplicialComplex
            Their actual intersection, using shared vertex labels.

        Returns
        -------
        FundamentalGroup
            A presentation of the fundamental group of the union.
        """

    def ext(
        self, degree: int, left: _IntMatrixInput, right: _IntMatrixInput
    ) -> _types.ExtTorResult:
        """Compute exact Ext over Z.

        Parameters
        ----------
        degree : int
            Nonnegative derived functor degree.
        left : _IntMatrixInput
            Presentation of the first module, with generators indexing rows.
        right : _IntMatrixInput
            Presentation of the second module, with generators indexing rows.

        Returns
        -------
        ExtTorResult
            The exact module invariants.
        """

    def tor(
        self, degree: int, left: _IntMatrixInput, right: _IntMatrixInput
    ) -> _types.ExtTorResult:
        """Compute exact Tor over Z.

        Parameters
        ----------
        degree : int
            Nonnegative derived functor degree.
        left : _IntMatrixInput
            Presentation of the first module, with generators indexing rows.
        right : _IntMatrixInput
            Presentation of the second module, with generators indexing rows.

        Returns
        -------
        ExtTorResult
            The exact module invariants.
        """

    def ext_polynomial(
        self, degree: int, left: _PolynomialMatrixInput, right: _PolynomialMatrixInput
    ) -> _types.ExtTorResult:
        """Compute exact Ext over Q[x].

        Parameters
        ----------
        degree : int
            Nonnegative derived functor degree.
        left : _PolynomialMatrixInput
            Presentation of the first module, with generators indexing rows.
        right : _PolynomialMatrixInput
            Presentation of the second module, with generators indexing rows.

        Returns
        -------
        ExtTorResult
            The exact module invariants.
        """

    def tor_polynomial(
        self, degree: int, left: _PolynomialMatrixInput, right: _PolynomialMatrixInput
    ) -> _types.ExtTorResult:
        """Compute exact Tor over Q[x].

        Parameters
        ----------
        degree : int
            Nonnegative derived functor degree.
        left : _PolynomialMatrixInput
            Presentation of the first module, with generators indexing rows.
        right : _PolynomialMatrixInput
            Presentation of the second module, with generators indexing rows.

        Returns
        -------
        ExtTorResult
            The exact module invariants.
        """
