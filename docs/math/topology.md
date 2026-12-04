# Algebraic Topology

Use `symrs.topology` to compute exact invariants of finite complexes. Choose integer coefficients to see torsion, a field to compute dimensions, or a filtration to track when classes appear and disappear as the scale grows.

## Quick Start

Four points at the corners of a unit square yield a Vietoris–Rips loop at diameter 1. When the diagonals enter at diameter $\sqrt{2}$, so do the triangles that fill it.

```pycon
>>> from math import sqrt
>>> from symrs import topology as top
>>> points = [[0, 0], [1, 0], [1, 1], [0, 1]]
>>> filtration = top.Filtration.vietoris_rips(points, max_dimension=3, max_diameter=2)
>>> diagram = top.persistent_homology(filtration, prime=2)
>>> assert diagram.barcode(1) == [(1, 1.0, sqrt(2))]
>>> assert diagram.barcode(0).count((0, 0.0, None)) == 1
```

$$
H_1(\operatorname{VR}_{\varepsilon}(X);\mathbb F_2)\cong
\begin{cases}
\mathbb F_2 & 1\leq\varepsilon<\sqrt{2},\\
0 & \text{otherwise}.
\end{cases}
$$

![Vietoris–Rips graph of a square at diameter 1 and persistence barcode for components and the loop](../assets/figures/topology.svg){ .domain-figure }

Three connected-component bars end at diameter 1, and one continues indefinitely. The loop survives from diameter $1$ to $\sqrt{2}$.

## Core Workflows

### Build simplicial or cellular chains

Construct `SimplicialComplex` from maximal faces, or use a built-in model such as `sphere`, `torus` or `real_projective_plane`. The face vector determines the Euler characteristic $\chi=\sum_d(-1)^d f_d$. A boundary matrix is `(rows, columns, entries)` with flat row-major entries, target cells indexing rows and source cells indexing columns. For a finite CW complex, supply cell counts and validated boundary matrices in positive-degree order, starting at $\partial_1$.

```pycon
>>> from symrs import topology as top
>>> sphere = top.SimplicialComplex.sphere(2)
>>> assert sphere.f_vector == [4, 6, 4] and sphere.euler_characteristic() == 2
>>> boundary = sphere.boundary_matrix(2)
>>> assert boundary is not None and boundary[:2] == (6, 4)
>>> chains = top.CellularChains([1, 1, 1], [(1, 1, [0]), (1, 1, [2])])
>>> rp2 = top.CWComplex(chains)
>>> assert top.integer_homology(rp2, 1).torsion == [2]
```

### Distinguish torsion from dimension and multiply cohomology classes

Integral homology and cohomology return a free rank (`betti`) and nontrivial torsion invariant factors. Field computations return dimensions over $\mathbb Q$ by default, or over $\mathbb F_p$ if you pass a prime. For cup products, choose a simplicial cohomology ring and supply the degrees and zero-based generator indices of the factors; the result gives coordinates in the output degree.

```pycon
>>> from symrs import topology as top
>>> rp2 = top.SimplicialComplex.real_projective_plane()
>>> h1 = top.integer_homology(rp2, 1)
>>> assert (h1.betti, h1.torsion) == (0, [2])
>>> assert top.integer_cohomology(rp2, 2).torsion == [2]
>>> assert top.field_homology(rp2, 1) == 0 and top.field_homology(rp2, 1, prime=2) == 1
>>> assert top.field_cohomology(rp2, 2, prime=2) == 1
>>> mod_two = top.field_cohomology_ring(rp2, prime=2)
>>> assert mod_two.product(1, 0, 1, 0) == [1]
```

### Build filtrations and compare barcodes

Vietoris–Rips uses simplex diameter, while Čech uses the radius of the smallest enclosing ball. Compare diagrams built in compatible scale units and at adequate filtration cutoffs; otherwise an open-ended bar (`death is None`) can just mean its death was not reached. Point-cloud birth times are floating-point; the persistence reduction over the chosen prime field is exact. Include simplices of dimension $d+1$ to capture deaths in $H_d$.

```pycon
>>> from math import sqrt
>>> from symrs import topology as top
>>> points = [[0, 0], [1, 0], [1, 1], [0, 1]]
>>> cech = top.Filtration.cech(points, max_dimension=3, max_radius=1.0)
>>> diagram = top.persistent_homology(cech, prime=3)
>>> assert diagram.barcode(1) == [(1, 0.5, sqrt(2) / 2)]
>>> loop = top.PersistentHomology(diagram.barcode(1))
>>> empty = top.PersistentHomology([])
>>> assert loop.bottleneck_distance(empty) == (sqrt(2) / 2 - 0.5) / 2
>>> assert loop.wasserstein_distance(empty, order=1) == loop.bottleneck_distance(empty)
```

### Reduce a complex with discrete Morse matching

Find an acyclic matching with `greedy` or `coreduction`, or supply facet pairs yourself. Unmatched cells generate the Morse complex, whose signed differential is computed from gradient paths. Use `verifies_homology()` to compare the resulting integral invariants with the original.

```pycon
>>> from symrs import topology as top
>>> simplex = top.SimplicialComplex([[0, 1, 2]])
>>> matching = top.DiscreteMorseResult.greedy(simplex)
>>> assert len(matching.critical_cells(0)) == 1 and matching.critical_cells(1) == []
>>> assert matching.verifies_homology()
>>> assert top.integer_homology(matching.morse_complex(), 0).betti == 1
```

### Present a fundamental group and glue along an overlap

`fundamental_group` produces generators and relators from the 2-skeleton of a connected complex. For CW input, include oriented edges and the attaching words; matrices alone only record the abelian boundary. Use `simplicial_van_kampen` for connected subcomplexes with a connected common intersection, or `van_kampen` to identify the two explicit images of each common generator in a pushout. Simplification returns an equivalent presentation, not a general group-isomorphism test.

```pycon
>>> from symrs import topology as top
>>> chains = top.CellularChains([1, 1, 1], [(1, 1, [0]), (1, 1, [2])])
>>> rp2 = top.CWComplex.with_attaching_words(chains, [[0, 0]], [[(0, False), (0, False)]])
>>> presentation = top.fundamental_group(rp2)
>>> assert presentation.generator_count == 1 and presentation.abelianization().torsion == [2]
>>> left = top.SimplicialComplex([[0, 1], [1, 2], [2, 0]])
>>> right = top.SimplicialComplex([[0, 3], [3, 4], [4, 0]])
>>> wedge = top.simplicial_van_kampen(left, right, top.SimplicialComplex([[0]])).simplify()
>>> assert wedge.generator_count == 2 and wedge.relators == []
```

### Compute a mapping cone or derived functor

`ChainComplex` validates $d^2=0$ for free integral chains; `mapping_cone` takes the degreewise matrices of a chain map. For `Tor` and `Ext`, describe modules by presentation matrices with generators indexing rows and relations indexing columns. Over $\mathbb Q[x]$ each entry is a coefficient list in ascending degree order. Both rings are principal ideal domains, so these module results have free rank and torsion invariant factors.

```pycon
>>> from fractions import Fraction
>>> from symrs import topology as top
>>> line = top.ChainComplex([1], [])
>>> multiplication = [(1, 1, [6])]
>>> assert line.mapping_cone(line, multiplication).homology(0).invariant_factors == [6]
>>> assert line.cone_sequence_is_exact(line, multiplication)
>>> assert top.tor(1, (1, 1, [4]), (1, 1, [6])).invariant_factors == [2]
>>> assert top.ext(1, (1, 1, [4]), (1, 0, [])).invariant_factors == [4]
>>> poly_tor = top.tor_polynomial(1, (1, 1, [[-1, 1]]), (1, 1, [[-1, 0, 1]]))
>>> poly_ext = top.ext_polynomial(1, (1, 1, [[-1, 1]]), (1, 0, []))
>>> assert poly_tor.invariant_factors == poly_ext.invariant_factors == [[Fraction(-1), Fraction(1)]]
```

### Follow a spectral sequence

Build a finite rational `DoubleComplex` from horizontal and vertical boundary maps. `spectral_sequence()` gives the column-filtration spectral sequence of its total complex. Query a term with its outgoing differential and target bidegree, or use `dimension` to read page dimensions. Here the outgoing differential from bidegree $(2,0)$ first becomes nonzero on page 2.

```pycon
>>> from fractions import Fraction
>>> from symrs import topology as top
>>> outside, zero, identity = (0, 1, []), (1, 1, [0]), (1, 1, [1])
>>> double = top.DoubleComplex(
...     [[(outside, outside), (outside, zero)], [(zero, outside), (identity, identity)], [(identity, outside)]]
... )
>>> pages = double.spectral_sequence()
>>> term = pages.term(2, 2, 0)
>>> assert term is not None and term[1:] == ((1, 1, [Fraction(1)]), (0, 1))
>>> assert pages.stable_page == 3 and pages.dimension(3, 2, 0) == 0
```

## Module Map & Reference

| Workflow | Python entry points | Rust in `symrs-topology` |
| --- | --- | --- |
| Simplicial and cellular structures | `SimplicialComplex`, `CWComplex`, `CellularChains` | `complex` |
| Homology, cohomology and cup products | `integer_homology`, `field_cohomology`, `integer_cohomology_ring`, `field_cohomology_ring` | `homology`, `field` |
| Filtrations and diagram distances | `Filtration`, `persistent_homology`, `PersistentHomology` | `persistence` |
| Discrete gradient and Morse complex | `DiscreteMorseResult` | `morse` |
| Presentations and Van Kampen | `fundamental_group`, `van_kampen`, `simplicial_van_kampen` | `fundamental_group` |
| Chain maps, derived functors and pages | `ChainComplex`, `tor`, `ext`, `DoubleComplex`, `SpectralSequence` | `homological` |

[Python API reference](../reference/topology/index.md) · [Documentation Index](../README.md)
