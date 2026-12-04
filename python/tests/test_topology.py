"""Mathematical contracts of the native algebraic topology bindings."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
from symrs import topology as top


def test_sphere_boundaries_star_link_and_subdivision() -> None:
    sphere = top.SimplicialComplex.sphere(2)
    assert sphere.dimension == 2
    assert sphere.f_vector == [4, 6, 4]
    assert sphere.euler_characteristic() == 2
    assert sphere.link([0]).f_vector == [3, 3]
    assert sphere.star([0]).f_vector == [4, 6, 3]
    assert sphere.barycentric_subdivision().euler_characteristic() == 2
    d1 = sphere.boundary_matrix(1)
    d2 = sphere.boundary_matrix(2)
    assert d1 is not None and d2 is not None
    assert d1[:2] == (4, 6) and d2[:2] == (6, 4)
    assert all(
        sum(d1[2][row * 6 + k] * d2[2][k * 4 + col] for k in range(6)) == 0
        for row in range(4)
        for col in range(4)
    )
    assert top.integer_homology(sphere, 2).betti == 1
    svg = sphere._repr_svg_()
    assert "<svg" in svg and "1-skeleton" in svg


def test_integral_and_field_coefficients_distinguish_torsion() -> None:
    rp2 = top.SimplicialComplex.real_projective_plane()
    h1 = top.integer_homology(rp2, 1)
    assert (h1.betti, h1.torsion) == (0, [2])
    assert top.integer_cohomology(rp2, 2).torsion == [2]
    assert top.field_homology(rp2, 1) == 0
    assert top.field_homology(rp2, 1, prime=2) == 1
    assert top.field_cohomology(rp2, 2, prime=2) == 1
    assert top.field_cohomology(rp2, 2, prime=3) == 0
    assert "2" in h1._repr_latex_()

    klein = top.SimplicialComplex.klein_bottle()
    klein_h1 = top.integer_homology(klein, 1)
    assert (klein_h1.betti, klein_h1.torsion) == (1, [2])
    with pytest.raises(ValueError, match="prime"):
        top.field_homology(rp2, 1, prime=4)


def test_cup_product_detects_orientation_and_mod_two_square() -> None:
    torus = top.SimplicialComplex.torus()
    ring = top.integer_cohomology_ring(torus)
    assert [ring.generator_count(d) for d in range(3)] == [1, 2, 1]
    ab = ring.product(1, 0, 1, 1)
    ba = ring.product(1, 1, 1, 0)
    assert len(ab) == 1 and abs(ab[0]) == 1
    assert ba == [-ab[0]]
    assert ring.product(1, 0, 1, 0) == [0]
    assert "cup product" in ring._repr_html_()

    rp2 = top.SimplicialComplex.real_projective_plane()
    mod2 = top.field_cohomology_ring(rp2, prime=2)
    assert mod2.product(1, 0, 1, 0) == [1]
    with pytest.raises(IndexError, match="generator"):
        mod2.product(1, 1, 1, 0)


def test_cw_projective_plane_attaching_map_and_fundamental_group() -> None:
    chains = top.CellularChains([1, 1, 1], [(1, 1, [0]), (1, 1, [2])])
    cw = top.CWComplex.with_attaching_words(chains, [[0, 0]], [[(0, False), (0, False)]])
    presentation = top.fundamental_group(cw)

    assert chains.cell_counts == [1, 1, 1]
    assert presentation.generator_count == 1
    assert len(presentation.relators) == 1
    assert top.integer_homology(cw, 1) == presentation.abelianization()
    assert presentation.abelianization().torsion == [2]
    assert "CW complex" in cw._repr_html_()
    assert "langle" in presentation._repr_latex_()
    with pytest.raises(ValueError, match="attaching"):
        top.CWComplex.with_attaching_words(chains, [[0, 0]], [[(0, False)]])


def test_van_kampen_of_two_loops_wedged_at_a_vertex() -> None:
    left = top.SimplicialComplex([[0, 1], [1, 2], [2, 0]])
    right = top.SimplicialComplex([[0, 3], [3, 4], [4, 0]])
    common = top.SimplicialComplex([[0]])

    joined = top.simplicial_van_kampen(left, right, common).simplify()
    assert joined.generator_count == 2
    assert joined.relators == []
    assert joined.abelianization().betti == 2

    cyclic = top.FundamentalGroup(1, [])
    amalgamated = top.van_kampen(cyclic, cyclic, [[(0, False)]], [[(0, False)]])
    assert amalgamated.simplify().generator_count == 1


def test_rips_square_barcode_distances_and_display() -> None:
    points = [[0, 0], [1, 0], [1, 1], [0, 1]]
    filtration = top.Filtration.vietoris_rips(points, max_dimension=2, max_diameter=2)
    diagram = top.persistent_homology(filtration, prime=3)

    assert diagram == top.persistent_homology(filtration, prime=3, clearing=False)
    assert diagram.barcode(1) == [(1, 1.0, math.sqrt(2))]
    assert diagram.barcode(0).count((0, 0.0, None)) == 1
    assert diagram.bottleneck_distance(diagram) == 0
    assert diagram.wasserstein_distance(diagram) == 0
    assert "<svg" in diagram._repr_svg_()
    assert "Persistence barcode" in diagram._repr_html_()
    assert "Simplicial filtration" in filtration._repr_html_()


def test_persistence_matches_diagonal_and_rejects_malformed_input() -> None:
    one_bar = top.PersistentHomology([(1, 0.0, 2.0)])
    empty = top.PersistentHomology([])
    essential = top.PersistentHomology([(1, 0.0, None)])
    assert one_bar.bottleneck_distance(empty) == 1
    assert one_bar.wasserstein_distance(empty, order=1) == 1
    assert math.isinf(essential.bottleneck_distance(empty))
    with pytest.raises(ValueError, match="order"):
        one_bar.wasserstein_distance(empty, order=0.5)
    with pytest.raises(ValueError, match="filtration"):
        top.Filtration([([1, 2], 0.0)])


def test_discrete_morse_gradient_reduces_a_simplex() -> None:
    triangle = top.SimplicialComplex([[0, 1, 2]])
    matching = top.DiscreteMorseResult.greedy(triangle)
    assert len(matching.pairs) == 3
    assert len(matching.critical_cells(0)) == 1
    assert matching.critical_cells(1) == []
    assert matching.verifies_homology()
    assert top.integer_homology(matching.morse_complex(), 0).betti == 1
    assert "Critical cells" in matching._repr_html_()
    with pytest.raises(ValueError, match="Morse pairs"):
        top.DiscreteMorseResult(triangle, [((0, 0), (2, 0))])


def test_chain_map_cone_and_derived_functors() -> None:
    complex_ = top.ChainComplex([1], [])
    multiplication = [(1, 1, [6])]
    cone = complex_.mapping_cone(complex_, multiplication)
    assert cone.dimensions == [1, 1]
    assert cone.homology(0).invariant_factors == [6]
    assert cone.homology(1).free_rank == 0
    assert complex_.induced_map(complex_, multiplication, 0) == (1, 1, [6])
    assert complex_.cone_sequence_is_exact(complex_, multiplication)
    assert "longrightarrow" in cone._repr_latex_()
    assert top.tor(1, (1, 1, [4]), (1, 1, [6])).invariant_factors == [2]
    assert top.ext(1, (1, 1, [4]), (1, 0, [])).invariant_factors == [4]
    assert top.ext(2, (1, 1, [4]), (1, 0, [])).invariant_factors == []
    polynomial_tor = top.tor_polynomial(1, (1, 1, [[-1, 1]]), (1, 1, [[-1, 0, 1]]))
    assert polynomial_tor.ring == "Q[x]"
    assert polynomial_tor.invariant_factors == [[Fraction(-1), Fraction(1)]]
    assert "Torsion invariant factors" in polynomial_tor._repr_html_()
    with pytest.raises(ValueError, match="composite"):
        top.ChainComplex([1, 1, 1], [(1, 1, [1]), (1, 1, [1])])


def test_double_complex_nonzero_second_spectral_differential() -> None:
    out = (0, 1, [])
    zero = (1, 1, [0])
    identity = (1, 1, [1])
    double = top.DoubleComplex(
        [[(out, out), (out, zero)], [(zero, out), (identity, identity)], [(identity, out)]]
    )
    sequence = double.spectral_sequence()
    assert sequence.stable_page == 3
    d1 = sequence.term(1, 2, 0)
    d2 = sequence.term(2, 2, 0)
    assert d1 is not None and d2 is not None
    assert d1[1][0] == 0
    assert d2[1] == (1, 1, [Fraction(1)])
    assert d2[2] == (0, 1)
    assert sequence.dimension(3, 2, 0) == sequence.dimension(3, 0, 1) == 0
    assert sum(sequence.dimension(3, p, 2 - p) for p in range(3)) == double.total_betti(2)
    assert "Spectral sequence" in sequence._repr_html_()
    assert "Rational double complex" in double._repr_html_()
