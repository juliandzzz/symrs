"""Exact knot invariants and Steenrod/Adams Python delivery regressions."""

from collections import Counter

import pytest
from symrs import topology as top


def test_braid_artin_relation_and_markov_stabilization():
    left = top.BraidWord(3, [1, 2, 1])
    right = top.BraidWord(3, [2, 1, 2])
    assert left.equivalent(right)
    assert (left * left.inverse()).equivalent(top.BraidWord(3, []))
    assert left.strands == 3 and left.letters == [1, 2, 1]

    trefoil = top.BraidWord(2, [1, 1, 1])
    jones = top.jones_polynomial(trefoil.closure())
    assert top.jones_polynomial(trefoil.stabilize(-1).closure()) == jones
    assert top.jones_polynomial(trefoil.stabilize(1).closure()) == jones
    assert r"\sigma_{1}" in trefoil._repr_latex_()


def test_trefoil_and_mirror_have_distinct_jones_and_integral_two_torsion():
    right = top.BraidWord(2, [1, 1, 1]).closure()
    left = top.BraidWord(2, [-1, -1, -1]).closure()

    assert top.jones_polynomial(right) == {2: 1, 6: 1, 8: -1}
    assert top.jones_polynomial(left) == {-2: 1, -6: 1, -8: -1}
    assert right.crossing_count == 3 and right.writhe == 3
    assert left.writhe == -3 and left.free_circles == 0

    kh_right = top.khovanov_homology(right)
    kh_left = top.khovanov_homology(left)
    free_ranks = {(0, 1): 1, (0, 3): 1, (2, 5): 1, (3, 9): 1}
    assert {ij: group.betti for ij, group in kh_right.items() if group.betti} == free_ranks
    assert {(-i, -j): group.betti for (i, j), group in kh_left.items() if group.betti} == free_ranks
    assert {ij: group.torsion for ij, group in kh_right.items() if group.torsion} == {(3, 7): [2]}
    assert {ij: group.torsion for ij, group in kh_left.items() if group.torsion} == {(-2, -7): [2]}
    assert top.khovanov_homology(right, prime=3) == free_ranks
    assert top.khovanov_homology(right, prime=2) == free_ranks | {(2, 7): 1, (3, 7): 1}


def test_trefoil_exact_skein_polynomials_and_signed_pd_round_trip():
    trefoil = top.BraidWord(2, [1, 1, 1]).closure()
    diagram = top.LinkDiagram.from_pd(trefoil.pd_code(), free_circles=trefoil.free_circles)

    assert diagram.pd_code() == trefoil.pd_code()
    assert top.kauffman_bracket(diagram) == {-7: 1, -3: -1, 5: -1}
    assert top.alexander_conway_polynomial(diagram) == {-2: 1, 0: -1, 2: 1}
    assert top.alexander_conway_polynomial(diagram, conway=True) == {0: 1, 2: 1}
    assert top.homfly_pt_polynomial(diagram) == {(2, 0): 2, (2, 2): 1, (4, 0): -1}
    assert "Oriented planar diagram" in diagram._repr_html_()


def test_figure_eight_has_mirror_invariant_jones_and_mod2_khovanov():
    diagram = top.BraidWord(3, [1, -2, 1, -2]).closure()
    mirror = top.BraidWord(3, [-1, 2, -1, 2]).closure()
    expected = {-4: 1, -2: -1, 0: 1, 2: -1, 4: 1}
    assert top.jones_polynomial(diagram) == top.jones_polynomial(mirror) == expected

    ranks = diagram.khovanov().modular_homology(2)
    assert ranks == mirror.khovanov().modular_homology(2)
    assert ranks == {(-i, -j): rank for (i, j), rank in ranks.items()}
    assert sum(ranks.values()) == 10


@pytest.mark.parametrize(
    "strands,letters",
    [(1, []), (2, [1, 1]), (2, [1, 1, 1]), (2, [-1, -1, -1]), (3, [1, -2, 1, -2])],
)
def test_graded_euler_characteristic_categorifies_jones(strands: int, letters: list[int]):
    diagram = top.BraidWord(strands, letters).closure()
    complex_ = diagram.khovanov()
    jones_euler: Counter[int] = Counter()
    homology_euler: Counter[int] = Counter()

    for exponent, coefficient in top.jones_polynomial(diagram).items():
        # The Jones dictionary is in t^(1/2), whose signed lift is -q for links.
        coefficient *= -1 if exponent % 2 else 1
        jones_euler[exponent - 1] += coefficient
        jones_euler[exponent + 1] += coefficient
    for (i, j), group in complex_.integral_homology().items():
        homology_euler[j] += -group.betti if i % 2 else group.betti

    assert complex_.euler_characteristic() == {j: c for j, c in jones_euler.items() if c}
    assert complex_.euler_characteristic() == {j: c for j, c in homology_euler.items() if c}
    assert "graded Euler characteristic" in complex_._repr_html_()


def test_khovanov_differentials_preserve_quantum_degree_and_square_to_zero():
    complex_ = top.BraidWord(2, [1, 1, 1]).closure().khovanov()
    d0, d1 = complex_.differential(0, 3), complex_.differential(1, 3)
    assert d0 is not None and d1 is not None
    inner, sources, first = d0
    targets, columns, second = d1
    assert columns == inner
    assert not any(
        sum(second[r * inner + k] * first[k * sources + c] for k in range(inner))
        for r in range(targets)
        for c in range(sources)
    )


def test_adem_milnor_conversion_preserves_operations_and_cartan_coproduct():
    sq = top.Mod2Adem.sq
    assert sq(1) * sq(1) == top.Mod2Adem.zero()
    assert sq(1) * sq(2) == sq(3)
    assert (sq(2) * sq(2)).terms == [[3, 1]]
    assert top.Mod2Adem([2, 2]) == sq(2) * sq(2)
    assert sq(2).coproduct() == [([], [2]), ([1], [1]), ([2], [])]
    assert sq(3).to_milnor() == top.Mod2Milnor([3])
    assert top.Mod2Milnor([0, 1]).coproduct() == [([], [0, 1]), ([0, 1], [])]
    assert sq(2).to_milnor() * sq(2).to_milnor() == (sq(2) * sq(2)).to_milnor()
    assert (sq(1) + sq(2)).to_milnor().to_adem() == sq(1) + sq(2)
    for degree in range(10):
        assert all(x.to_milnor().to_adem() == x for x in top.Mod2Adem.basis(degree))
        assert all(x.to_adem().to_milnor() == x for x in top.Mod2Milnor.basis(degree))
    assert r"\mathrm{Sq}^{2}" in sq(2)._repr_latex_()


def test_odd_adem_bockstein_reduced_powers_and_cartan_coproduct():
    beta = top.OddAdem(3, [None])
    power = top.OddAdem(3, [1])
    assert beta * beta == top.OddAdem.zero(3)
    assert power * top.OddAdem.one(3) == power
    assert (power * power).terms == [([2], 2)]
    assert power * beta * power == top.OddAdem(3, [None, 2]) + top.OddAdem(3, [2, None])
    assert beta.coproduct() == [([], [None], 1), ([None], [], 1)]
    assert r"\beta" in beta._repr_latex_()


def test_adams_ext_sphere_classes_and_empty_stems():
    resolution = top.AdamsResolution.sphere(max_s=8, max_t=13)
    page = top.adams_ext(max_s=8, max_t=13)
    assert page == resolution.ext_dimensions()
    known_classes = {"h0": (1, 1), "h1": (1, 2), "h2": (1, 4), "h3": (1, 8), "c0": (3, 11)}
    assert {name: page[degree] for name, degree in known_classes.items()} == dict.fromkeys(
        known_classes, 1
    )
    assert all(resolution.dimension(s, s + stem) == 0 for s in range(9) for stem in (4, 5))
    assert all(resolution.dimension(s, s) == 1 for s in range(9))
    assert resolution.generator_degrees(1) == [1, 2, 4, 8]
    assert resolution.generator_degrees(9) is None
    assert resolution.differential(1, 0) == [(0, [1])]
    assert resolution.augmentation_target(0) == 0
    assert "Internal degree t" in resolution._repr_html_()


def test_adams_yoneda_operations_and_module_resolution():
    resolution = top.AdamsResolution.sphere(max_s=3, max_t=8)
    h0, h1 = (1, 1, [True]), (1, 2, [True])
    assert resolution.yoneda_product(h1, h1) == (2, 4, [True])
    assert resolution.yoneda_product(h0, h1) == (2, 3, [])

    eta = top.AdamsResolution.from_square_actions([0, 2], [(2, 0, 1)], max_s=3, max_t=8)
    assert eta.dimension(0, 0) == 1 and eta.dimension(0, 2) == 0
    assert resolution.yoneda_product(h0, (0, 0, [True]), target=eta) == (1, 1, [True])


def test_invalid_link_and_algebra_inputs_raise_value_error():
    with pytest.raises(ValueError, match="sign"):
        top.LinkDiagram.from_pd([(0, (0, 1, 2, 3))])
    with pytest.raises(ValueError, match="prime"):
        top.OddAdem(9, [])
    with pytest.raises(ValueError, match="prime"):
        top.khovanov_homology(top.BraidWord(1, []).closure(), prime=4)
    with pytest.raises(ValueError, match="bidegree"):
        top.AdamsResolution.sphere(max_s=1, max_t=2).dimension(2, 2)
