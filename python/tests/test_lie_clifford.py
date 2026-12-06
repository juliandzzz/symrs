"""Integration tests for exact Lie representations and geometric algebra."""

from fractions import Fraction

import pytest
from symrs import E, Expression, S
from symrs.clifford import Cga3d, MetricSignature, Multivector, Pga3d
from symrs.lie import (
    Irrep,
    RegularEmbedding,
    SimpleLieAlgebra,
    branching_rule,
    tensor_product,
)


def test_cartan_data_distinguish_root_coordinates_from_dynkin_labels():
    algebra = SimpleLieAlgebra.A(2)
    assert algebra == SimpleLieAlgebra("A2")
    assert algebra.cartan_matrix == [[2, -1], [-1, 2]]
    assert algebra.weyl_vector == [1, 1]
    assert algebra.dimension == 8
    assert {tuple(root.simple_coordinates) for root in algebra.positive_roots} == {
        (1, 0),
        (0, 1),
        (1, 1),
    }
    assert any(root.dynkin_labels == [2, -1] for root in algebra.positive_roots)
    assert len(SimpleLieAlgebra.E8().positive_roots) == 120


def test_su2_tensor_square_and_normalized_invariants():
    algebra = SimpleLieAlgebra.A(1)
    fundamental = Irrep.fundamental(algebra, 0)

    assert fundamental.dimension == 2
    assert fundamental.casimir == Fraction(3, 2)
    assert fundamental.dynkin_index == 1
    assert fundamental.weight_multiplicities() == {(1,): 1, (-1,): 1}
    assert {
        tuple(irrep.highest_weight): mult
        for irrep, mult in tensor_product(fundamental, fundamental)
    } == {
        (2,): 1,
        (0,): 1,
    }
    assert Irrep.adjoint(algebra).dimension == 3


@pytest.mark.parametrize(
    ("algebra", "embedding", "decomposition"),
    [
        (SimpleLieAlgebra.A(4), RegularEmbedding.su5_to_sm(), {(2, -3), (3, 2)}),
        (SimpleLieAlgebra.D(5), RegularEmbedding.so10_to_su5(), {(5, -2), (5, 2)}),
        (SimpleLieAlgebra.E6(), RegularEmbedding.e6_to_so10(), {(1, 4), (10, -2), (16, 1)}),
    ],
)
def test_regular_branching_retains_charges_and_dimension(algebra, embedding, decomposition):
    defining = Irrep.fundamental(algebra, 0)
    summands = branching_rule(defining, embedding)

    assert {(part.dimension, part.charges[0]) for part in summands} == decomposition
    assert sum(part.dimension * part.multiplicity for part in summands) == defining.dimension


def test_custom_regular_embedding_agrees_with_its_projected_weights():
    source = SimpleLieAlgebra.A(2)
    embedding = RegularEmbedding(source, [SimpleLieAlgebra.A(1)], [[1, 1], [1, -1]])
    components = branching_rule(Irrep.fundamental(source, 0), embedding)
    assert {(tuple(part.factors[0].highest_weight), part.charges[0]) for part in components} == {
        ((0,), -2),
        ((1,), 1),
    }


def test_mismatched_lie_algebras_raise_value_error():
    with pytest.raises(ValueError):
        tensor_product(Irrep.adjoint(SimpleLieAlgebra.A(1)), Irrep.adjoint(SimpleLieAlgebra.A(2)))


def test_clifford_grade_products_and_exact_expression_coefficients():
    signature = MetricSignature.euclidean(3)
    e1 = Multivector.basis_vector(signature, 0)
    e2 = Multivector.basis_vector(signature, 1)
    area = e1.outer_product(e2)
    symbolic = Multivector(signature, [(1, "x/2"), (2, Fraction(2, 3))])

    assert e1 * e2 == area
    assert (e2 * e1)[3] == -1
    assert e1.inner_product(e2).is_zero()
    assert e1.left_contraction(area) == e2
    assert area.right_contraction(e2) == e1
    assert area.grade(2) == area and area.grade(1).is_zero()
    assert area.reverse()[3] == -1
    assert area.dual().undual() == area
    assert area.inverse() * area == Multivector.scalar(signature, 1)
    assert isinstance(symbolic[1], Expression)
    assert symbolic[1] == S("x") / 2
    assert symbolic[2] == E("2/3")


def test_rotor_exposes_symbolic_half_angle_coefficients():
    signature = MetricSignature.euclidean(3)
    plane = Multivector.basis_blade(signature, 3)
    rotor = plane.rotor("theta")

    assert rotor[0] == E("cos(theta/2)")
    assert rotor[3] == E("-sin(theta/2)")
    assert plane.rotor(0).sandwich(plane).simplified() == plane


def test_projective_meet_join_and_translation():
    yz = Pga3d.plane((1, 0, 0), 0)
    xz = Pga3d.plane((0, 1, 0), 0)
    xy = Pga3d.plane((0, 0, 1), 0)
    z_axis = Pga3d.meet(yz, xz)
    origin = Pga3d.meet(z_axis, xy)
    point = Pga3d.point((1, 1, 3))
    plane = Pga3d.join(z_axis, point)

    assert z_axis == Pga3d.line((0, 0, 0), (0, 0, 1)).scale(-1)
    assert Pga3d.point_coordinates(origin) == (0, 0, 0)
    assert plane.is_pure_grade(1) and not plane.is_zero()
    assert Pga3d.meet(plane, point).is_zero()
    assert Pga3d.point_coordinates(Pga3d.translator((2, -1, 4)).sandwich(point)) == (3, 0, 7)


def test_conformal_sphere_incidence_and_translation():
    point = Cga3d.point((1, 0, 0))
    sphere = Cga3d.sphere((0, 0, 0), 1)
    translation = Cga3d.translator((3, -2, 1))

    assert Cga3d.origin().scalar_product(Cga3d.infinity()) == -1
    assert point.norm_squared() == 0
    assert point.scalar_product(sphere) == 0
    assert Cga3d.origin().scalar_product(sphere) == E("1/2")
    assert translation.sandwich(point) == Cga3d.point((4, -2, 1))
    assert translation.sandwich(sphere) == Cga3d.sphere((3, -2, 1), 1)


def test_conformal_sphere_plane_meet_contains_shared_points():
    equator = [(1, 0, 0), (0, 1, 0), (-1, 0, 0)]
    plane = Cga3d.plane_through(equator)
    sphere = Cga3d.sphere_through([*equator, (0, 0, 1)])
    intersection = Cga3d.meet(sphere, plane)

    assert not intersection.is_zero()
    assert intersection.is_pure_grade(3)
    assert all(Cga3d.join(intersection, Cga3d.point(point)).is_zero() for point in equator)
    assert Cga3d.sphere((0, 0, 0), 1).metric_undual().metric_dual() == Cga3d.sphere((0, 0, 0), 1)


def test_spacetime_signs_null_inverse_and_coordinate_errors():
    sta = MetricSignature.sta()
    pga = MetricSignature.pga3d()
    assert [sta.basis_square(index) for index in range(sta.dimension)] == [1, -1, -1, -1]
    assert MetricSignature.cga3d().dimension == 5
    with pytest.raises(ValueError):
        Multivector.basis_vector(pga, 3).inverse()
    with pytest.raises(ValueError, match="exactly three coordinates"):
        Cga3d.point((1, 2))
    with pytest.raises(TypeError, match="non-text iterable"):
        Pga3d.point("xyz")
