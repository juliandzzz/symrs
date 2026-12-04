use super::*;

#[test]
fn rejects_invalid_hull_input() {
    assert_eq!(
        LatticePolytope::new(Vec::<Vec<i64>>::new()),
        Err(PolytopeError::EmptyInput)
    );
    assert_eq!(
        LatticePolytope::new([[0; 5]]),
        Err(PolytopeError::UnsupportedDimension(5))
    );
    assert_eq!(
        LatticePolytope::new([vec![0, 0], vec![1]]),
        Err(PolytopeError::InconsistentDimension {
            point: 1,
            expected: 2,
            found: 1
        })
    );
    assert_eq!(
        LatticePolytope::new([[0, 0], [1, 1], [2, 2], [1, 1]]),
        Err(PolytopeError::NotFullDimensional)
    );
}

#[test]
fn zero_dimensional_polytope_is_a_self_dual_point() {
    let point = LatticePolytope::new([[] as [i64; 0], []]).expect("zero-dimensional hull");
    assert_eq!(point.dimension(), 0);
    assert_eq!(point.vertices(), &[Vec::<BigInt>::new()]);
    assert!(point.facets().is_empty());
    assert!(point.is_reflexive());
    assert_eq!(point.polar_dual().expect("zero-dimensional polar"), point);
    assert_eq!(
        point.polar_vertices().expect("polar vertices"),
        vec![Vec::<BigRational>::new()]
    );
    assert_eq!(point.lattice_points(), vec![Vec::<BigInt>::new()]);
    let faces = point.faces();
    assert_eq!(faces.len(), 1);
    assert_eq!(faces[0].dimension(), 0);
    assert!(faces[0].active_facets().is_empty());
    assert_eq!(faces[0].interior_lattice_points(), point.vertices());
}

#[test]
fn hull_is_canonical_and_facets_are_primitive_supporting_planes() {
    let hull = LatticePolytope::new([[1, 1], [-1, 1], [1, -1], [0, -1], [0, 0], [-1, -1], [1, 1]])
        .expect("a square hull");
    let square =
        LatticePolytope::new([[-1, -1], [-1, 1], [1, -1], [1, 1]]).expect("square corners");
    assert_eq!(hull, square);
    assert_eq!(hull.dimension(), 2);
    assert_eq!(
        hull.vertices(),
        &integer_points([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    );
    assert_eq!(hull.facets().len(), 4);
    assert_eq!(
        hull.facets().iter().map(Facet::normal).collect::<Vec<_>>(),
        integer_points([[-1, 0], [0, -1], [0, 1], [1, 0]])
    );
    assert!(
        hull.facets()
            .iter()
            .all(|facet| facet.offset() == &BigInt::from(-1))
    );
    assert!(hull.is_reflexive());
    let outside = integers([1, 2]);
    assert!(hull.facets()[0].contains(&outside));
    assert!(!hull.contains(&outside));
    assert!(!hull.facets()[0].contains(&integers([1])));
    assert!(!hull.contains(&integers([1])));
    assert_eq!(
        hull.calabi_yau_invariants(),
        Err(PolytopeError::UnsupportedHypersurfaceDimension(2))
    );
}

#[test]
fn polar_respects_origin_and_lattice_requirements() {
    let interval = LatticePolytope::new([[-2], [1]]).expect("a nonreflexive interval");
    assert!(!interval.is_reflexive());
    assert_eq!(
        interval.lattice_points(),
        integer_points([[-2], [-1], [0], [1]])
    );
    assert_eq!(
        interval.polar_vertices().expect("bounded rational polar"),
        vec![
            vec![BigRational::from_integer((-1).into())],
            vec![BigRational::new(1.into(), 2.into())],
        ]
    );
    assert_eq!(interval.polar_dual(), Err(PolytopeError::NotReflexive));
    for lower in [0, 1] {
        let displaced = LatticePolytope::new([[lower], [2]]).expect("a displaced interval");
        assert!(!displaced.is_reflexive());
        assert_eq!(
            displaced.polar_vertices(),
            Err(PolytopeError::OriginNotInterior)
        );
    }
    let symmetric = LatticePolytope::new([[-1], [1]]).expect("the reflexive interval");
    assert_eq!(symmetric.polar_dual().expect("integral polar"), symmetric);
}

#[test]
fn lattice_enumeration_is_exact_beyond_machine_integer_coordinates() {
    let shift = BigInt::one() << 150usize;
    let translate = |[x, y]: [i32; 2]| vec![&shift + x, y - &shift];
    let triangle =
        LatticePolytope::new([[0, 0], [1, 3], [3, 1]].map(translate)).expect("triangle hull");
    assert_eq!(
        triangle.lattice_points(),
        [[0, 0], [1, 1], [1, 2], [1, 3], [2, 1], [2, 2], [3, 1]].map(translate)
    );
    let faces = triangle.faces();
    assert_eq!(faces.len(), 7);
    assert_eq!(faces[0].dimension(), 2);
    assert_eq!(
        faces[0].interior_lattice_points(),
        &[[1, 1], [1, 2], [2, 1]].map(translate)
    );
    assert!(
        faces
            .iter()
            .any(|face| face.dimension() == 1
                && face.interior_lattice_points() == [translate([2, 2])])
    );
}

#[test]
fn face_partition_handles_nonsimple_vertices_and_empty_relative_interiors() {
    let octahedron = LatticePolytope::new([
        [-1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
    ])
    .expect("an octahedron");
    let faces = octahedron.faces();
    let dimensions = |dimension| {
        faces
            .iter()
            .filter(move |face| face.dimension() == dimension)
    };
    assert_eq!(faces.len(), 27);
    assert_eq!(dimensions(0).count(), 6);
    assert_eq!(dimensions(1).count(), 12);
    assert_eq!(dimensions(2).count(), 8);
    assert_eq!(dimensions(3).count(), 1);
    assert!(
        dimensions(0).all(
            |face| face.active_facets().len() == 4 && face.interior_lattice_points().len() == 1
        )
    );
    assert!(
        dimensions(1).all(
            |face| face.active_facets().len() == 2 && face.interior_lattice_points().is_empty()
        )
    );
    assert!(
        dimensions(2).all(
            |face| face.active_facets().len() == 1 && face.interior_lattice_points().is_empty()
        )
    );
    assert_eq!(
        faces[0].interior_lattice_points(),
        &integer_points([[0, 0, 0]])
    );
    assert_eq!(
        faces
            .iter()
            .map(|face| face.interior_lattice_points().len())
            .sum::<usize>(),
        octahedron.lattice_points().len()
    );
    let points = octahedron.lattice_points();
    for face in &faces {
        let expected = points
            .iter()
            .filter(|point| {
                (0..octahedron.facets().len())
                    .filter(|&i| octahedron.facets()[i].contains(point))
                    .eq(face.active_facets().iter().copied())
            })
            .collect::<Vec<_>>();
        assert_eq!(
            face.interior_lattice_points().iter().collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn quintic_and_mirror_have_reversed_hodge_numbers() {
    let rays = LatticePolytope::new([
        [-1, -1, -1, -1],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
    ])
    .expect("the fan simplex of projective four-space");
    let newton = rays.polar_dual().expect("the quintic Newton simplex");
    assert_eq!(newton.lattice_points().len(), 126);
    assert_eq!(rays.lattice_points().len(), 6);
    assert_eq!(newton.polar_dual().expect("the polar of the polar"), rays);
    assert_eq!(
        LatticePolytope::new(newton.vertices().to_vec()).expect("reconstructed hull"),
        newton
    );
    assert_invariants(&newton, 1, 101, -200);
    assert_invariants(&rays, 101, 1, 200);
}

#[test]
fn weighted_octic_has_hodge_numbers_two_and_eighty_six() {
    // The rays satisfy v0 + v1 + 2*v2 + 2*v3 + 2*v4 = 0.
    let rays = LatticePolytope::new([
        [-1, -2, -2, -2],
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])
    .expect("the weighted projective fan simplex");
    let newton = rays
        .polar_dual()
        .expect("the weighted octic Newton simplex");
    assert_eq!(newton.lattice_points().len(), 105);
    assert_invariants(&newton, 2, 86, -168);
}

#[test]
fn bicubic_in_product_of_projective_planes() {
    let newton = product_of_polygons([[-1, -1], [-1, 2], [2, -1]]);
    assert_eq!(newton.lattice_points().len(), 100);
    assert_invariants(&newton, 2, 83, -162);
}

#[test]
fn batyrev_includes_dual_edge_corrections() {
    // Each of the eight vertex-times-diamond ridges has one relative-interior
    // point; its dual edge in a square has lattice length two.
    let newton = product_of_polygons([[-1, 0], [0, -1], [0, 1], [1, 0]]);
    assert_eq!(newton.lattice_points().len(), 25);
    assert_invariants(&newton, 12, 28, -32);
    assert_invariants(&newton.polar_dual().expect("reflexive product"), 28, 12, 32);
}

#[test]
fn reflexive_k3_invariants_require_reflexivity() {
    let rays = LatticePolytope::new([[-1, -1, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
        .expect("the fan simplex of projective three-space");
    let newton = rays.polar_dual().expect("the quartic Newton simplex");
    assert_eq!(newton.lattice_points().len(), 35);
    assert_invariants(&newton, 20, 0, 24);
    assert_invariants(&rays, 20, 0, 24);
    let nonreflexive = LatticePolytope::new([[-2, -2, -2], [0, 0, 2], [0, 2, 0], [2, 0, 0]])
        .expect("dilated simplex");
    assert_eq!(
        nonreflexive.calabi_yau_invariants(),
        Err(PolytopeError::NotReflexive)
    );
}

fn integers<const D: usize>(point: [i32; D]) -> Vec<BigInt> {
    point.into_iter().map(BigInt::from).collect()
}

fn integer_points<const D: usize, const N: usize>(points: [[i32; D]; N]) -> Vec<Vec<BigInt>> {
    points.into_iter().map(integers).collect()
}

fn product_of_polygons<const N: usize>(vertices: [[i32; 2]; N]) -> LatticePolytope {
    LatticePolytope::new(
        vertices
            .into_iter()
            .flat_map(|[x, y]| vertices.into_iter().map(move |[z, w]| [x, y, z, w])),
    )
    .expect("product of reflexive polygons")
}

fn assert_invariants(polytope: &LatticePolytope, h11: i32, h21: i32, euler: i32) {
    assert!(polytope.is_reflexive());
    let invariants = polytope
        .calabi_yau_invariants()
        .expect("reflexive hypersurface invariants");
    assert_eq!(invariants.h11(), &BigInt::from(h11));
    assert_eq!(invariants.h21(), &BigInt::from(h21));
    assert_eq!(invariants.euler_characteristic(), &BigInt::from(euler));
}
