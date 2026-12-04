use super::*;

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn fan(weights: [i64; 4]) -> StarTriangulation {
    // The omitted first weight is one. The other four coordinate rays
    // form the standard lattice basis.
    let vertices = vec![
        weights.map(|w| -w),
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ];
    let polytope = LatticePolytope::new(vertices).unwrap();
    StarTriangulation::regular(&polytope).unwrap()
}

fn divisor(fan: &StarTriangulation, ray: [i64; 4]) -> Vec<BigInt> {
    let coordinates = ray.map(BigInt::from);
    assert!(fan.rays().iter().any(|v| v.as_slice() == coordinates));
    fan.rays()
        .iter()
        .map(|r| BigInt::from(r.as_slice() == coordinates))
        .collect()
}

#[test]
fn quintic_intersection_and_chern_class() {
    let fan = fan([1, 1, 1, 1]);
    assert_eq!(fan.maximal_cones().len(), 5);
    assert_eq!(fan.stanley_reisner_generators(), [vec![0, 1, 2, 3, 4]]);
    assert_eq!(fan.mori_cone_generators(), [vec![BigInt::one(); 5]]);
    let h = divisor(&fan, [1, 0, 0, 0]);
    let x = fan.calabi_yau_threefold().unwrap();
    assert_eq!(x.triple_intersection(&h, &h, &h).unwrap(), integer(5));
    assert_eq!(x.second_chern_pairing(&h).unwrap(), integer(50));
    assert_eq!(
        x.second_chern_pairing(&[]),
        Err(ToricError::DivisorLength {
            expected: 5,
            actual: 0
        })
    );
}

#[test]
fn resolved_octic_intersection_ring() {
    let fan = fan([1, 2, 2, 2]);
    assert_eq!(fan.rays().len(), 6);
    assert_eq!(fan.maximal_cones().len(), 8);
    let stanley_reisner = fan.stanley_reisner_generators();
    assert_eq!(
        stanley_reisner
            .iter()
            .map(Vec::len)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([2, 4])
    );
    assert_eq!(stanley_reisner.len(), 2);
    // The original weighted-projective relation is the sum of the
    // exceptional wall relation and twice the other extremal relation.
    let expected = [[0, 1, 1, 1, 1, 0], [1, -2, 0, 0, 0, 1], [1, 0, 2, 2, 2, 1]]
        .map(|relation| relation.into_iter().map(BigInt::from).collect::<Vec<_>>());
    assert_eq!(fan.mori_cone_generators(), expected);
    // H is the class of a weight-two coordinate; L is the class of
    // either weight-one coordinate on the crepant resolution.
    let h = divisor(&fan, [0, 1, 0, 0]);
    let l = divisor(&fan, [1, 0, 0, 0]);
    let x = fan.calabi_yau_threefold().unwrap();
    assert_eq!(x.triple_intersection(&h, &h, &h).unwrap(), integer(8));
    assert_eq!(x.triple_intersection(&h, &h, &l).unwrap(), integer(4));
    assert_eq!(x.triple_intersection(&h, &l, &l).unwrap(), integer(0));
    assert_eq!(x.triple_intersection(&l, &l, &l).unwrap(), integer(0));
    assert_eq!(x.second_chern_pairing(&h).unwrap(), integer(56));
    assert_eq!(x.second_chern_pairing(&l).unwrap(), integer(24));
    let principal: Vec<_> = fan.rays().iter().map(|r| r[1].clone()).collect();
    assert_eq!(
        x.triple_intersection(&principal, &h, &l).unwrap(),
        integer(0)
    );
    assert_eq!(x.second_chern_pairing(&principal).unwrap(), integer(0));
}

#[test]
fn sextic_avoids_the_singular_ambient_point() {
    let fan = fan([1, 1, 1, 2]);
    assert!(fan.cones.iter().any(|cone| !cone.index.is_one()));
    let h = divisor(&fan, [1, 0, 0, 0]);
    let x = fan.calabi_yau_threefold().unwrap();
    assert_eq!(x.triple_intersection(&h, &h, &h).unwrap(), integer(3));
    assert_eq!(x.second_chern_pairing(&h).unwrap(), integer(42));
}

#[test]
fn lifting_triangulates_tied_facets_consistently() {
    let mut vertices = Vec::new();
    for x in [-1, 1] {
        for y in [-1, 1] {
            for z in [-1, 1] {
                vertices.push(vec![x, y, z]);
            }
        }
    }
    let cube = LatticePolytope::new(vertices).unwrap();
    let fan = StarTriangulation::regular(&cube).unwrap();
    assert_eq!(fan.rays().len(), 26);
    assert_eq!(fan.maximal_cones().len(), 48);
    assert_eq!(
        fan.faces().iter().filter(|face| face.len() == 2).count(),
        72
    );
    assert!(fan.cones.iter().all(|cone| cone.index.is_one()));
    assert!(matches!(
        fan.calabi_yau_threefold(),
        Err(ToricError::NotFourDimensional)
    ));
    assert!(matches!(
        StarTriangulation::with_lifting_weights(&cube, &[]),
        Err(ToricError::InvalidLiftingWeights)
    ));
}

#[test]
fn point_polytope_has_one_zero_cone() {
    let point = LatticePolytope::new([[] as [i64; 0]]).unwrap();
    let fan = StarTriangulation::regular(&point).unwrap();
    assert!(fan.rays().is_empty());
    assert_eq!(fan.maximal_cones().collect::<Vec<_>>(), [&[] as &[usize]]);
    assert!(fan.stanley_reisner_generators().is_empty());
    assert!(fan.mori_cone_generators().is_empty());
}

#[test]
fn large_facet_triangulations_are_deterministic() {
    let polytope =
        LatticePolytope::new([[-1, -1, -1], [5, -1, -1], [-1, 5, -1], [-1, -1, 1]]).unwrap();
    let make_fan = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| StarTriangulation::regular(&polytope).unwrap())
    };
    let serial = make_fan(1);
    let parallel = make_fan(3);
    assert_eq!(parallel.rays(), serial.rays());
    assert_eq!(parallel.rays().len(), 38);
    assert_eq!(parallel.maximal_cones().len(), 72);
    assert!(parallel.maximal_cones().eq(serial.maximal_cones()));
}
