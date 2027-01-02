use num_rational::BigRational;
use num_traits::Signed;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionMatrix, Symbol};
use symrs_hep::baikov::{
    BaikovRepresentation, CriticalPointSystem, KinematicPoint, LandauError, LandauKind,
    LandauLimits, LandauLocus, LandauSingularity, MasterCountError, MasterCountLimits,
    count_lee_pomeransky_masters, count_lee_pomeransky_masters_with_limits, landau_singularities,
    landau_singularities_with_limits, lee_pomeransky_polynomial,
};
use symrs_hep::ibp::ScalarProduct;
use symrs_hep::{
    Expr, ExternalLeg, FeynmanGraph, IbpSystem, IntegralFamily, InternalEdge, Propagator,
    SeedBounds,
};

#[test]
fn bubble_baikov_determinant_cut_and_jacobian_are_exact() {
    let [s, m] = ["s", "m"].map(variable);
    let family = IntegralFamily::equal_mass_bubble(m.clone(), s.clone()).unwrap();
    let standard = BaikovRepresentation::from_family(&family).unwrap();
    let z = standard
        .coordinates()
        .iter()
        .cloned()
        .map(RationalFunction::variable)
        .collect::<Vec<_>>();
    let dot = mul(&sub(&sub(&z[1], &z[0]), &s), &rat(1, 2));
    let expected = sub(&mul(&s, &add(&z[0], &m)), &mul(&dot, &dot));
    assert_eq!(standard.polynomial(), &expected);
    assert_eq!(standard.external_gram(), &s);
    assert_eq!(standard.inverse_jacobian(), &rat(1, 2));
    let local = standard.loop_by_loop(None).unwrap();
    assert!(local.isps().is_empty());
    assert_gram_volume_identity(&local.stages()[0], &standard);
    assert_eq!(local.inverse_jacobian(), standard.inverse_jacobian());
    assert_eq!(
        poly(standard.polynomial_exponent().clone()),
        poly(half_difference("d", 3))
    );

    let cut = standard.maximal_cut(0b11).unwrap();
    assert_eq!(cut.active_coordinates(), standard.coordinates());
    assert!(cut.remaining_coordinates().is_empty());
    assert_eq!(cut.polynomial(), &mul(&s, &sub(&m, &mul(&s, &rat(1, 4)))));
    assert!(!cut.is_zero());
    let point = point(&[("m", 2, 1), ("s", 7, 5)]);
    assert_eq!(
        CriticalPointSystem::from_baikov(&cut, &point)
            .unwrap()
            .count()
            .unwrap(),
        1
    );
    let zero = BaikovRepresentation::from_family(&IntegralFamily::massless_bubble(s).unwrap())
        .unwrap()
        .maximal_cut(1)
        .unwrap();
    assert!(zero.is_scaleless());
    assert!(!zero.is_identically_zero());
    assert_eq!(
        CriticalPointSystem::from_baikov(&zero, &point)
            .unwrap()
            .count()
            .unwrap(),
        0
    );
    assert!(standard.maximal_cut(0b100).is_err());
}

#[test]
fn one_loop_triangle_and_box_match_the_squared_distance_gram() {
    let [s, t] = ["s", "t"].map(variable);
    let zero = RationalFunction::zero();
    let triangle = FeynmanGraph::massless_triangle(Expr::symbol("s"));
    let box_graph = FeynmanGraph::massless_box();
    let a = mul(&s, &rat(1, 2));
    let b = mul(&t, &rat(-1, 2));
    for (graph, channels, square_distances) in [
        (
            triangle,
            None,
            vec![vec![s.clone(), a.clone()], vec![a.clone(), zero.clone()]],
        ),
        (
            box_graph,
            Some([Expr::symbol("s"), Expr::symbol("t")]),
            vec![
                vec![zero.clone(), a.clone(), b.clone()],
                vec![a.clone(), s.clone(), a.clone()],
                vec![b, a.clone(), zero.clone()],
            ],
        ),
    ] {
        let gram = graph.external_gram(channels).unwrap();
        let standard = BaikovRepresentation::from_graph(&graph, gram, vec![], Symbol::new("d"))
            .unwrap()
            .unwrap();
        let determinant = det(square_distances.clone());
        assert_eq!(standard.external_gram(), &determinant);
        let z = standard
            .coordinates()
            .iter()
            .cloned()
            .map(RationalFunction::variable)
            .collect::<Vec<_>>();
        let mut row = vec![z[0].clone()];
        row.extend(
            square_distances
                .iter()
                .enumerate()
                .map(|(i, external)| mul(&sub(&sub(&z[i + 1], &z[0]), &external[i]), &rat(1, 2))),
        );
        let full = std::iter::once(row.clone())
            .chain(
                square_distances
                    .into_iter()
                    .enumerate()
                    .map(|(i, gram_row)| {
                        std::iter::once(row[i + 1].clone())
                            .chain(gram_row)
                            .collect()
                    }),
            )
            .collect();
        assert_eq!(standard.polynomial(), &det(full));
        let local = standard.loop_by_loop(None).unwrap();
        assert_eq!(local.stages().len(), 1);
        assert!(local.isps().is_empty());
        assert_gram_volume_identity(&local.stages()[0], &standard);
        let cut = standard.maximal_cut((1 << z.len()) - 1).unwrap();
        if z.len() == 3 {
            assert!(cut.is_identically_zero());
        } else {
            let st = mul(&s, &t);
            assert_eq!(cut.polynomial(), &mul(&mul(&st, &st), &rat(1, 16)));
        }
    }
}

#[test]
fn sunrise_loop_by_loop_uses_only_one_irreducible_scalar_product() {
    let family = sunrise_family(variable("m"), variable("s"), false);
    let standard = BaikovRepresentation::from_family(&family).unwrap();
    assert_eq!(standard.coordinates().len(), 5);
    let z = standard
        .coordinates()
        .iter()
        .cloned()
        .map(RationalFunction::variable)
        .collect::<Vec<_>>();
    let [m, s] = ["m", "s"].map(variable);
    let base = add(&z[1], &m);
    let q1q2 = add(
        &add(
            &mul(
                &sub(&sub(&sub(&sub(&z[2], &z[0]), &z[1]), &m), &s),
                &rat(1, 2),
            ),
            &z[3],
        ),
        &z[4],
    );
    assert_eq!(
        standard.polynomial(),
        &det(vec![
            vec![add(&z[0], &m), q1q2.clone(), z[3].clone()],
            vec![q1q2, base, z[4].clone()],
            vec![z[3].clone(), z[4].clone(), s.clone()],
        ])
    );
    assert_eq!(
        standard.inverse_jacobian().as_rational().unwrap().abs(),
        BigRational::new(1.into(), 2.into())
    );
    assert!(standard.loop_by_loop(Some(&[1, 1])).is_err());
    let local = standard.loop_by_loop(Some(&[0, 1])).unwrap();
    assert_eq!(local.propagator_lines(), &[0, 1, 2]);
    assert_eq!(local.isps().len(), 1);
    assert_eq!(
        local
            .stages()
            .iter()
            .map(|stage| stage.loop_index())
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert!(
        local
            .stages()
            .iter()
            .all(|stage| !stage.polynomial().is_zero() && !stage.gram().is_zero())
    );
    assert_eq!(local.stages()[0].directions().len(), 1);
    assert_eq!(local.stages()[1].directions().len(), 1);
    let u = RationalFunction::variable(local.coordinates()[3].clone());
    let r = sub(&sub(&z[2], &z[0]), &mul(&rat(2, 1), &u));
    let q2p = mul(&sub(&add(&add(&z[1], &m), &s), &r), &rat(1, 2));
    let [inner, outer] = local.stages() else {
        unreachable!()
    };
    assert_eq!(
        inner.directions(),
        &[vec![rat(0, 1), rat(1, 1), rat(-1, 1)]]
    );
    assert_eq!(inner.gram(), &r);
    assert_eq!(
        inner.polynomial(),
        &sub(&mul(&add(&z[0], &m), &r), &mul(&u, &u))
    );
    assert_eq!(outer.gram(), &s);
    assert_eq!(
        outer.polynomial(),
        &sub(&mul(&add(&z[1], &m), &s), &mul(&q2p, &q2p))
    );
    assert_eq!(local.inverse_jacobian(), &rat(-1, 2));
    let maximal = standard.maximal_cut(0b111).unwrap();
    let point = point(&[("m", 2, 1), ("s", 7, 5)]);
    assert_eq!(
        CriticalPointSystem::from_baikov(&maximal, &point)
            .unwrap()
            .count()
            .unwrap(),
        4
    );
}

#[test]
fn planar_double_box_stage_determinants_match_routed_gram_values() {
    let graph = FeynmanGraph::planar_double_box();
    let gram = graph
        .external_gram(Some([Expr::integer(7), Expr::integer(11)]))
        .unwrap();
    let family = graph
        .to_ibp_family(gram, vec![], Symbol::new("d"))
        .unwrap()
        .unwrap();
    let standard = BaikovRepresentation::from_family(&family).unwrap();
    let local = standard.loop_by_loop(None).unwrap();
    let values = [2, 3, 5, 7, 11, 13, 17, 19, 23].map(|v| rat(v, 1));
    assert_eq!(standard.coordinates().len(), values.len());
    assert_eq!(local.stages().len(), 2);
    assert!(local.coordinates().len() < values.len());
    let full_gram = (0..5)
        .map(|i| {
            (0..5)
                .map(|j| {
                    let (i, j) = (i.min(j), i.max(j));
                    let product = match (i, j) {
                        (0..=1, 0..=1) => ScalarProduct::loop_loop(i, j),
                        (0..=1, 2..=4) => ScalarProduct::loop_external(i, j - 2),
                        _ => return family.external_product(i - 2, j - 2).clone(),
                    };
                    let (row, shift) = family.scalar_product_expansion(product);
                    row.iter()
                        .zip(&values)
                        .fold(shift, |sum, (a, v)| add(&sum, &mul(a, v)))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for (edge, value) in graph.route_momenta().unwrap().edges().zip(&values) {
        let direction = edge
            .loop_coefficients()
            .iter()
            .chain(edge.external_coefficients())
            .map(|&coefficient| rat(i64::from(coefficient), 1))
            .collect::<Vec<_>>();
        assert_eq!(&bilinear(&full_gram, &direction, &direction), value);
    }
    assert_eq!(
        standard
            .polynomial()
            .substitute(
                &standard
                    .coordinates()
                    .iter()
                    .cloned()
                    .zip(values.iter().cloned())
                    .collect()
            )
            .unwrap(),
        det(full_gram.clone())
    );
    let loop_unit = |index| {
        (0..5)
            .map(|i| rat(i64::from(i == index), 1))
            .collect::<Vec<_>>()
    };
    let local_values = local
        .propagator_lines()
        .iter()
        .map(|&line| values[line].clone())
        .chain(
            local
                .isps()
                .iter()
                .map(|isp| bilinear(&full_gram, &loop_unit(isp.loop_index()), isp.direction())),
        );
    let assignments = local
        .coordinates()
        .iter()
        .cloned()
        .zip(local_values)
        .collect();
    let projected_gram = |directions: &[Vec<RationalFunction>]| {
        det(directions
            .iter()
            .map(|left| {
                directions
                    .iter()
                    .map(|right| bilinear(&full_gram, left, right))
                    .collect()
            })
            .collect())
    };
    for stage in local.stages() {
        let mut augmented = vec![loop_unit(stage.loop_index())];
        augmented.extend_from_slice(stage.directions());
        let gram_value = projected_gram(stage.directions());
        assert!(!gram_value.is_zero());
        assert_eq!(stage.gram().substitute(&assignments).unwrap(), gram_value);
        assert_eq!(
            stage.polynomial().substitute(&assignments).unwrap(),
            projected_gram(&augmented)
        );
    }
}

#[test]
fn exact_critical_scheme_counts_multiplicity_and_requires_finite_length() {
    let [x, y] = ["x", "y"].map(Symbol::new);
    let simple = |expression, coordinates: &[Symbol]| {
        CriticalPointSystem::from_polynomial(&poly(expression), coordinates, &KinematicPoint::new())
            .unwrap()
    };
    let x2 = Expr::pow(Expr::symbol("x"), 2).unwrap();
    let empty = simple(x2.clone(), std::slice::from_ref(&x));
    assert_eq!(empty.dimension().unwrap(), None);
    assert_eq!(empty.count().unwrap(), 0);
    let positive_dimensional = simple(Expr::add([x2, Expr::integer(1)]), &[x.clone(), y.clone()]);
    assert!(matches!(
        positive_dimensional.count(),
        Err(MasterCountError::PositiveDimensional)
    ));
    let cubic = |name| Expr::pow(Expr::symbol(name), 3).unwrap();
    let system = simple(
        Expr::add([cubic("x"), cubic("y"), Expr::integer(1)]),
        &[x, y],
    );
    assert_eq!(system.dimension().unwrap(), Some(0));
    assert_eq!(system.count().unwrap(), 4);
    assert_eq!(system.count_symmetry_invariants(&[vec![1, 0]]).unwrap(), 3);
    assert!(matches!(
        system.count_symmetry_invariants(&[vec![0, 0]]),
        Err(MasterCountError::InvalidPermutation(0))
    ));
}

#[test]
fn massive_box_adjacent_edges_have_a_critical_line_not_a_finite_count() {
    let symanzik = FeynmanGraph::massive_box(Expr::symbol("m"))
        .symanzik(channel)
        .unwrap();
    let sample = point(&[("m", 1, 1), ("s", 2, 1), ("t", 3, 1)]);
    let system = CriticalPointSystem::from_lee_pomeransky(&symanzik, 3, &sample).unwrap();
    assert_eq!(system.dimension().unwrap(), Some(1));
    assert!(matches!(
        system.count(),
        Err(MasterCountError::PositiveDimensional)
    ));
    assert!(matches!(
        count_lee_pomeransky_masters(&symanzik, &sample, &[]),
        Err(MasterCountError::PositiveDimensionalSector { .. })
    ));
}

#[test]
fn homogeneous_sectors_are_pruned_before_spending_the_family_budget() {
    let mut graph = FeynmanGraph::new();
    let vertex = graph.add_vertex();
    let limits = MasterCountLimits::default().with_max_sectors(0);
    for n in 1..=32 {
        graph
            .add_internal_edge(InternalEdge::new(vertex, vertex, Expr::integer(0)))
            .unwrap();
        if matches!(n, 16 | 17 | 32) {
            let symanzik = graph.symanzik(channel).unwrap();
            assert_eq!(
                count_lee_pomeransky_masters_with_limits(
                    &symanzik,
                    &KinematicPoint::new(),
                    &[],
                    limits
                )
                .unwrap(),
                0
            );
        }
    }
    let massive = FeynmanGraph::tadpole(Expr::integer(1))
        .symanzik(channel)
        .unwrap();
    assert!(matches!(
        count_lee_pomeransky_masters_with_limits(&massive, &KinematicPoint::new(), &[], limits),
        Err(MasterCountError::SectorBudget(0))
    ));
}

#[test]
fn lee_pomeransky_family_and_top_sector_counts_are_distinct() {
    let [s, m] = ["s", "m"].map(Expr::symbol);
    let sample = point(&[("m", 2, 1), ("s", 7, 5), ("t", 11, 3)]);
    for (graph, symmetries, top_count, family_count) in [
        (FeynmanGraph::tadpole(m.clone()), vec![], 1, 1),
        (FeynmanGraph::massless_bubble(s.clone()), vec![], 1, 1),
        (
            FeynmanGraph::equal_mass_bubble(m.clone(), s.clone()),
            vec![vec![1, 0]],
            1,
            2,
        ),
        (FeynmanGraph::massless_box(), vec![], 1, 3),
        (FeynmanGraph::massless_sunrise(s.clone()), vec![], 1, 1),
        (
            FeynmanGraph::massive_sunrise(m, s),
            vec![vec![1, 0, 2], vec![0, 2, 1]],
            4,
            3,
        ),
    ] {
        let symanzik = graph.symanzik(channel).unwrap();
        assert_eq!(
            lee_pomeransky_polynomial(&symanzik),
            symanzik.u().add(symanzik.f())
        );
        let top = CriticalPointSystem::from_lee_pomeransky(
            &symanzik,
            (1 << graph.internal_edge_count()) - 1,
            &sample,
        )
        .unwrap();
        assert_eq!(top.count().unwrap(), top_count);
        if top_count == 4 {
            assert_eq!(top.count_symmetry_invariants(&symmetries).unwrap(), 2);
            assert_eq!(
                count_lee_pomeransky_masters(&symanzik, &sample, &[]).unwrap(),
                7
            );
        }
        assert_eq!(
            count_lee_pomeransky_masters(&symanzik, &sample, &symmetries).unwrap(),
            family_count
        );
    }
}

#[test]
fn maximal_cut_counts_agree_with_exact_bubble_and_massless_sunrise_ibp() {
    let [m, s] = [rat(2, 1), rat(7, 5)];
    let sample = KinematicPoint::new();
    for (family, targets, top_mask) in [
        (
            IntegralFamily::equal_mass_bubble(m, s.clone()).unwrap(),
            vec![vec![2, 1], vec![1, 1], vec![1, 0]],
            0b11,
        ),
        (
            IntegralFamily::massless_sunrise(s).unwrap(),
            vec![vec![2, 1, 1, 0, 0], vec![1, 1, 1, 0, 0]],
            0b111,
        ),
    ] {
        let targets = targets
            .iter()
            .map(|powers| family.integral(powers).unwrap())
            .collect::<Vec<_>>();
        let result = IbpSystem::generate(&family, &targets, SeedBounds::new(2, 1))
            .unwrap()
            .reduce_direct(&targets)
            .unwrap();
        assert!(result.stats.certified);
        let representation = BaikovRepresentation::from_family(&family).unwrap();
        let cut = representation.maximal_cut(top_mask).unwrap();
        let exact = CriticalPointSystem::from_baikov(&cut, &sample)
            .unwrap()
            .count()
            .unwrap();
        assert_eq!(exact, 1);
        assert_eq!(
            result
                .masters
                .iter()
                .filter(|id| id.sector() == top_mask)
                .count(),
            exact
        );
    }
}

#[test]
fn equal_mass_sunrise_ibp_has_two_top_masters_and_one_tadpole_product() {
    let m = rat(2, 1);
    let s = rat(7, 5);
    let family = sunrise_family(m, s, true);
    let targets = [
        [1, 1, 1, 0, 0, 0],
        [2, 1, 1, 0, 0, 0],
        [3, 1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
    ]
    .map(|powers| family.integral(&powers).unwrap());
    let dimension = [(family.dimension(), rat(13, 3))].into_iter().collect();
    let reduction = IbpSystem::generate(&family, &targets, SeedBounds::new(1, 1))
        .unwrap()
        .reduce_direct_specialized(&targets, &dimension)
        .unwrap();
    assert!(reduction.stats.certified);
    assert_eq!(
        reduction
            .masters
            .iter()
            .filter(|id| id.sector() == 7)
            .count(),
        2
    );
    assert_eq!(reduction.masters.len(), 3);
    assert!(!reduction.masters.contains(&targets[2]));
}

#[test]
fn landau_limits_never_return_partial_projections() {
    let graph = FeynmanGraph::equal_mass_bubble(Expr::symbol("m"), Expr::symbol("s"));
    let symanzik = graph.symanzik(channel).unwrap();
    let solve = |limits| landau_singularities_with_limits(&symanzik, limits);
    let limits = LandauLimits::default();
    assert!(matches!(
        solve(limits.with_max_supports(2)),
        Err(LandauError::SupportLimit { .. })
    ));
    assert!(matches!(
        solve(limits.with_max_projections(1)),
        Err(LandauError::ProjectionLimit { support: 3, .. })
    ));
    assert!(matches!(
        solve(limits.with_timeout(Some(std::time::Duration::ZERO))),
        Err(LandauError::Timeout { .. })
    ));
    assert!(matches!(
        solve(limits.with_max_steps(0)),
        Err(LandauError::Projection { .. })
    ));
    // The two single-edge charts are identical, but each support must survive.
    let all = solve(limits.with_max_projections(3)).unwrap();
    for i in [0, 1] {
        assert_locus(&all, LandauKind::Subleading, &[i], Expr::symbol("m"));
    }
}

#[test]
fn nonplanar_massive_landau_projection() {
    let mut graph = FeynmanGraph::new();
    let vertices = [0; 6].map(|_| graph.add_vertex());
    for (a, b) in [(0, 2), (2, 1), (0, 3), (3, 1), (0, 4), (4, 5), (5, 1)] {
        graph
            .add_internal_edge(InternalEdge::new(
                vertices[a],
                vertices[b],
                Expr::integer(1),
            ))
            .unwrap();
    }
    for (i, label) in ["a", "b", "c", "d"].iter().enumerate() {
        graph
            .attach_external_leg(ExternalLeg::new(vertices[i + 2], *label, Expr::integer(0)))
            .unwrap();
    }
    let symanzik = graph
        .symanzik(
            |legs| match (legs[0].momentum_name(), legs[1].momentum_name()) {
                ("a", "b") | ("c", "d") => Expr::symbol("s"),
                ("a", "d") | ("b", "c") => Expr::integer(-3),
                ("a", "c") | ("b", "d") => Expr::add([Expr::integer(3), neg(Expr::symbol("s"))]),
                _ => unreachable!(),
            },
        )
        .unwrap();
    let start = std::time::Instant::now();
    let result = landau_singularities(&symanzik);
    eprintln!(
        "crossed Landau: {:?}, {:?}",
        start.elapsed(),
        result.as_ref().map(Vec::len)
    );
    let all = result.unwrap();
    let active = [0, 1, 2, 3, 4, 5, 6];
    let s = Expr::symbol("s");
    for (linear, constant) in [(-15, 12), (-21, 36), (3, 36)] {
        let threshold = Expr::add([
            Expr::mul([Expr::integer(4), square(s.clone())]),
            Expr::mul([Expr::integer(linear), s.clone()]),
            Expr::integer(constant),
        ]);
        assert_locus(&all, LandauKind::Leading, &active, threshold);
    }
    assert_locus(&all, LandauKind::SecondType, &active, s.clone());
    assert_locus(
        &all,
        LandauKind::SecondType,
        &active,
        Expr::add([s, Expr::integer(-3)]),
    );
}

#[test]
fn bubble_landau_loci_include_normal_and_pseudo_thresholds() {
    let [s, m, m1, m2] = ["s", "m", "m1", "m2"].map(Expr::symbol);
    let equal = loci(&FeynmanGraph::equal_mass_bubble(m.clone(), s.clone()));
    assert_locus(
        &equal,
        LandauKind::Leading,
        &[0, 1],
        Expr::add([s.clone(), Expr::mul([Expr::integer(-4), m])]),
    );
    assert_locus(&equal, LandauKind::SecondType, &[0, 1], s.clone());
    assert_eq!(
        equal
            .iter()
            .filter(|locus| locus.kind() == LandauKind::Leading)
            .count(),
        1
    );

    let unequal = loci(&FeynmanGraph::bubble(
        [square(m1.clone()), square(m2.clone())],
        s.clone(),
    ));
    for sign in [1, -1] {
        let threshold = square(Expr::add([
            m1.clone(),
            Expr::mul([Expr::integer(sign), m2.clone()]),
        ]));
        assert_locus(
            &unequal,
            LandauKind::Leading,
            &[0, 1],
            Expr::add([s.clone(), neg(threshold)]),
        );
    }
}

#[test]
fn massive_triangle_has_a_subleading_normal_and_leading_anomalous_threshold() {
    let [m, s, v] = ["m", "s", "v"].map(Expr::symbol);
    let mut triangle = FeynmanGraph::new();
    let vertices = [0, 1, 2].map(|_| triangle.add_vertex());
    for (i, invariant) in [v.clone(), s.clone(), v.clone()].into_iter().enumerate() {
        triangle
            .add_internal_edge(InternalEdge::new(
                vertices[i],
                vertices[(i + 1) % 3],
                m.clone(),
            ))
            .unwrap();
        triangle
            .attach_external_leg(ExternalLeg::new(vertices[i], format!("p{i}"), invariant))
            .unwrap();
    }
    let loci = loci(&triangle);
    assert_locus(
        &loci,
        LandauKind::Subleading,
        &[0, 1],
        Expr::add([s.clone(), Expr::mul([Expr::integer(-4), m.clone()])]),
    );
    assert_locus(
        &loci,
        LandauKind::Leading,
        &[0, 1, 2],
        Expr::add([
            Expr::mul([m.clone(), s]),
            Expr::mul([Expr::integer(-4), m, v.clone()]),
            square(v),
        ]),
    );
}

#[test]
fn massless_box_landau_sheets_include_the_second_type_gram_locus() {
    let [s, t] = ["s", "t"].map(Expr::symbol);
    let loci = loci(&FeynmanGraph::massless_box());
    assert_locus(&loci, LandauKind::Subleading, &[0, 2], s.clone());
    assert_locus(&loci, LandauKind::Subleading, &[1, 3], t.clone());
    assert_locus(
        &loci,
        LandauKind::SecondType,
        &[0, 1, 2, 3],
        Expr::add([s, t]),
    );
    let leading = loci
        .iter()
        .filter(|entry| entry.kind() == LandauKind::Leading)
        .collect::<Vec<_>>();
    let [leading] = leading.as_slice() else {
        panic!("unexpected leading loci: {leading:?}")
    };
    let LandauLocus::JointZeroSet(equations) = leading.locus() else {
        panic!("expected a codimension-two locus")
    };
    let basis = symrs_algebra::GroebnerBasis::compute(equations.iter().cloned()).unwrap();
    assert_eq!(equations.len(), 2);
    assert!(basis.contains(&poly(Expr::symbol("s"))).unwrap());
    assert!(basis.contains(&poly(Expr::symbol("t"))).unwrap());
    assert!(!basis.is_unit_ideal());
}

#[test]
fn massless_sunrise_separates_finite_and_raw_second_type_incidence() {
    let s = Expr::symbol("s");
    let loci = loci(&FeynmanGraph::massless_sunrise(s.clone()));
    assert_eq!(loci.len(), 2);
    assert_locus(&loci, LandauKind::Leading, &[0, 1, 2], s.clone());
    assert_locus(&loci, LandauKind::SecondType, &[0, 1, 2], s);
}

fn sunrise_family(
    mass: RationalFunction,
    external: RationalFunction,
    permutations: bool,
) -> IntegralFamily {
    let prop = |loop_coefficients: [i64; 2], shift, mass| {
        Propagator::new(
            loop_coefficients.into_iter().map(|v| rat(v, 1)).collect(),
            vec![rat(shift, 1)],
            mass,
        )
    };
    let builder = IntegralFamily::builder(2, vec![vec![external]])
        .base_propagator(prop([1, 0], 0, mass.clone()))
        .base_propagator(prop([0, 1], 0, mass.clone()))
        .base_propagator(prop([-1, -1], 1, mass));
    let builder = if permutations {
        builder
            .base_propagator(prop([1, 0], -1, rat(0, 1)))
            .base_propagator(prop([0, 1], -1, rat(0, 1)))
            .propagator(prop([-1, -1], 0, rat(0, 1)))
            .symmetry(vec![1, 0, 2, 4, 3, 5])
            .symmetry(vec![0, 2, 1, 3, 5, 4])
    } else {
        builder
            .base_scalar_product(ScalarProduct::loop_external(0, 0))
            .base_scalar_product(ScalarProduct::loop_external(1, 0))
    };
    builder.build().unwrap()
}

fn bilinear(
    gram: &[Vec<RationalFunction>],
    left: &[RationalFunction],
    right: &[RationalFunction],
) -> RationalFunction {
    gram.iter().zip(left).fold(rat(0, 1), |sum, (row, a)| {
        row.iter()
            .zip(right)
            .fold(sum, |sum, (g, b)| add(&sum, &mul(a, &mul(g, b))))
    })
}

fn assert_gram_volume_identity(
    stage: &symrs_hep::baikov::LoopByLoopStage,
    standard: &BaikovRepresentation,
) {
    assert_eq!(stage.polynomial(), standard.polynomial());
    assert_eq!(stage.gram(), standard.external_gram());
    assert_eq!(stage.polynomial_exponent(), standard.polynomial_exponent());
    assert_eq!(stage.gram_exponent(), standard.external_gram_exponent());
}

fn channel(legs: &[&ExternalLeg]) -> Expr {
    match (legs[0].momentum_name(), legs[1].momentum_name()) {
        ("p1", "p2") | ("p3", "p4") => Expr::symbol("s"),
        ("p1", "p3") | ("p2", "p4") => Expr::symbol("t"),
        ("p1", "p4") | ("p2", "p3") => neg(Expr::add([Expr::symbol("s"), Expr::symbol("t")])),
        names => panic!("unexpected cut channel {names:?}"),
    }
}

fn loci(graph: &FeynmanGraph) -> Vec<LandauSingularity> {
    landau_singularities(&graph.symanzik(channel).unwrap()).unwrap()
}

fn assert_locus(loci: &[LandauSingularity], kind: LandauKind, active: &[usize], expected: Expr) {
    let expected = poly(expected);
    assert!(
        loci.iter().any(|entry| {
            if entry.kind() != kind || entry.active_indices() != active {
                return false;
            }
            let LandauLocus::Hypersurface(candidate) = entry.locus() else {
                return false;
            };
            let ratio = RationalFunction::from_polynomial(candidate.clone())
                .div(&RationalFunction::from_polynomial(expected.clone()))
                .unwrap();
            ratio.as_rational().is_some() && !ratio.is_zero()
        }),
        "missing {kind:?} locus {expected:?} on {active:?} in {loci:?}"
    );
}

fn point(values: &[(&str, i64, i64)]) -> KinematicPoint {
    values
        .iter()
        .map(|&(name, num, den)| (Symbol::new(name), BigRational::new(num.into(), den.into())))
        .collect()
}

fn variable(name: &str) -> RationalFunction {
    RationalFunction::variable(Symbol::new(name))
}
fn rat(num: i64, den: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(num.into(), den.into()))
}
fn add(a: &RationalFunction, b: &RationalFunction) -> RationalFunction {
    a.add(b).unwrap()
}
fn sub(a: &RationalFunction, b: &RationalFunction) -> RationalFunction {
    a.sub(b).unwrap()
}
fn mul(a: &RationalFunction, b: &RationalFunction) -> RationalFunction {
    a.mul(b).unwrap()
}
fn det(rows: Vec<Vec<RationalFunction>>) -> RationalFunction {
    RationalFunctionMatrix::from_rows(rows)
        .unwrap()
        .determinant()
        .unwrap()
}
fn poly(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).unwrap()
}
fn half_difference(name: &str, constant: i64) -> Expr {
    Expr::mul([
        Expr::rational(1, 2).unwrap(),
        Expr::add([Expr::symbol(name), Expr::integer(-constant)]),
    ])
}
fn square(expression: Expr) -> Expr {
    Expr::pow(expression, 2).unwrap()
}
fn neg(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}
