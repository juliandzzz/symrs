//! Exactness, independent Ext ranks, and Yoneda identities.

mod lambda;

use super::*;

#[test]
fn adams_cancellation_propagates_through_construction_and_cochain_lifts() {
    let rectangle = AdamsRectangle::new(2, 2);
    let sphere = AdamsResolution::sphere(rectangle).unwrap();
    let h0 = one(&sphere, 1, 1);
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            AdamsResolution::sphere(rectangle),
            Err(TopologyError::Cancelled(_))
        ));
        assert!(matches!(
            h0.yoneda_product(&h0),
            Err(TopologyError::Cancelled(_))
        ));
    });
}

#[test]
fn square_images_and_ext_coordinates_cross_word_boundaries() {
    let mut degrees = vec![0; 66];
    degrees[65] = 1;
    let action = SquareAction {
        square: 1,
        source: 0,
        target: 65,
    };
    let module = SteenrodModule::from_square_actions(degrees, [action]).unwrap();
    let rectangle = AdamsRectangle::new(1, 1);
    let resolution = AdamsResolution::compute(&module, rectangle).unwrap();
    assert_eq!(rank(&resolution, 0, 1), 0);
    assert_eq!(rank(&resolution, 1, 1), 64);
    let degree = AdamsBidegree { s: 0, t: 0 };
    let basis = resolution.ext_basis(degree).unwrap();
    let sum = basis[0].add(&basis[64]).unwrap();
    let mut coordinates = [false; 65];
    coordinates[0] = true;
    coordinates[64] = true;
    assert_eq!(sum, resolution.ext_class(degree, &coordinates).unwrap());
    assert!(sum.coordinates().eq(coordinates));
}

#[test]
fn adem_work_is_bounded_before_reduction_and_after_mod_two_cancellation() {
    let action = SquareAction {
        square: 1 << 30,
        source: 0,
        target: 1,
    };
    let degrees = vec![0, 1 << 30];
    assert!(matches!(
        SteenrodModule::from_square_actions(degrees.clone(), [action]),
        Err(TopologyError::AdemValidationLimit { .. })
    ));
    let cancelled = SteenrodModule::from_square_actions(degrees.clone(), [action, action]).unwrap();
    assert_eq!(cancelled.degrees(), degrees);
}

#[test]
fn steenrod_module_validation_and_signed_grading() {
    let action = |square, source, target| SquareAction {
        square,
        source,
        target,
    };
    let eta = SteenrodModule::from_square_actions(vec![0, 2], [action(2, 0, 1)]).unwrap();
    assert_eq!(eta, SteenrodModule::c_eta());
    for invalid in [action(0, 0, 0), action(1, 0, 1), action(2, 0, 2)] {
        assert_eq!(
            SteenrodModule::from_square_actions(vec![0, 2], [invalid]),
            Err(TopologyError::InvalidSteenrodModule),
        );
    }
    // Sq¹ Sq¹ = 0, so two consecutive nonzero Sq¹ maps cannot act this way.
    assert_eq!(
        SteenrodModule::from_square_actions(vec![0, 1, 2], [action(1, 0, 1), action(1, 1, 2)]),
        Err(TopologyError::InvalidSteenrodModule),
    );
    // Sq¹ Sq² = Sq³; grading alone is not sufficient.
    assert_eq!(
        SteenrodModule::from_square_actions(vec![0, 3], [action(3, 0, 1)]),
        Err(TopologyError::InvalidSteenrodModule),
    );
    // The ordered basis need not be sorted. This action is a suspension of Cη.
    let shifted = SteenrodModule::from_square_actions(vec![-1, -3], [action(2, 1, 0)]).unwrap();
    let rectangle = AdamsRectangle::new(4, 8);
    let shifted = AdamsResolution::compute(&shifted, rectangle).unwrap();
    let eta = AdamsResolution::compute(&eta, AdamsRectangle::new(4, 11)).unwrap();
    assert_eq!(shifted.augmentation_target(0), Some(1));
    for s in 0..=4 {
        for t in -3..=8 {
            assert_eq!(rank(&shifted, s, t), rank(&eta, s, t + 3));
        }
    }
    let sphere = AdamsResolution::sphere(rectangle).unwrap();
    assert_eq!(
        product(&one(&sphere, 1, 1), &one(&shifted, 0, -3)),
        one(&shifted, 1, -2),
    );
}

#[test]
fn resolution_is_exact_and_minimal_in_every_computed_degree() {
    for module in [SteenrodModule::sphere(), SteenrodModule::c_eta()] {
        let max_s = 6;
        let max_t = 15;
        let rectangle = AdamsRectangle::new(max_s, max_t);
        let resolution = AdamsResolution::compute(&module, rectangle).unwrap();
        for t in 0..=max_t {
            let grade_zero = FreeBasis::new(resolution.stage(0), t);
            let module_rank = module
                .degrees()
                .iter()
                .filter(|&&degree| degree == t)
                .count();
            let mut last_rank = column_rank(
                module.degrees().len(),
                grade_zero.terms.iter().map(|term| {
                    module
                        .act(&term.word, resolution.augmentation[term.generator])
                        .to_u64_digits()
                }),
            );
            assert_eq!(last_rank, module_rank);
            let mut previous_basis = grade_zero;
            for s in 1..=max_s {
                let stage = resolution.stage(s);
                let basis = FreeBasis::new(stage, t);
                let columns = basis
                    .terms
                    .iter()
                    .map(|term| previous_basis.translate(&term.word, &stage[term.generator].image));
                let image_rank = column_rank(previous_basis.len(), columns);
                assert_eq!(image_rank + last_rank, previous_basis.len(), "({s}, {t})");
                for generator in stage.iter().filter(|g| g.degree == t) {
                    assert!(generator.image.iter().all(|term| !term.word.is_empty()));
                    if s == 1 {
                        let mut composition = BigUint::zero();
                        for term in &generator.image {
                            composition ^=
                                module.act(&term.word, resolution.augmentation[term.generator]);
                        }
                        assert!(composition.is_zero(), "({s}, {t})");
                    } else {
                        let mut composition = Vec::new();
                        let target = FreeBasis::new(resolution.stage(s - 2), t);
                        for term in &generator.image {
                            target.add_translate(
                                &mut composition,
                                &term.word,
                                &resolution.stage(s - 1)[term.generator].image,
                            );
                        }
                        assert!(composition.iter().all(|&word| word == 0), "({s}, {t})");
                    }
                }
                previous_basis = basis;
                last_rank = image_rank;
            }
        }
    }
}

#[test]
fn sphere_classes_and_yoneda_relations_in_stems_zero_to_eight() {
    let sphere = AdamsResolution::sphere(AdamsRectangle::new(8, 20)).unwrap();
    let unit = one(&sphere, 0, 0);
    let h0 = one(&sphere, 1, 1);
    let h1 = one(&sphere, 1, 2);
    let h2 = one(&sphere, 1, 4);
    let h3 = one(&sphere, 1, 8);
    let c0 = one(&sphere, 3, 11);
    assert_eq!(product(&unit, &h3), h3);
    assert_eq!(product(&h3, &unit), h3);
    assert!(product(&h0, &h1).is_zero());
    assert!(product(&h1, &h0).is_zero());
    assert!(product(&h1, &h2).is_zero());
    assert!(product(&h2, &h3).is_zero());
    assert!(product(&h0, &c0).is_zero());
    assert_eq!(product(&h1, &h1), one(&sphere, 2, 4));
    assert_eq!(product(&h2, &h2), one(&sphere, 2, 8));
    assert_eq!(product(&h1, &h3), one(&sphere, 2, 10));
    let h0h2 = product(&h0, &h2);
    assert_eq!(h0h2, one(&sphere, 2, 5));
    let h1_cubed = product(&h1, &product(&h1, &h1));
    assert_eq!(h1_cubed, one(&sphere, 3, 6));
    assert_eq!(product(&h0, &h0h2), h1_cubed);
    assert!(product(&h0, &h1_cubed).is_zero());
    assert_eq!(rank(&sphere, 2, 6), 0);
    assert_eq!(rank(&sphere, 4, 9), 0);
    let mut tower = unit;
    for s in 1..=8 {
        tower = product(&h0, &tower);
        assert_eq!(tower, one(&sphere, s, s as i32));
    }
    let mut tower = h3;
    for s in 2..=4 {
        tower = product(&h0, &tower);
        assert_eq!(tower, one(&sphere, s, s as i32 + 7));
    }
    assert!(product(&h0, &tower).is_zero());
}

#[test]
fn c_eta_yoneda_action_matches_the_cofiber_exact_sequence() {
    let rectangle = AdamsRectangle::new(6, 15);
    let sphere = AdamsResolution::sphere(rectangle).unwrap();
    let eta = AdamsResolution::compute(&SteenrodModule::c_eta(), rectangle).unwrap();
    let unit = one(&sphere, 0, 0);
    let h0 = one(&sphere, 1, 1);
    let h1 = one(&sphere, 1, 2);
    let bottom = one(&eta, 0, 0);
    assert_eq!(product(&unit, &bottom), bottom);
    assert_eq!(product(&h0, &bottom), one(&eta, 1, 1));
    assert!(product(&h1, &bottom).is_zero());
    assert_eq!(
        product(&h0, &product(&h0, &bottom)),
        product(&product(&h0, &h0), &bottom)
    );
    for s in 0..=5 {
        for t in 0..=15 {
            let source = AdamsBidegree { s, t: t - 2 };
            let target = AdamsBidegree { s: s + 1, t };
            let kernel =
                rank(&sphere, s, t - 2) - multiplication_rank(&h1, &sphere, source, target);
            let previous_rank = s.checked_sub(1).map_or(0, |previous| {
                multiplication_rank(
                    &h1,
                    &sphere,
                    AdamsBidegree {
                        s: previous,
                        t: t - 2,
                    },
                    AdamsBidegree { s, t },
                )
            });
            let cokernel = rank(&sphere, s, t) - previous_rank;
            assert_eq!(rank(&eta, s, t), kernel + cokernel, "({s}, {t})");
        }
    }
}

#[test]
fn yoneda_is_linear_on_multidimensional_ext() {
    let rectangle = AdamsRectangle::new(2, 3);
    let sphere = AdamsResolution::sphere(rectangle).unwrap();
    let direct_sum = SteenrodModule::from_square_actions(vec![0, 0], []).unwrap();
    let direct_sum = AdamsResolution::compute(&direct_sum, rectangle).unwrap();
    let bottom_degree = AdamsBidegree { s: 0, t: 0 };
    let output_degree = AdamsBidegree { s: 1, t: 1 };
    let bottom = direct_sum.ext_class(bottom_degree, &[true, true]).unwrap();
    let h0 = one(&sphere, 1, 1);
    let basis = direct_sum.ext_basis(bottom_degree).unwrap();
    let first = product(&h0, &basis[0]);
    let second = product(&h0, &basis[1]);
    assert_eq!(basis[0].add(&basis[1]).unwrap(), bottom);
    assert_eq!(product(&h0, &bottom), first.add(&second).unwrap());
    assert_eq!(
        product(&h0, &bottom),
        direct_sum.ext_class(output_degree, &[true, true]).unwrap()
    );
    assert_ne!(first, second);
}

#[test]
fn ext_bounds_and_class_provenance_are_enforced() {
    let rectangle = AdamsRectangle::new(1, 2);
    let sphere = AdamsResolution::sphere(rectangle).unwrap();
    let second_sphere = AdamsResolution::sphere(rectangle).unwrap();
    let module = AdamsResolution::compute(&SteenrodModule::c_eta(), rectangle).unwrap();
    let h0 = one(&sphere, 1, 1);
    assert!(matches!(
        h0.yoneda_product(&h0),
        Err(TopologyError::AdamsOutOfRange { s: 2, t: 2 })
    ));
    assert!(matches!(
        sphere.ext_basis(AdamsBidegree { s: 0, t: 3 }),
        Err(TopologyError::AdamsOutOfRange { s: 0, t: 3 })
    ));
    assert_eq!(
        sphere.ext_class(AdamsBidegree { s: 1, t: 1 }, &[]),
        Err(TopologyError::IncompatibleDimensions)
    );
    assert_eq!(
        h0.add(&one(&second_sphere, 1, 1)),
        Err(TopologyError::IncompatibleAdamsClasses)
    );
    assert_eq!(
        one(&module, 0, 0).yoneda_product(&h0),
        Err(TopologyError::IncompatibleAdamsClasses)
    );
    assert_eq!(product(&one(&second_sphere, 0, 0), &h0), h0);
    assert!(h0.add(&h0).unwrap().is_zero());
    assert_eq!(h0.coordinates().collect::<Vec<_>>(), [true]);
    let empty = SteenrodModule::from_square_actions(Vec::new(), []).unwrap();
    let empty = AdamsResolution::compute(&empty, AdamsRectangle::new(usize::MAX, 2)).unwrap();
    assert_eq!(rank(&empty, usize::MAX, 0), 0);
    assert_eq!(empty.generator_degrees(usize::MAX).unwrap().len(), 0);
}

fn one(resolution: &AdamsResolution, s: usize, t: i32) -> ExtClass<'_> {
    let mut basis = resolution.ext_basis(AdamsBidegree { s, t }).unwrap();
    assert_eq!(basis.len(), 1, "({s}, {t})");
    basis.pop().unwrap()
}

fn rank(resolution: &AdamsResolution, s: usize, t: i32) -> usize {
    resolution.dimension(AdamsBidegree { s, t }).unwrap()
}

fn product<'a>(left: &ExtClass<'_>, right: &ExtClass<'a>) -> ExtClass<'a> {
    left.yoneda_product(right).unwrap()
}

fn multiplication_rank(
    action: &ExtClass<'_>,
    sphere: &AdamsResolution,
    source: AdamsBidegree,
    target: AdamsBidegree,
) -> usize {
    let columns = sphere.ext_basis(source).unwrap().into_iter().map(|class| {
        let mut column = Vec::new();
        let image = product(&class, action);
        assert_eq!(image.degree(), target);
        for (index, value) in image.coordinates().enumerate() {
            if value {
                toggle(&mut column, index);
            }
        }
        column
    });
    column_rank(sphere.dimension(target).unwrap(), columns)
}

fn column_rank(rows: usize, columns: impl IntoIterator<Item = Vec<u64>>) -> usize {
    let mut reduction = BitBasis::new(rows, PivotDirection::Descending);
    for column in columns {
        reduction.insert(column, Vec::new()).unwrap();
    }
    reduction.rank()
}
