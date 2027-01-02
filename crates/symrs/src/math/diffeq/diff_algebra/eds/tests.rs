use num_rational::BigRational;

use crate::{Expr, Symbol};

use super::{
    CartanVerdict, EdsError, EdsLimits, ExteriorDifferentialSystem, PolynomialForm, models,
};

fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

fn vector(values: &[i64]) -> Vec<BigRational> {
    values.iter().copied().map(q).collect()
}

fn system(coordinates: &[&str], generators: Vec<PolynomialForm>) -> ExteriorDifferentialSystem {
    ExteriorDifferentialSystem::new(coordinates.iter().map(Symbol::new).collect(), generators)
        .unwrap()
}

#[test]
fn cauchy_riemann_has_exact_polar_constraints_and_cartan_characters() {
    let eds = models::cauchy_riemann().unwrap();
    let point = vector(&[0, 0, 0, 0]);
    let flag = [vector(&[1, 0, 2, 3]), vector(&[0, 1, -3, 2])];
    let limits = EdsLimits::default();
    let polar = eds.polar_space(&point, &flag[..1], limits).unwrap();
    assert_eq!(polar.codimension, 2);
    assert_eq!(polar.basis.len(), 2);
    for v in polar.basis {
        assert_eq!(v[3], q(2) * &v[1] + q(3) * &v[0]);
        assert_eq!(v[2], q(2) * &v[0] - q(3) * &v[1]);
    }
    let test = eds.cartan_test(&point, &flag, &[0, 1], limits).unwrap();
    assert_eq!(test.polar_codimensions, [0, 2]);
    assert_eq!(test.characters, [0, 2, 0]);
    assert_eq!(test.codimension, Some(2));
    assert_eq!(test.verdict, CartanVerdict::Ordinary);
    let permuted = eds.cartan_test(&point, &flag, &[1, 0], limits).unwrap();
    assert_eq!(test, permuted);
}

#[test]
fn heat_and_wave_contact_systems_pass_at_noncharacteristic_flags() {
    let point = vector(&[0, 0, 0, 2, 3]);
    let x = vector(&[1, 0, 2, 3, 4]);
    let t = vector(&[0, 1, 3, 4, 3]);
    let limits = EdsLimits::default();
    let heat = models::heat().unwrap();
    let wave = models::wave().unwrap();
    for (eds, flag) in [
        (&heat, [t.clone(), x.clone()]),
        (&wave, [x.clone(), t.clone()]),
    ] {
        let report = eds.cartan_test(&point, &flag, &[0, 1], limits).unwrap();
        assert_eq!(report.polar_codimensions, [1, 3]);
        assert_eq!(report.characters, [1, 2, 0]);
        assert_eq!(report.codimension, Some(4));
        assert_eq!(report.verdict, CartanVerdict::Ordinary);
    }
    let characteristic = heat.cartan_test(&point, &[x, t], &[0, 1], limits).unwrap();
    assert_eq!(characteristic.polar_codimensions, [1, 2]);
    assert_eq!(characteristic.cartan_bound, 3);
    assert_eq!(characteristic.codimension, Some(4));
    assert_eq!(characteristic.verdict, CartanVerdict::Deficient);
}

#[test]
fn exterior_closure_distinguishes_frobenius_from_contact_obstruction() {
    let frobenius = models::frobenius().unwrap();
    let limits = EdsLimits::default();
    let report = frobenius
        .cartan_test(
            &vector(&[2, 0, 0]),
            &[vector(&[1, 0, 2]), vector(&[0, 1, 0])],
            &[0, 1],
            limits,
        )
        .unwrap();
    assert_eq!(report.characters, [1, 0, 0]);
    assert_eq!(report.codimension, Some(2));
    assert_eq!(report.verdict, CartanVerdict::Ordinary);
    let form = PolynomialForm::new(
        1,
        [(vec![2], Expr::integer(1)), (vec![1], -Expr::symbol("x"))],
    )
    .unwrap();
    let contact = system(&["x", "y", "z"], vec![form]);
    assert_eq!(
        contact
            .generators()
            .iter()
            .map(PolynomialForm::degree)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    let point = vector(&[0, 0, 0]);
    let flag = [vector(&[1, 0, 0]), vector(&[0, 1, 0])];
    assert_eq!(
        contact.cartan_test(&point, &flag, &[0, 1], limits),
        Err(EdsError::NotIntegral)
    );
}

#[test]
fn unsupported_integral_loci_never_report_involutivity_from_polar_data_alone() {
    let wedge = PolynomialForm::new(2, [(vec![2, 3], Expr::integer(1))]).unwrap();
    let nonlinear = system(&["x", "y", "z", "w"], vec![wedge]);
    let limits = EdsLimits::default();
    let report = nonlinear
        .cartan_test(
            &vector(&[0, 0, 0, 0]),
            &[vector(&[1, 0, 0, 0]), vector(&[0, 1, 0, 0])],
            &[0, 1],
            limits,
        )
        .unwrap();
    assert_eq!(report.polar_codimensions, [0, 0]);
    assert_eq!(report.codimension, None);
    assert_eq!(
        report.verdict,
        CartanVerdict::UnsupportedNonlinearIntegralLocus
    );
    let form = PolynomialForm::new(1, [(vec![1], Expr::symbol("x"))]).unwrap();
    let rank_jump = system(&["x", "z"], vec![form]);
    let report = rank_jump
        .cartan_test(&vector(&[0, 0]), &[vector(&[1, 0])], &[0], limits)
        .unwrap();
    assert_eq!(report.polar_codimensions, [0]);
    assert_eq!(report.verdict, CartanVerdict::UnsupportedIntegralLocusRank);
    assert_eq!(
        rank_jump.polar_space(
            &vector(&[0, 0]),
            &[vector(&[1, 0])],
            limits.with_max_work(0)
        ),
        Err(EdsError::WorkLimit(0))
    );
}

#[test]
fn cartan_kahler_distinguishes_ordinary_and_characteristic_flags() {
    use super::super::DiffAlgebraLimits;
    let limits = EdsLimits::unbounded();
    let differential = DiffAlgebraLimits::unbounded();
    let cr = models::cauchy_riemann().unwrap();
    let point = vector(&[0, 0, 0, 0]);
    let flag = [vector(&[1, 0, 2, 3]), vector(&[0, 1, -3, 2])];
    let report = cr
        .cartan_kahler(&point, &flag, &[1, 0], limits, differential)
        .unwrap();
    assert!(report.is_involutive());
    assert_eq!(report.polar.characters, [0, 2, 0]);
    assert_eq!(report.tableau.characters, [2, 0]);
    assert_eq!(report.tableau.prolongation_rank, 4);
    assert_eq!(report.tableau.prolongation_dimension, 2);
    let heat = models::heat().unwrap();
    let point = vector(&[0, 0, 0, 2, 3]);
    let x = vector(&[1, 0, 2, 3, 4]);
    let t = vector(&[0, 1, 3, 4, 3]);
    let bad = heat
        .cartan_kahler(
            &point,
            &[x.clone(), t.clone()],
            &[0, 1],
            limits,
            differential,
        )
        .unwrap();
    assert!(!bad.is_involutive());
    assert_eq!(bad.tableau.characters, [1, 1]);
    assert_eq!(bad.tableau.cartan_bound, 3);
    assert_eq!(bad.tableau.prolongation_dimension, 2);
    let good = heat
        .cartan_kahler(&point, &[t, x], &[0, 1], limits, differential)
        .unwrap();
    assert!(good.is_involutive());
    assert_eq!(good.tableau.characters, [2, 0]);
}

#[test]
fn graph_pullback_retains_nonlinear_minors_and_detects_contact_obstruction() {
    use super::super::{DiffAlgebraLimits, Ranking, ThomasNode};
    let wedge = PolynomialForm::new(2, [(vec![2, 3], Expr::integer(1))]).unwrap();
    let eds = system(&["x", "y", "u", "v"], vec![wedge]);
    let pde = eds
        .lower(&[0, 1], Ranking::Orderly, EdsLimits::default())
        .unwrap();
    let jet =
        |field, orders: [usize; 2]| pde.ring().coordinate(&Symbol::new(field), &orders).unwrap();
    let det = jet("u", [1, 0]) * jet("v", [0, 1]) - jet("u", [0, 1]) * jet("v", [1, 0]);
    assert_eq!(pde.equations(), &[pde.ring().polynomial(&det).unwrap()]);
    let form = PolynomialForm::new(
        1,
        [(vec![2], Expr::integer(1)), (vec![1], -Expr::symbol("x"))],
    )
    .unwrap();
    let contact = system(&["x", "y", "z"], vec![form]);
    let pde = contact
        .lower(&[0, 1], Ranking::Orderly, EdsLimits::default())
        .unwrap();
    let tree = pde.complete(DiffAlgebraLimits::default()).unwrap();
    assert!(tree.components().is_empty());
    assert!(
        matches!(&tree.nodes()[0],ThomasNode::Inconsistent {obstructions} if !obstructions.is_empty())
    );
}

#[test]
fn affine_prolongation_detects_mixed_derivative_contradiction() {
    use super::super::{DiffAlgebraLimits, DifferentialRing, Ranking};
    let ring = DifferentialRing::new(
        ["x", "y", "z"].map(Symbol::new).into(),
        ["u", "v"].map(Symbol::new).into(),
        Ranking::Orderly,
    )
    .unwrap();
    let u = Symbol::new("u");
    let equations = vec![
        ring.polynomial(&(ring.coordinate(&u, &[1, 0, 0]).unwrap() - Expr::symbol("y")))
            .unwrap(),
        ring.polynomial(&ring.coordinate(&u, &[0, 1, 0]).unwrap())
            .unwrap(),
    ];
    let pde = super::PdeTableau::new(ring, equations).unwrap();
    let flag = [
        vector(&[1, 0, 0, 0, 0]),
        vector(&[0, 1, 0, 0, 0]),
        vector(&[0, 0, 1, 0, 0]),
    ];
    let report = pde
        .cartan_test(&vector(&[0; 5]), &flag, EdsLimits::default())
        .unwrap();
    assert_eq!(report.obstructions.len(), 1);
    assert_eq!(&report.obstructions[0] * &report.obstructions[0], q(1));
    assert!(!report.is_involutive());
    assert!(
        pde.complete(DiffAlgebraLimits::default())
            .unwrap()
            .components()
            .is_empty()
    );
}
