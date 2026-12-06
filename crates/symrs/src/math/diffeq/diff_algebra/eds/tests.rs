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
