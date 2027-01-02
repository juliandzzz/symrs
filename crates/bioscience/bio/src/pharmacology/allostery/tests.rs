use std::cmp::Ordering::{Equal, Greater, Less};

use num_rational::BigRational;
use symrs::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    RealAlgebraicLimits,
};
use symrs::{DomainCondition, Expr, substitute};

use super::*;

#[test]
fn mwc_partition_and_hill_certificate_are_exact() {
    let model = BindingPolynomial::mwc(2, &q(1, 1), &q(2, 1), &q(4, 1), limits()).unwrap();
    assert_eq!(
        model.partition().coefficients(),
        [q(5, 1), q(6, 1), q(2, 1)]
    );
    let mut certificate = model.certify(&q(1, 1)).unwrap();
    assert_eq!(certificate.partition, q(13, 1));
    assert_eq!(certificate.mean_bound, q(10, 13));
    assert_eq!(certificate.variance_bound, q(82, 169));
    assert_eq!(certificate.fractional_occupancy, q(5, 13));
    assert_eq!(
        certificate.hill,
        Some(HillCertificate {
            slope: q(41, 40),
            versus_independent: Greater
        })
    );
    certificate.verify(&model).unwrap();
    certificate.variance_bound = q(0, 1);
    assert!(matches!(
        certificate.verify(&model),
        Err(AllosteryError::InvalidCertificate(_))
    ));
    assert_eq!(
        model.occupancy_expr(&Expr::integer(1)).unwrap(),
        expr(5, 13)
    );
    let zero = model.certify(&q(0, 1)).unwrap();
    assert_eq!(zero.fractional_occupancy, q(0, 1));
    assert_eq!(zero.variance_bound, q(0, 1));
    assert_eq!(zero.hill, None);
}

#[test]
fn symbolic_hill_slope_preserves_domain_and_matches_rational_certificate() {
    let model = BindingPolynomial::mwc(2, &q(1, 1), &q(2, 1), &q(4, 1), limits()).unwrap();
    let concentration = Expr::symbol("L");
    let symbolic = model.hill_expr(&concentration).unwrap();
    assert!(
        symbolic
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [concentration.clone()],
            ))
    );
    let at_one = substitute(&symbolic, &[(concentration, Expr::integer(1))].into()).unwrap();
    let slope = model.certify(&q(1, 1)).unwrap().hill.unwrap().slope;
    assert_eq!(slope, q(41, 40));
    assert_eq!(at_one.as_rational(), Some(&slope));
    assert!(matches!(
        model.hill_expr(&Expr::integer(0)),
        Err(AllosteryError::OutsideDomain(_))
    ));
}

#[test]
fn sequential_binding_distinguishes_both_cooperativity_signs_and_independent_limit() {
    let first = q(1, 1);
    let last = q(4, 1);
    let negative = BindingPolynomial::knf(&[first.clone(), last.clone()], limits()).unwrap();
    let positive = BindingPolynomial::knf(&[last, first], limits()).unwrap();
    assert_eq!(
        negative.partition().coefficients(),
        [q(1, 1), q(2, 1), q(1, 4)]
    );
    assert_eq!(
        positive.partition().coefficients(),
        [q(1, 1), q(1, 2), q(1, 4)]
    );
    for (model, slope, sign) in [(&negative, q(2, 3), Less), (&positive, q(4, 3), Greater)] {
        let certificate = model.certify(&q(2, 1)).unwrap();
        assert_eq!(certificate.fractional_occupancy, q(1, 2));
        assert_eq!(
            certificate.hill,
            Some(HillCertificate {
                slope,
                versus_independent: sign
            })
        );
    }
    let independent = BindingPolynomial::mwc(3, &q(2, 1), &q(2, 1), &q(4, 1), limits()).unwrap();
    let certificate = independent.certify(&q(1, 1)).unwrap();
    assert_eq!(certificate.fractional_occupancy, q(1, 3));
    assert_eq!(
        certificate.hill,
        Some(HillCertificate {
            slope: q(1, 1),
            versus_independent: Equal
        })
    );
    let inactive = BindingPolynomial::mwc(2, &q(1, 1), &q(2, 1), &q(0, 1), limits()).unwrap();
    assert_eq!(
        inactive.partition().coefficients(),
        [q(1, 1), q(2, 1), q(1, 1)]
    );
}

#[test]
fn binding_enforces_physical_domain_and_degree_limits() {
    assert!(BindingPolynomial::knf(&[], limits()).is_err());
    assert!(BindingPolynomial::knf(&[q(0, 1)], limits()).is_err());
    assert!(BindingPolynomial::mwc(2, &q(1, 1), &q(2, 1), &q(-1, 1), limits()).is_err());
    assert!(matches!(
        BindingPolynomial::mwc(2, &q(1, 1), &q(2, 1), &q(4, 1), limits().with_max_degree(1)),
        Err(AllosteryError::DegreeLimit {
            degree: 2,
            maximum: 1
        }),
    ));
    let model = BindingPolynomial::knf(&[q(1, 1)], limits()).unwrap();
    assert!(model.certify(&q(-1, 1)).is_err());
    assert!(model.occupancy_expr(&Expr::integer(-1)).is_err());
    let x = Expr::symbol("x");
    assert!(
        model
            .occupancy_expr(&x)
            .unwrap()
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [x]
            ),)
    );
}

#[test]
fn competitive_occupancies_normalize_and_keep_symbolic_domain() {
    let a = Expr::integer(2);
    let b = Expr::integer(6);
    let kd_a = Expr::integer(1);
    let kd_b = Expr::integer(2);
    let result = competitive_occupancy(&[
        CompetitiveLigand {
            concentration: &a,
            dissociation_constant: &kd_a,
        },
        CompetitiveLigand {
            concentration: &b,
            dissociation_constant: &kd_b,
        },
    ])
    .unwrap();
    assert_eq!(result.unbound, expr(1, 6));
    assert_eq!(result.bound, [expr(1, 3), expr(1, 2)]);
    assert_eq!(
        competitive_occupancy(&[]).unwrap().unbound,
        Expr::integer(1)
    );
    assert!(
        competitive_occupancy(&[CompetitiveLigand {
            concentration: &a,
            dissociation_constant: &Expr::integer(0),
        }])
        .is_err()
    );
    let x = Expr::symbol("x");
    let kd = Expr::symbol("K");
    let symbolic = competitive_occupancy(&[CompetitiveLigand {
        concentration: &x,
        dissociation_constant: &kd,
    }])
    .unwrap();
    for fraction in [&symbolic.unbound, &symbolic.bound[0]] {
        assert!(
            fraction
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [x.clone()],
                ))
        );
        assert!(
            fraction
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [kd.clone()],
                ))
        );
    }
}

#[test]
fn hill_inverse_selects_the_positive_algebraic_root_and_checks_endpoints() {
    let response = hill(&q(1, 1), &q(1, 1), 2);
    let target = q(2, 3);
    let inverse = response.invert(&target, limits()).unwrap();
    assert_eq!(
        inverse.equation().coefficients(),
        [q(-2, 3), q(0, 1), q(1, 3)]
    );
    assert_eq!(
        inverse
            .dose()
            .compare_rational_with_limits(&q(7, 5), RealAlgebraicLimits::default())
            .unwrap(),
        Greater
    );
    assert_eq!(
        inverse
            .dose()
            .compare_rational_with_limits(&q(3, 2), RealAlgebraicLimits::default())
            .unwrap(),
        Less
    );
    inverse.verify(&response, limits()).unwrap();
    assert!(
        inverse
            .verify(&hill(&q(1, 1), &q(2, 1), 2), limits())
            .is_err()
    );
    let zero = response.invert(&q(0, 1), limits()).unwrap();
    assert_eq!(zero.dose().exact_rational(), Some(q(0, 1)));
    zero.verify(&response, limits()).unwrap();
    assert!(response.invert(&q(1, 1), limits()).is_err());
    assert!(response.invert(&q(-1, 1), limits()).is_err());
    assert!(response.evaluate(&q(-1, 1)).is_err());
    let restricted = limits().with_algebraic_limits(RealAlgebraicLimits {
        max_root_intervals: 0,
        ..Default::default()
    });
    assert!(matches!(
        response.invert(&target, restricted),
        Err(AllosteryError::Algebraic(_))
    ));
}

#[test]
fn binding_dose_response_round_trips_exactly() {
    let binding = BindingPolynomial::knf(&[q(1, 1), q(4, 1)], limits()).unwrap();
    let response = DoseResponse::from_binding(&binding, &q(3, 4)).unwrap();
    let effect = response.evaluate(&q(2, 1)).unwrap();
    assert_eq!(effect, q(3, 8));
    let inverse = response.invert(&effect, limits()).unwrap();
    assert_eq!(
        inverse
            .dose()
            .compare_rational_with_limits(&q(2, 1), RealAlgebraicLimits::default())
            .unwrap(),
        Equal
    );
    inverse.verify(&response, limits()).unwrap();
    assert!(DoseResponse::from_binding(&binding, &q(0, 1)).is_err());
    assert!(DoseResponse::hill(&q(3, 2), &q(1, 1), 1, limits()).is_err());
}

#[test]
fn bliss_checks_exact_expectation_and_signed_excess() {
    let inputs = [&q(1, 4), &q(1, 3)];
    assert_eq!(bliss_independence(inputs).unwrap(), q(1, 2));
    let mut certificate = BlissCertificate::new(inputs, &q(3, 5)).unwrap();
    assert_eq!(certificate.excess, q(1, 10));
    certificate.verify().unwrap();
    certificate.excess = q(0, 1);
    assert!(certificate.verify().is_err());
    assert_eq!(bliss_independence([&q(0, 1), &q(1, 1)]).unwrap(), q(1, 1));
    assert!(BlissCertificate::new(inputs, &q(5, 4)).is_err());
    assert!(bliss_independence([&q(-1, 1), &q(1, 1)]).is_err());
}

#[test]
fn loewe_isobole_certifies_intercepts_and_three_ci_classes() {
    let first = hill(&q(1, 1), &q(2, 1), 1);
    let second = hill(&q(3, 4), &q(3, 1), 1);
    let models = [&first, &second];
    let isobole = LoeweIsobole::new(models, &q(1, 2), limits()).unwrap();
    isobole.verify(models, limits()).unwrap();
    assert!(isobole.verify([&second, &first], limits()).is_err());
    assert_eq!(
        isobole
            .intercepts()
            .each_ref()
            .map(|intercept| intercept.dose().exact_rational()),
        [Some(q(2, 1)), Some(q(6, 1))]
    );
    for (doses, index, class) in [
        ([q(1, 1), q(1, 1)], q(2, 3), Less),
        ([q(1, 1), q(3, 1)], q(1, 1), Equal),
        ([q(2, 1), q(3, 1)], q(3, 2), Greater),
        ([q(0, 1), q(6, 1)], q(1, 1), Equal),
    ] {
        let mut certificate = isobole.certify(doses.each_ref(), limits()).unwrap();
        assert_eq!(certificate.combination_index.exact_rational(), Some(index));
        assert_eq!(certificate.versus_additivity, class);
        certificate.verify(&isobole, limits()).unwrap();
        certificate.doses[1] += q(1, 1);
        assert!(certificate.verify(&isobole, limits()).is_err());
    }
    for (first_dose, expected) in [(0, 6), (1, 3), (2, 0)] {
        assert_eq!(
            isobole
                .second_dose_at(&q(first_dose, 1), limits())
                .unwrap()
                .exact_rational(),
            Some(q(expected, 1))
        );
    }
    assert!(isobole.second_dose_at(&q(3, 1), limits()).is_err());
    assert!(isobole.certify([&q(1, 1), &q(-1, 1)], limits()).is_err());
    assert!(LoeweIsobole::new(models, &q(3, 4), limits()).is_err());
    assert!(LoeweIsobole::new(models, &q(0, 1), limits()).is_err());
}

#[test]
fn loewe_resolves_nonrational_combination_index_exactly() {
    let first = hill(&q(1, 1), &q(1, 1), 2);
    let second = hill(&q(1, 2), &q(1, 1), 2);
    let isobole = LoeweIsobole::new([&first, &second], &q(1, 3), limits()).unwrap();
    let certificate = isobole.certify([&q(1, 2), &q(1, 2)], limits()).unwrap();
    let second_dose = isobole.second_dose_at(&q(1, 2), limits()).unwrap();
    let one = symrs::math::RealAlgebraic::from_rational(q(1, 1)).unwrap();
    assert!(
        second_dose
            .add(&one)
            .unwrap()
            .equals(isobole.intercepts()[1].dose())
            .unwrap()
    );
    assert!(isobole.second_dose_at(&q(1, 1), limits()).is_err());
    assert_eq!(certificate.versus_additivity, Greater);
    let ci = &certificate.combination_index;
    assert_eq!(
        ci.multiply(ci)
            .unwrap()
            .compare_rational_with_limits(&q(9, 8), RealAlgebraicLimits::default())
            .unwrap(),
        Equal
    );
    certificate.verify(&isobole, limits()).unwrap();
}

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn expr(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(q(numerator, denominator))
}

fn limits() -> AllosteryLimits {
    AllosteryLimits::default()
}

fn hill(emax: &BigRational, ec50: &BigRational, exponent: usize) -> DoseResponse {
    DoseResponse::hill(emax, ec50, exponent, limits()).unwrap()
}
