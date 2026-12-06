use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::RationalFunction;
use symrs_hep::ibp::ReductionResult;

pub(super) fn rational(numerator: i64, denominator: i64) -> RationalFunction {
    RationalFunction::from_rational(BigRational::new(
        BigInt::from(numerator),
        BigInt::from(denominator),
    ))
}

pub(super) fn assert_exact_reductions_equal(
    expected: &ReductionResult,
    actual: &ReductionResult,
    context: &str,
) {
    assert!(
        expected.stats.certified && actual.stats.certified,
        "{context}"
    );
    assert_eq!(expected.masters, actual.masters, "{context}: masters");
    assert!(
        expected.solutions.keys().eq(actual.solutions.keys()),
        "{context}: targets"
    );
    for (target, coefficients) in &expected.solutions {
        let actual = &actual.solutions[target];
        assert!(
            coefficients.keys().eq(actual.keys()),
            "{context}: master support for {target}"
        );
        for (master, coefficient) in coefficients {
            assert_rational_eq(&actual[master], coefficient, context);
        }
    }
}

pub(super) fn assert_rational_eq(left: &RationalFunction, right: &RationalFunction, context: &str) {
    let difference = sub(left, right);
    assert!(
        difference.is_zero(),
        "{context}: left = {left}, right = {right}, difference = {difference}"
    );
}

pub(super) fn sub(left: &RationalFunction, right: &RationalFunction) -> RationalFunction {
    left.sub(right).expect("exact rational-function difference")
}
