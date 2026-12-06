//! Exact interval queries over the existing Sturm-certified real algebraic values.

use std::cmp::Ordering;

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::Polynomial;
use crate::math::{
    RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource,
    real_roots_with_limits,
};

/// Reuses the established exact real-algebraic representation.
///
/// Each value is a square-free defining polynomial plus a rational open
/// isolating interval containing exactly one root. This alias deliberately
/// avoids duplicating the existing representation and arithmetic.
pub type CertifiedRealAlgebraic = RealAlgebraic;

/// Errors from exact rational-interval queries on real algebraic numbers.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CertifiedRealAlgebraicError {
    /// The lower endpoint must be strictly less than the upper endpoint.
    #[error("rational open interval requires lower < upper")]
    InvalidInterval,
    /// A requested isolating-interval width must be strictly positive.
    #[error("maximum isolating-interval width must be positive")]
    NonPositiveWidth,
    /// The existing certified real-algebraic kernel rejected or bounded an operation.
    #[error(transparent)]
    Algebraic(#[from] RealAlgebraicError),
}

/// Counts the distinct real roots of a rational univariate polynomial in
/// the strict open interval (lower, upper).
///
/// The existing Sturm-certified isolator produces distinct roots; each is
/// compared exactly with both rational endpoints. Roots at an endpoint are
/// excluded. Repeated factors count once. The zero polynomial, multivariate
/// input, and resource exhaustion are errors, never approximate counts.
pub fn count_real_roots_in_open_interval(
    polynomial: &Polynomial,
    lower: &BigRational,
    upper: &BigRational,
    limits: RealAlgebraicLimits,
) -> Result<usize, CertifiedRealAlgebraicError> {
    if lower >= upper {
        return Err(CertifiedRealAlgebraicError::InvalidInterval);
    }

    let lower_value = RealAlgebraic::from_rational_with_limits(lower.clone(), limits)?;
    let upper_value = RealAlgebraic::from_rational_with_limits(upper.clone(), limits)?;
    let roots = real_roots_with_limits(polynomial, limits)?;
    let mut count = 0;
    for root in roots {
        if root.compare_with_limits(&lower_value, limits)? == Ordering::Greater
            && root.compare_with_limits(&upper_value, limits)? == Ordering::Less
        {
            count += 1;
        }
    }
    Ok(count)
}

/// Refines a certified root until its rational interval is no wider than
/// maximum_width.
///
/// This helper performs at most limits.max_refinements successful core
/// refinements. Each step uses the existing certificate-preserving refiner
/// and the same finite limits. On exhaustion it returns an explicit resource
/// error; any successful intermediate refinements remain certified.
pub fn refine_real_algebraic_to_width(
    value: &mut CertifiedRealAlgebraic,
    maximum_width: &BigRational,
    limits: RealAlgebraicLimits,
) -> Result<(), CertifiedRealAlgebraicError> {
    if maximum_width <= &BigRational::zero() {
        return Err(CertifiedRealAlgebraicError::NonPositiveWidth);
    }

    let mut refinements = 0;
    loop {
        let interval = value.isolating_interval();
        if interval.upper() - interval.lower() <= *maximum_width {
            return Ok(());
        }
        if refinements >= limits.max_refinements {
            return Err(RealAlgebraicError::ResourceLimit {
                resource: RealAlgebraicResource::Refinements,
                limit: u64::try_from(limits.max_refinements).unwrap_or(u64::MAX),
            }
            .into());
        }
        value.refine_with_limits(limits)?;
        refinements += 1;
    }
}

/// Compares two certified real algebraic values exactly under finite limits.
pub fn compare_real_algebraics(
    left: &CertifiedRealAlgebraic,
    right: &CertifiedRealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<Ordering, CertifiedRealAlgebraicError> {
    Ok(left.compare_with_limits(right, limits)?)
}

/// Returns the exact sign of a certified real algebraic value.
pub fn sign_of_real_algebraic(
    value: &CertifiedRealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<Ordering, CertifiedRealAlgebraicError> {
    let zero = RealAlgebraic::from_rational_with_limits(BigRational::zero(), limits)?;
    compare_real_algebraics(value, &zero, limits)
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use crate::math::{
        RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits, RealAlgebraicResource,
        real_roots_with_limits,
    };
    use crate::{Expr, Polynomial};

    use super::{
        CertifiedRealAlgebraic, CertifiedRealAlgebraicError, compare_real_algebraics,
        count_real_roots_in_open_interval, refine_real_algebraic_to_width, sign_of_real_algebraic,
    };

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn power(expression: Expr, exponent: u32) -> Expr {
        Expr::pow(expression, exponent).expect("nonnegative power is defined")
    }

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test expression is a rational polynomial")
    }

    fn integer(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    fn sqrt_two_polynomial() -> Polynomial {
        polynomial(Expr::add([power(x(), 2), Expr::integer(-2)]))
    }

    #[test]
    fn counts_distinct_roots_in_strict_rational_intervals() {
        let quadratic = sqrt_two_polynomial();
        let limits = RealAlgebraicLimits::default();
        assert_eq!(
            count_real_roots_in_open_interval(&quadratic, &integer(1), &integer(2), limits)
                .unwrap(),
            1
        );
        assert_eq!(
            count_real_roots_in_open_interval(&quadratic, &integer(-2), &integer(2), limits)
                .unwrap(),
            2
        );
        assert_eq!(
            count_real_roots_in_open_interval(&quadratic, &integer(2), &integer(3), limits)
                .unwrap(),
            0
        );
        let lower = BigRational::new(BigInt::from(7), BigInt::from(5));
        let upper = BigRational::new(BigInt::from(3), BigInt::from(2));
        assert_eq!(
            count_real_roots_in_open_interval(&quadratic, &lower, &upper, limits).unwrap(),
            1
        );

        let repeated = polynomial(
            Expr::pow(
                Expr::add([power(x(), 2), Expr::integer(-2)]),
                BigInt::from(2),
            )
            .unwrap(),
        );
        assert_eq!(
            count_real_roots_in_open_interval(&repeated, &integer(-2), &integer(2), limits)
                .unwrap(),
            2
        );
    }

    #[test]
    fn root_count_excludes_roots_at_rational_endpoints() {
        let endpoint_roots = polynomial(Expr::mul([
            Expr::add([x(), Expr::integer(-1)]),
            Expr::add([x(), Expr::integer(-2)]),
        ]));
        let limits = RealAlgebraicLimits::default();
        assert_eq!(
            count_real_roots_in_open_interval(&endpoint_roots, &integer(1), &integer(2), limits)
                .unwrap(),
            0
        );
        assert_eq!(
            count_real_roots_in_open_interval(&endpoint_roots, &integer(0), &integer(2), limits)
                .unwrap(),
            1
        );
        assert_eq!(
            count_real_roots_in_open_interval(&endpoint_roots, &integer(2), &integer(1), limits),
            Err(CertifiedRealAlgebraicError::InvalidInterval)
        );
    }

    #[test]
    fn root_count_propagates_zero_and_multivariate_input_errors() {
        let limits = RealAlgebraicLimits::default();
        assert_eq!(
            count_real_roots_in_open_interval(
                &Polynomial::zero(),
                &integer(-1),
                &integer(1),
                limits,
            ),
            Err(CertifiedRealAlgebraicError::Algebraic(
                RealAlgebraicError::ZeroPolynomial
            ))
        );
        let multivariate = polynomial(Expr::add([x(), Expr::symbol("y")]));
        assert_eq!(
            count_real_roots_in_open_interval(&multivariate, &integer(-1), &integer(1), limits,),
            Err(CertifiedRealAlgebraicError::Algebraic(
                RealAlgebraicError::NotUnivariate
            ))
        );
    }

    #[test]
    fn exact_sign_and_shared_root_comparison_use_certificates() {
        let limits = RealAlgebraicLimits::default();
        let roots = real_roots_with_limits(&sqrt_two_polynomial(), limits).unwrap();
        let positive: CertifiedRealAlgebraic = roots[1].clone();
        let negative = roots[0].clone();
        assert_eq!(
            sign_of_real_algebraic(&positive, limits).unwrap(),
            Ordering::Greater
        );
        assert_eq!(
            sign_of_real_algebraic(&negative, limits).unwrap(),
            Ordering::Less
        );
        let zero = RealAlgebraic::from_rational_with_limits(integer(0), limits).unwrap();
        assert_eq!(
            sign_of_real_algebraic(&zero, limits).unwrap(),
            Ordering::Equal
        );

        let scaled = polynomial(Expr::add([
            Expr::mul([Expr::integer(3), power(x(), 2)]),
            Expr::integer(-6),
        ]));
        let alternate_positive = real_roots_with_limits(&scaled, limits).unwrap()[1].clone();
        assert_eq!(
            compare_real_algebraics(&positive, &alternate_positive, limits).unwrap(),
            Ordering::Equal
        );
        let sqrt_three = polynomial(Expr::add([power(x(), 2), Expr::integer(-3)]));
        let positive_sqrt_three = real_roots_with_limits(&sqrt_three, limits).unwrap()[1].clone();
        assert_eq!(
            compare_real_algebraics(&positive, &positive_sqrt_three, limits).unwrap(),
            Ordering::Less
        );

        let two = RealAlgebraic::from_rational_with_limits(integer(2), limits).unwrap();
        assert!(
            positive
                .multiply_with_limits(&positive, limits)
                .unwrap()
                .equals(&two)
                .unwrap()
        );
    }

    #[test]
    fn refinement_meets_requested_width_and_respects_the_work_bound() {
        let limits = RealAlgebraicLimits::default();
        let mut root = real_roots_with_limits(&sqrt_two_polynomial(), limits).unwrap()[1].clone();
        let maximum_width = BigRational::new(BigInt::from(1), BigInt::from(10_000));
        refine_real_algebraic_to_width(&mut root, &maximum_width, limits).unwrap();
        let interval = root.isolating_interval();
        assert!(interval.upper() - interval.lower() <= maximum_width);
        root.verify_certificate_with_limits(limits).unwrap();

        let zero_width = BigRational::from_integer(BigInt::from(0));
        assert_eq!(
            refine_real_algebraic_to_width(&mut root, &zero_width, limits),
            Err(CertifiedRealAlgebraicError::NonPositiveWidth)
        );

        let mut coarse = real_roots_with_limits(&sqrt_two_polynomial(), limits).unwrap()[1].clone();
        let no_work = RealAlgebraicLimits {
            max_refinements: 0,
            ..limits
        };
        assert!(matches!(
            refine_real_algebraic_to_width(&mut coarse, &maximum_width, no_work),
            Err(CertifiedRealAlgebraicError::Algebraic(
                RealAlgebraicError::ResourceLimit {
                    resource: RealAlgebraicResource::Refinements,
                    limit: 0,
                }
            ))
        ));
        coarse.verify_certificate_with_limits(limits).unwrap();
    }
}
