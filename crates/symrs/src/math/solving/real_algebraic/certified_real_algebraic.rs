//! Exact interval queries over the existing Sturm-certified real algebraic values.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use thiserror::Error;

use super::{AlgebraicContext, RationalInterval, RootRefiner};
use crate::Polynomial;
use crate::math::{RealAlgebraic, RealAlgebraicError, RealAlgebraicLimits};
use symrs_algebra::rational::univariate_prs::count_real_roots_in_interval_with_meter;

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
/// One-sided variations exclude both endpoints and count repeated roots once.
/// Invalid inputs and resource exhaustion are errors, never approximate counts.
pub fn count_real_roots_in_open_interval(
    polynomial: &Polynomial,
    lower: &BigRational,
    upper: &BigRational,
    limits: RealAlgebraicLimits,
) -> Result<usize, CertifiedRealAlgebraicError> {
    crate::check_cancelled().map_err(RealAlgebraicError::from)?;
    if lower >= upper {
        return Err(CertifiedRealAlgebraicError::InvalidInterval);
    }

    let mut context = AlgebraicContext::new(limits);
    context.check_rational(lower)?;
    context.check_rational(upper)?;
    let dense = context.dense(polynomial)?;
    let integer = context.integer(&dense)?;
    Ok(count_real_roots_in_interval_with_meter(
        &integer,
        Some(lower),
        Some(upper),
        &mut context,
    )?)
}

/// Refine a certified root to `maximum_width`, sharing work limits across
/// all probes. On exhaustion, any completed refinements remain certified.
pub fn refine_real_algebraic_to_width(
    value: &mut CertifiedRealAlgebraic,
    maximum_width: &BigRational,
    limits: RealAlgebraicLimits,
) -> Result<(), CertifiedRealAlgebraicError> {
    if !maximum_width.is_positive() {
        return Err(CertifiedRealAlgebraicError::NonPositiveWidth);
    }
    refine_until(&value.polynomial, &mut value.interval, limits, |interval| {
        &interval.upper - &interval.lower <= *maximum_width
    })?;
    Ok(())
}

impl RealAlgebraic {
    /// Return a rational midpoint within `tolerance * |self|` of this root.
    /// The original certificate remains unchanged; zero is returned exactly.
    pub fn approximate_relative(
        &self,
        tolerance: &BigRational,
        limits: RealAlgebraicLimits,
    ) -> Result<BigRational, CertifiedRealAlgebraicError> {
        crate::check_cancelled().map_err(RealAlgebraicError::from)?;
        if !tolerance.is_positive() {
            return Err(CertifiedRealAlgebraicError::NonPositiveWidth);
        }
        if let Some(rational) = self.exact_rational() {
            return Ok(rational);
        }
        if self.is_zero() {
            return Ok(BigRational::zero());
        }
        let mut interval = self.interval.clone();
        refine_until(&self.polynomial, &mut interval, limits, |interval| {
            let (lo, hi) = (&interval.lower, &interval.upper);
            (lo.is_positive() || hi.is_negative()) && hi - lo <= lo.abs().min(hi.abs()) * tolerance
        })?;
        Ok((interval.lower + interval.upper) / BigInt::from(2))
    }
}

fn refine_until(
    source: &Polynomial,
    interval: &mut RationalInterval,
    limits: RealAlgebraicLimits,
    precise: impl Fn(&RationalInterval) -> bool,
) -> Result<(), RealAlgebraicError> {
    crate::check_cancelled()?;
    if precise(interval) {
        return Ok(());
    }
    let mut context = AlgebraicContext::new(limits);
    let polynomial = context.dense(source)?;
    let refiner = RootRefiner::new(&polynomial, interval, &mut context)?;
    loop {
        refiner.bisect(interval, &mut context)?;
        if precise(interval) {
            return Ok(());
        }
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
    fn relative_probes_scale_linearly_with_degree_and_preserve_the_bracket() {
        let tolerance = BigRational::new(1.into(), BigInt::from(10).pow(22));
        let target = BigRational::new(2.into(), 3.into());
        for degree in [8, 16, 32, 64] {
            let poly = polynomial(power(x(), degree) * Expr::integer(3) - Expr::integer(2));
            let roots = real_roots_with_limits(&poly, RealAlgebraicLimits::default()).unwrap();
            assert_eq!(roots.len(), 2);
            let limits = RealAlgebraicLimits::default()
                .with_max_polynomial_steps(110 * (degree as usize + 1))
                .with_max_refinements(100);
            for (root, sign) in roots.iter().zip([-1, 1]) {
                let old = root.isolating_interval().clone();
                let estimate = root.approximate_relative(&tolerance, limits).unwrap();
                let magnitude = estimate * integer(sign);
                assert!(magnitude > tolerance);
                assert!((&magnitude - &tolerance).pow(degree as i32) < target);
                assert!((&magnitude + &tolerance).pow(degree as i32) > target);
                assert_eq!(root.isolating_interval(), &old);
                assert!(matches!(
                    root.approximate_relative(&tolerance, limits.with_max_refinements(1)),
                    Err(CertifiedRealAlgebraicError::Algebraic(
                        RealAlgebraicError::ResourceLimit {
                            resource: RealAlgebraicResource::Refinements,
                            limit: 1
                        }
                    ))
                ));
            }
        }
    }

    #[test]
    fn midpoint_root_remains_strictly_inside_each_refinement() {
        let center = BigRational::new(1.into(), 3.into());
        let mut root = RealAlgebraic::from_rational(center.clone()).unwrap();
        for _ in 0..8 {
            let interval = root.isolating_interval();
            let width = interval.upper() - interval.lower();
            root.refine().unwrap();
            let interval = root.isolating_interval();
            assert!(interval.contains(&center));
            assert_eq!((interval.upper() - interval.lower()) * integer(2), width);
            root.verify_certificate().unwrap();
        }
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
