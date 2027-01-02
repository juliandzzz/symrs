//! Strict isolating intervals and exact refinement using integer Sturm chains.

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::{
    UniPolynomial,
    rational::univariate_prs::{self as prs, IntUniPoly, PrsMeter},
};

use super::univariate::AlgebraicContext;
use super::{RationalInterval, RealAlgebraicError};

pub(super) struct Isolation {
    pub(super) distinct: IntUniPoly,
    pub(super) repeated: Option<IntUniPoly>,
    pub(super) intervals: Vec<RationalInterval>,
}

pub(super) fn isolate(
    input: IntUniPoly,
    context: &mut AlgebraicContext,
) -> Result<Isolation, RealAlgebraicError> {
    let mut chain = SturmChain(prs::sturm_chain_with_meter(&input, context)?);
    // The final nonzero remainder is gcd(P, P′). Only a repeated factor
    // requires an exact division and a second chain for the certificate.
    let repeated = if chain.is_square_free() {
        None
    } else {
        let gcd = chain.0.pop().expect("nonempty Sturm chain");
        let distinct = input.exact_div_with_meter(&gcd, context)?.ok_or(
            RealAlgebraicError::InvariantViolation("expected exact polynomial division"),
        )?;
        chain = SturmChain(prs::sturm_chain_with_meter(&distinct, context)?);
        Some(gcd)
    };
    let intervals = chain.isolate(context)?;
    let distinct = chain.0.into_iter().next().expect("nonempty Sturm chain");
    Ok(Isolation {
        distinct,
        repeated,
        intervals,
    })
}

/// Check a proposed square-free certificate or count the roots shared by
/// two certificates. Endpoints must not vanish on the defining polynomial.
pub(super) fn roots_in_interval(
    polynomial: IntUniPoly,
    lower: &BigRational,
    upper: &BigRational,
    context: &mut AlgebraicContext,
) -> Result<usize, RealAlgebraicError> {
    if lower >= upper || polynomial.degree().is_none_or(|d| d == 0) {
        return Err(RealAlgebraicError::InvalidIsolatingInterval);
    }
    let chain = SturmChain(prs::sturm_chain_with_meter(&polynomial, context)?);
    if !chain.is_square_free()
        || polynomial.eval_sign_at_rational_with_meter(lower, context)? == Sign::NoSign
        || polynomial.eval_sign_at_rational_with_meter(upper, context)? == Sign::NoSign
    {
        return Err(RealAlgebraicError::InvalidIsolatingInterval);
    }
    let left = prs::sign_variations_with_meter(&chain.0, lower, context)?;
    let right = prs::sign_variations_with_meter(&chain.0, upper, context)?;
    Ok(left - right)
}

struct SturmChain(Vec<IntUniPoly>);

impl SturmChain {
    fn is_square_free(&self) -> bool {
        self.0.last().expect("nonempty Sturm chain").degree() == Some(0)
    }

    fn isolate(
        &self,
        context: &mut AlgebraicContext,
    ) -> Result<Vec<RationalInterval>, RealAlgebraicError> {
        context.step(self.0[0].coefficients().len() - 1)?;
        let exponent = prs::cauchy_bound_power_of_two(&self.0[0]);
        context.check_bits(u64::from(exponent) + 1)?;
        let bound = BigRational::from_integer(BigInt::one() << exponent);
        let initial = RationalInterval::new(-bound.clone(), bound)?;
        // The radius is strict, so neither finite endpoint needs a Horner probe.
        let left = prs::sign_variations_inf(&self.0, false)?;
        let right = prs::sign_variations_inf(&self.0, true)?;
        if left == right {
            return Ok(Vec::new());
        }
        let mut pending = vec![(initial, left, right)];
        let mut intervals = Vec::with_capacity(left - right);
        while let Some((interval, left, right)) = pending.pop() {
            context.bump_root_interval()?;
            if left - right == 1 {
                intervals.push(interval);
                continue;
            }
            let (split, middle) = self.split(&interval, context)?;
            if !(right..=left).contains(&middle) {
                return Err(RealAlgebraicError::InvariantViolation(
                    "Sturm variations increased across a split",
                ));
            }
            if middle > right {
                pending.push((
                    RationalInterval::new(split.clone(), interval.upper)?,
                    middle,
                    right,
                ));
            }
            if left > middle {
                pending.push((RationalInterval::new(interval.lower, split)?, left, middle));
            }
        }
        Ok(intervals)
    }

    fn split(
        &self,
        interval: &RationalInterval,
        context: &mut AlgebraicContext,
    ) -> Result<(BigRational, usize), RealAlgebraicError> {
        let center = (&interval.lower + &interval.upper) / BigInt::from(2);
        let mut candidate = center.clone();
        loop {
            context.bump_refinement()?;
            context.check_rational(&candidate)?;
            // The starting radius and every bisection point are dyadic.
            let shift = u32::try_from(candidate.denom().bits() - 1).map_err(|_| {
                RealAlgebraicError::InvariantViolation("dyadic exponent exceeds u32")
            })?;
            let numerator = candidate.numer();
            if self.0[0].eval_sign_at_dyadic_with_meter(numerator, shift, context)? != Sign::NoSign
            {
                let changes =
                    prs::sign_variations_dyadic_with_meter(&self.0, numerator, shift, context)?;
                return Ok((candidate, changes));
            }
            // Never put a root on a boundary. Approach the midpoint from
            // the left, so every accepted split shrinks both sides by >= 1/4.
            if candidate == center {
                candidate.clone_from(&interval.lower);
            }
            candidate = (candidate + &center) / BigInt::from(2);
        }
    }
}

/// A square-free polynomial changes sign exactly once inside its certified
/// isolating interval. Every nested bracket therefore has the same left sign.
pub(super) struct RootRefiner {
    polynomial: IntUniPoly,
    lower_sign: Sign,
}

impl RootRefiner {
    pub(super) fn new(
        polynomial: &UniPolynomial,
        interval: &RationalInterval,
        context: &mut AlgebraicContext,
    ) -> Result<Self, RealAlgebraicError> {
        context.check_interval(interval)?;
        let polynomial = context.integer(polynomial)?;
        let lower_sign = polynomial.eval_sign_at_rational_with_meter(&interval.lower, context)?;
        Ok(Self {
            polynomial,
            lower_sign,
        })
    }

    pub(super) fn is_root(
        &self,
        value: &BigRational,
        context: &mut AlgebraicContext,
    ) -> Result<bool, RealAlgebraicError> {
        Ok(self
            .polynomial
            .eval_sign_at_rational_with_meter(value, context)?
            == Sign::NoSign)
    }

    pub(super) fn bisect(
        &self,
        interval: &mut RationalInterval,
        context: &mut AlgebraicContext,
    ) -> Result<(), RealAlgebraicError> {
        context.bump_refinement()?;
        let midpoint = (&interval.lower + &interval.upper) / BigInt::from(2);
        context.check_rational(&midpoint)?;
        match self
            .polynomial
            .eval_sign_at_rational_with_meter(&midpoint, context)?
        {
            Sign::NoSign => {
                // Keep both endpoints strict, including for a rational midpoint root.
                let inner = RationalInterval::new(
                    (&interval.lower + &midpoint) / BigInt::from(2),
                    (&interval.upper + &midpoint) / BigInt::from(2),
                )?;
                context.check_interval(&inner)?;
                *interval = inner;
            }
            sign if sign == self.lower_sign => interval.lower = midpoint,
            _ => interval.upper = midpoint,
        }
        Ok(())
    }
}
