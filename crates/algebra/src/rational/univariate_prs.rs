//! Integer polynomial remainder sequences for exact elimination and real-root queries.
//!
//! [`sturm_chain`] compresses degree gaps and removes **positive** content; its
//! signs are ready for variation counts. [`sturm_habicht_sequence`] instead
//! preserves the determinant scale and every index, including defective members.
//! All interval queries use open bounds and count distinct roots.
//!
//! ```
//! use symrs_algebra::rational::univariate_prs::{IntUniPoly, count_real_roots_in_interval};
//! let p = IntUniPoly::from_coefficients([-2, 0, 1].map(Into::into));
//! assert_eq!(count_real_roots_in_interval(&p, None, None).unwrap(), 2);
//! ```

use num_bigint::{BigInt, Sign};
use num_rational::BigRational;
use num_traits::{One, Signed, Zero, pow};
use symrs_core::{Cancelled, check_cancelled};

use super::univariate::UniPolynomial;
pub use super::univariate_images::PrsMeter;
use super::univariate_images::{self, UnboundedMeter};

/// An integer-root query could not certify either a witness or an empty interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum IntegerRootError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("a real root remains beyond the exact integer scan budget")]
    Inconclusive,
}

/// Returns an integer zero in the closed interval, or `None` if excluded.
/// For a nonconstant polynomial over a wide interval, a real root alone
/// does not certify an integer witness. Zero and constants yield `None`.
pub fn has_integer_root_in_interval(
    polynomial: &UniPolynomial,
    lower: &BigInt,
    upper: &BigInt,
    exact_scan_limit: usize,
) -> Result<Option<BigInt>, IntegerRootError> {
    if polynomial.degree().is_none_or(|degree| degree == 0) || lower > upper {
        return Ok(None);
    }
    let lower_value = BigRational::from_integer(lower.clone());
    let upper_value = BigRational::from_integer(upper.clone());
    if polynomial.evaluate(&lower_value).is_zero() {
        return Ok(Some(lower.clone()));
    }
    if polynomial.evaluate(&upper_value).is_zero() {
        return Ok(Some(upper.clone()));
    }
    let span = upper - lower;
    if span <= BigInt::from(exact_scan_limit) {
        let mut point = lower + BigInt::one();
        while point < *upper {
            check_cancelled()?;
            if polynomial
                .evaluate(&BigRational::from_integer(point.clone()))
                .is_zero()
            {
                return Ok(Some(point));
            }
            point += BigInt::one();
        }
        return Ok(None);
    }
    let integer = IntUniPoly::try_from_uni_polynomial(polynomial)?;
    if count_real_roots_in_interval(&integer, Some(&lower_value), Some(&upper_value))? == 0 {
        Ok(None)
    } else {
        Err(IntegerRootError::Inconclusive)
    }
}

/// Dense polynomial in Z[x], constant coefficient first. Zero has no coefficients.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[must_use]
pub struct IntUniPoly(Vec<BigInt>);

impl IntUniPoly {
    /// Removes trailing zeros without changing the scale or sign.
    pub fn from_coefficients(coefficients: impl IntoIterator<Item = BigInt>) -> Self {
        let mut polynomial = Self(coefficients.into_iter().collect());
        polynomial.trim();
        polynomial
    }

    /// Returns `(content, primitive)` with `content * primitive = D * p`, where
    /// `D` is the least common denominator. Content is positive except at zero.
    pub fn from_uni_polynomial(p: &UniPolynomial) -> (BigInt, Self) {
        Self::from_uni_polynomial_with_meter(p, &mut UnboundedMeter::<false>)
            .expect("unmetered operation")
    }

    /// Clears denominators and positive content without changing the sign.
    ///
    /// # Errors
    /// Returns [`Cancelled`] if the active computation is interrupted.
    pub fn try_from_uni_polynomial(p: &UniPolynomial) -> Result<Self, Cancelled> {
        let (_, primitive) = Self::from_uni_polynomial_with_meter(p, &mut UnboundedMeter::<true>)?;
        Ok(primitive)
    }

    /// Metered version of [`Self::from_uni_polynomial`].
    pub fn from_uni_polynomial_with_meter<M: PrsMeter>(
        p: &UniPolynomial,
        meter: &mut M,
    ) -> Result<(BigInt, Self), M::Error> {
        let (content, primitive) = univariate_images::integer_image(p.coefficients(), meter)?;
        Ok((content, Self(primitive)))
    }

    /// Embeds this polynomial into Q[x] without normalizing its leading term.
    #[must_use]
    pub fn to_uni_polynomial(&self) -> UniPolynomial {
        UniPolynomial::from_coefficients(self.0.iter().cloned().map(BigRational::from_integer))
    }

    /// Monic associate over Q, or zero for the zero polynomial.
    #[must_use]
    pub fn to_monic(&self) -> UniPolynomial {
        UniPolynomial::from_coefficients(univariate_images::monic(&self.0))
    }

    #[must_use]
    pub fn coefficients(&self) -> &[BigInt] {
        &self.0
    }

    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    /// Zero has no degree.
    #[must_use]
    pub fn degree(&self) -> Option<usize> {
        self.0.len().checked_sub(1)
    }

    #[must_use]
    pub fn leading_coeff(&self) -> Option<&BigInt> {
        self.0.last()
    }

    /// Nonnegative GCD of all coefficients, zero for the zero polynomial.
    #[must_use]
    pub fn content(&self) -> BigInt {
        univariate_images::content(&self.0)
    }

    /// Divides out positive content only. In particular `-6x` becomes `-x`.
    pub fn primitive_part(&self) -> Self {
        self.primitive_with_meter(&mut UnboundedMeter::<false>)
            .expect("unmetered primitive part")
    }

    fn primitive_with_meter<M: PrsMeter>(&self, meter: &mut M) -> Result<Self, M::Error> {
        let mut result = self.clone();
        result.remove_content(meter)?;
        Ok(result)
    }

    /// Formal derivative, retaining the integer scale.
    pub fn derivative(&self) -> Self {
        Self::derivative_with_meter(self, &mut UnboundedMeter::<false>)
            .expect("unmetered operation")
    }

    /// Metered version of [`Self::derivative`].
    pub fn derivative_with_meter<M: PrsMeter>(&self, meter: &mut M) -> Result<Self, M::Error> {
        meter.step(self.0.len().saturating_sub(1))?;
        let mut derivative = Vec::with_capacity(self.0.len().saturating_sub(1));
        for (i, c) in self.0.iter().enumerate().skip(1) {
            let product = c * i;
            meter.check_bits(product.bits())?;
            derivative.push(product);
        }
        Ok(Self(derivative))
    }

    pub fn negate(&self) -> Self {
        Self(self.0.iter().map(|c| -c).collect())
    }

    /// Homogeneous Horner computes the sign of `denom^degree * p(point)`.
    pub fn eval_sign_at_rational(&self, point: &BigRational) -> Result<Sign, Cancelled> {
        Self::eval_sign_at_rational_with_meter(self, point, &mut UnboundedMeter::<true>)
    }

    /// Metered version of [`Self::eval_sign_at_rational`].
    pub fn eval_sign_at_rational_with_meter<M: PrsMeter>(
        &self,
        point: &BigRational,
        meter: &mut M,
    ) -> Result<Sign, M::Error> {
        let mut power = BigInt::one();
        self.horner_sign(point.numer(), meter, |coefficient, meter| {
            power *= point.denom();
            meter.check_bits(power.bits())?;
            Ok(coefficient * &power)
        })
    }

    /// Evaluates at `numer / 2^shift` without constructing a rational.
    pub fn eval_sign_at_dyadic(&self, numer: &BigInt, shift: u32) -> Result<Sign, Cancelled> {
        Self::eval_sign_at_dyadic_with_meter(self, numer, shift, &mut UnboundedMeter::<true>)
    }

    /// Metered version of [`Self::eval_sign_at_dyadic`].
    pub fn eval_sign_at_dyadic_with_meter<M: PrsMeter>(
        &self,
        numer: &BigInt,
        shift: u32,
        meter: &mut M,
    ) -> Result<Sign, M::Error> {
        let mut bits = 0u64;
        self.horner_sign(numer, meter, |coefficient, meter| {
            bits = bits
                .checked_add(u64::from(shift))
                .expect("dyadic shift overflow");
            meter.check_bits(bits.saturating_add(1))?;
            Ok(coefficient << bits)
        })
    }

    #[must_use]
    pub fn eval_sign_at_pos_inf(&self) -> Sign {
        self.leading_coeff().map_or(Sign::NoSign, BigInt::sign)
    }

    #[must_use]
    pub fn eval_sign_at_neg_inf(&self) -> Sign {
        let sign = self.eval_sign_at_pos_inf();
        if self.0.len().is_multiple_of(2) {
            -sign
        } else {
            sign
        }
    }

    /// Exact division in Z[x]. A zero divisor or a nonintegral quotient gives `None`.
    pub fn exact_div(&self, divisor: &Self) -> Option<Self> {
        self.exact_div_with_meter(divisor, &mut UnboundedMeter::<false>)
            .expect("unmetered division")
    }

    /// Primitive **negative** remainder over Q[x]. Uses `|lc|`, not `lc`,
    /// so the multiplier of `-rem(self, divisor)` is positive even across gaps.
    ///
    /// # Panics
    /// The divisor must be nonzero.
    pub fn pseudo_rem_signed(&self, divisor: &Self) -> Result<Self, Cancelled> {
        let mut remainder =
            self.clone()
                .remainder(divisor, Scaling::Primitive, &mut UnboundedMeter::<true>)?;
        remainder.reverse_sign();
        Ok(remainder)
    }
}

/// A signed root bracket could not be refined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BracketError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("the target bracket width must be positive")]
    NonPositiveWidth,
    #[error("expected an ordered sign change or endpoint root of a nonzero polynomial")]
    InvalidBracket,
}

/// Refines a signed bracket of a rational polynomial by clearing denominators
/// once, then applying [`IntUniPoly::try_refine_bracket`]. The polynomial need
/// not be irreducible.
///
/// # Errors
/// Returns [`BracketError`] on cancellation, invalid bounds or nonpositive width.
pub fn try_refine_bracket(
    polynomial: &UniPolynomial,
    lower: &mut BigRational,
    upper: &mut BigRational,
    max_width: &BigRational,
) -> Result<(), BracketError> {
    IntUniPoly::try_from_uni_polynomial(polynomial)?.try_refine_bracket(lower, upper, max_width)
}

impl IntUniPoly {
    /// Bisects a sign change until `upper - lower <= max_width`. An exact
    /// endpoint or midpoint root collapses the interval to that point.
    /// The caller must establish isolation if a particular root is required.
    ///
    /// # Errors
    /// Rejects the zero polynomial, reversed bounds, missing sign changes and
    /// nonpositive widths. Cancellation leaves a valid, possibly narrower bracket.
    pub fn try_refine_bracket(
        &self,
        lower: &mut BigRational,
        upper: &mut BigRational,
        max_width: &BigRational,
    ) -> Result<(), BracketError> {
        check_cancelled()?;
        if !max_width.is_positive() {
            return Err(BracketError::NonPositiveWidth);
        }
        if self.is_zero() || lower > upper {
            return Err(BracketError::InvalidBracket);
        }
        let left = self.eval_sign_at_rational(lower)?;
        if left == Sign::NoSign {
            upper.clone_from(lower);
            return Ok(());
        }
        let right = self.eval_sign_at_rational(upper)?;
        if right == Sign::NoSign {
            lower.clone_from(upper);
            return Ok(());
        }
        if left == right {
            return Err(BracketError::InvalidBracket);
        }
        bisect_bracket(lower, upper, max_width, left, |point| {
            self.eval_sign_at_rational(point)
        })?;
        Ok(())
    }
}

// Both the infallible AlgebraicRoot path and checked integer sign evaluation
// enter with a certified sign change. Only commit a half after evaluation.
pub(crate) fn bisect_bracket<E>(
    lower: &mut BigRational,
    upper: &mut BigRational,
    max_width: &BigRational,
    left: Sign,
    mut sign_at: impl FnMut(&BigRational) -> Result<Sign, E>,
) -> Result<(), E> {
    while &*upper - &*lower > *max_width {
        let mid = (&*lower + &*upper) / BigInt::from(2);
        let sign = sign_at(&mid)?;
        if sign == Sign::NoSign {
            lower.clone_from(&mid);
            *upper = mid;
            break;
        }
        if sign == left {
            *lower = mid;
        } else {
            *upper = mid;
        }
    }
    Ok(())
}

/// Primitive common divisor with positive leading coefficient; gcd(0, 0) = 0.
pub fn primitive_gcd(a: &IntUniPoly, b: &IntUniPoly) -> Result<IntUniPoly, Cancelled> {
    if univariate_images::use_images(a.0.len(), b.0.len()) {
        check_cancelled()?;
        let mut meter = UnboundedMeter::<true>;
        let image = univariate_images::gcd_with_cofactors(
            a.primitive_with_meter(&mut meter)?.0,
            b.primitive_with_meter(&mut meter)?.0,
        );
        if let Some([gcd, _, _]) = univariate_images::optional_image(image)? {
            return Ok(IntUniPoly(gcd));
        }
    }
    primitive_gcd_with_meter(a, b, &mut UnboundedMeter::<true>)
}

/// Metered version of [`primitive_gcd`].
/// Retains the PRS work charges even for callers without a height bound.
pub fn primitive_gcd_with_meter<M: PrsMeter>(
    a: &IntUniPoly,
    b: &IntUniPoly,
    meter: &mut M,
) -> Result<IntUniPoly, M::Error> {
    check_cancelled()?;
    let (a, b) = if a.degree() < b.degree() {
        (b, a)
    } else {
        (a, b)
    };
    let a = a.primitive_with_meter(meter)?;
    let b = b.primitive_with_meter(meter)?;
    Ok(signed_prs(meter, a, b, |_, _| Ok(()))?.positive_leading())
}

/// Yun layers `(factor, multiplicity)` in increasing multiplicity order.
/// Their powered product is the primitive part of `p` up to sign; factors
/// have positive leading coefficients. Constants and zero yield no layers.
pub fn square_free_decomposition(p: &IntUniPoly) -> Result<Vec<(IntUniPoly, u32)>, Cancelled> {
    square_free_decomposition_with_meter(p, &mut UnboundedMeter::<true>)
}

/// Metered version of [`square_free_decomposition`].
pub fn square_free_decomposition_with_meter<M: PrsMeter>(
    p: &IntUniPoly,
    meter: &mut M,
) -> Result<Vec<(IntUniPoly, u32)>, M::Error> {
    check_cancelled()?;
    if p.0.len() <= 1 {
        return Ok(Vec::new());
    }
    let p = p.primitive_with_meter(meter)?.positive_leading();
    let mut repeated = primitive_gcd_with_meter(&p, &p.derivative_with_meter(meter)?, meter)?;
    let mut layer = p.factor_quotient(meter, &repeated)?;
    let mut factors = Vec::new();
    let mut multiplicity = 0u32;
    while layer.0.len() > 1 {
        check_cancelled()?;
        multiplicity = multiplicity
            .checked_add(1)
            .expect("multiplicity exceeds u32");
        if repeated.0.len() == 1 {
            factors.push((layer, multiplicity));
            break;
        }
        let next = primitive_gcd_with_meter(&layer, &repeated, meter)?;
        let factor = layer.factor_quotient(meter, &next)?;
        if factor.0.len() > 1 {
            factors.push((factor, multiplicity));
        }
        repeated = repeated.factor_quotient(meter, &next)?;
        layer = next;
    }
    Ok(factors)
}

/// Primitive Sturm chain, ending in gcd(p, p′) up to sign. Zero has an empty chain.
pub fn sturm_chain(p: &IntUniPoly) -> Result<Vec<IntUniPoly>, Cancelled> {
    sturm_chain_with_meter(p, &mut UnboundedMeter::<true>)
}

/// Metered version of [`sturm_chain`].
pub fn sturm_chain_with_meter<M: PrsMeter>(
    p: &IntUniPoly,
    meter: &mut M,
) -> Result<Vec<IntUniPoly>, M::Error> {
    check_cancelled()?;
    let p = p.primitive_with_meter(meter)?;
    let mut derivative = p.derivative_with_meter(meter)?;
    derivative.remove_content(meter)?;
    signed_chain(meter, p, derivative)
}

/// Indexed Sturm–Habicht members `H[0]..=H[d]` for `d = deg(p)`.
/// `H[d] = p`, `H[d-1] = q`; lower members are `Sres_j(p,q)` times
/// `(-1)^((d-j)(d-j-1)/2)`. Degree gaps retain both the defective member
/// and its regular rescaling, with zero slots between. For a numerator of
/// degree at least `d`, `q` is first reduced modulo `p` up to positive scale.
///
/// Use `q = p.derivative()` for ordinary Habicht polynomials. For variation
/// counts use [`sturm_chain`] or [`tarski_query`], not the raw indexed array.
pub fn sturm_habicht_sequence(
    p: &IntUniPoly,
    q: &IntUniPoly,
) -> Result<Vec<IntUniPoly>, Cancelled> {
    sturm_habicht_sequence_with_meter(p, q, &mut UnboundedMeter::<true>)
}

/// Metered version of [`sturm_habicht_sequence`].
pub fn sturm_habicht_sequence_with_meter<M: PrsMeter>(
    p: &IntUniPoly,
    q: &IntUniPoly,
    meter: &mut M,
) -> Result<Vec<IntUniPoly>, M::Error> {
    check_cancelled()?;
    let Some(d) = p.degree() else {
        return Ok(Vec::new());
    };
    let mut indexed = vec![IntUniPoly::default(); d + 1];
    indexed[d] = p.clone();
    if d == 0 {
        return Ok(indexed);
    }
    let mut q = q.clone();
    if q.degree() >= Some(d) {
        q = q.remainder(p, Scaling::Primitive, meter)?;
    }
    subresultants(meter, p.clone(), q, |meter, m, n, member, principal| {
        indexed[m - 1] = member.clone().habicht_sign(d - (m - 1));
        if n < m - 1 {
            let regular = member.with_leading(principal, meter)?;
            indexed[n] = regular.habicht_sign(d - n);
        }
        Ok(())
    })?;
    Ok(indexed)
}

/// Sylvester resultant with the original input signs and contents.
/// A zero input gives zero; two nonzero constants give one.
pub fn resultant(a: &IntUniPoly, b: &IntUniPoly) -> Result<BigInt, Cancelled> {
    check_cancelled()?;
    let (Some(m), Some(n)) = (a.degree(), b.degree()) else {
        return Ok(BigInt::zero());
    };
    if univariate_images::use_images(a.0.len(), b.0.len()) {
        let (mut a, mut b) = (a.clone(), b.clone());
        let mut meter = UnboundedMeter::<true>;
        let ca = a.remove_content(&mut meter)?;
        let cb = b.remove_content(&mut meter)?;
        let image = univariate_images::resultant(&a.0, &b.0);
        if let Some(mut value) = univariate_images::optional_image(image)? {
            if !value.is_zero() {
                check_cancelled()?;
                value *= pow(ca, n) * pow(cb, m);
            }
            return Ok(value);
        }
    }
    let (left, right) = if m < n { (b, a) } else { (a, b) };
    let value = subresultants(
        &mut UnboundedMeter::<true>,
        left.clone(),
        right.clone(),
        |_, _, _, _, _| Ok(()),
    )?;
    Ok(if m < n && m % 2 == 1 && n % 2 == 1 {
        -value
    } else {
        value
    })
}

/// Discriminant in Z, zero for constants and one for linear polynomials.
pub fn discriminant(p: &IntUniPoly) -> Result<BigInt, Cancelled> {
    check_cancelled()?;
    let Some(n) = p.degree().filter(|&n| n > 0) else {
        return Ok(BigInt::zero());
    };
    let value = exact_ratio(resultant(p, &p.derivative())?, &p.0[n]);
    Ok(if n % 4 >= 2 { -value } else { value })
}

/// Sign changes at a rational point, **ignoring zero entries**.
pub fn sign_variations(chain: &[IntUniPoly], point: &BigRational) -> Result<usize, Cancelled> {
    sign_variations_with_meter(chain, point, &mut UnboundedMeter::<true>)
}

/// Metered version of [`sign_variations`].
pub fn sign_variations_with_meter<M: PrsMeter>(
    chain: &[IntUniPoly],
    point: &BigRational,
    meter: &mut M,
) -> Result<usize, M::Error> {
    variations(chain, |p| p.eval_sign_at_rational_with_meter(point, meter))
}

/// Sign changes at `numer / 2^shift`, ignoring zero entries.
pub fn sign_variations_dyadic(
    chain: &[IntUniPoly],
    numer: &BigInt,
    shift: u32,
) -> Result<usize, Cancelled> {
    sign_variations_dyadic_with_meter(chain, numer, shift, &mut UnboundedMeter::<true>)
}

/// Metered version of [`sign_variations_dyadic`].
pub fn sign_variations_dyadic_with_meter<M: PrsMeter>(
    chain: &[IntUniPoly],
    numer: &BigInt,
    shift: u32,
    meter: &mut M,
) -> Result<usize, M::Error> {
    variations(chain, |p| {
        p.eval_sign_at_dyadic_with_meter(numer, shift, meter)
    })
}

/// Sign changes in the limit at positive or negative infinity.
pub fn sign_variations_inf(chain: &[IntUniPoly], positive: bool) -> Result<usize, Cancelled> {
    variations(chain, |p| {
        Ok(if positive {
            p.eval_sign_at_pos_inf()
        } else {
            p.eval_sign_at_neg_inf()
        })
    })
}

/// Sign changes just above (`above = true`) or below a finite point.
/// Unlike [`sign_variations`], this also works where the entire chain vanishes.
pub fn sign_variations_one_sided(
    chain: &[IntUniPoly],
    point: &BigRational,
    above: bool,
) -> Result<usize, Cancelled> {
    sign_variations_one_sided_with_meter(chain, point, above, &mut UnboundedMeter::<true>)
}

/// Metered version of [`sign_variations_one_sided`].
pub fn sign_variations_one_sided_with_meter<M: PrsMeter>(
    chain: &[IntUniPoly],
    point: &BigRational,
    above: bool,
    meter: &mut M,
) -> Result<usize, M::Error> {
    variations(chain, |p| p.one_sided_sign(point, above, meter))
}

/// Distinct isolated real roots in `(lower, upper)`; `None` means unbounded.
/// Empty intervals and the zero polynomial have no isolated roots.
pub fn count_real_roots_in_interval(
    p: &IntUniPoly,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
) -> Result<usize, Cancelled> {
    count_real_roots_in_interval_with_meter(p, lower, upper, &mut UnboundedMeter::<true>)
}

/// Metered version of [`count_real_roots_in_interval`].
pub fn count_real_roots_in_interval_with_meter<M: PrsMeter>(
    p: &IntUniPoly,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
    meter: &mut M,
) -> Result<usize, M::Error> {
    check_cancelled()?;
    if lower.zip(upper).is_some_and(|(lo, hi)| lo >= hi) {
        return Ok(0);
    }
    if let Some(count) = descartes_count(p, lower, upper)? {
        return Ok(count);
    }
    let ray = lower
        .filter(|lo| lo.is_positive())
        .or_else(|| upper.filter(|hi| hi.is_negative()));
    if let Some(endpoint) = ray
        && shifted_ray_is_root_free(p, endpoint, meter)?
    {
        return Ok(0);
    }
    let (left, right) =
        endpoint_variations(&sturm_chain_with_meter(p, meter)?, lower, upper, meter)?;
    Ok(left
        .checked_sub(right)
        .expect("Sturm variations cannot increase"))
}

/// Signed Cauchy index of `numerator / denominator` on `(lower, upper)`.
/// A jump from negative to positive infinity contributes +1. Missing bounds
/// use the limiting signs at infinity, without a jump across infinity.
///
/// Returns `None` for a zero denominator, a finite endpoint pole, or a common
/// zero of the pair on the interval. For winding numbers, first shear all
/// edges by the same slope to avoid vertex poles; a common zero then signals
/// an image passing through the origin. Empty intervals have index zero.
///
/// # Errors
/// Returns [`Cancelled`] if the active computation is interrupted.
pub fn cauchy_index(
    denominator: &IntUniPoly,
    numerator: &IntUniPoly,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
) -> Result<Option<i64>, Cancelled> {
    check_cancelled()?;
    if lower.zip(upper).is_some_and(|(lo, hi)| lo >= hi) {
        return Ok(Some(0));
    }
    if denominator.is_zero() {
        return Ok(None);
    }
    for point in [lower, upper].into_iter().flatten() {
        if denominator.eval_sign_at_rational(point)? == Sign::NoSign {
            return Ok(None);
        }
    }

    // Removing the polynomial part changes no finite jumps. Stream the PRS:
    // its last member also detects common zeros without a separate GCD.
    let meter = &mut UnboundedMeter::<true>;
    let denominator = denominator.primitive_with_meter(meter)?;
    let numerator = numerator
        .clone()
        .remainder(&denominator, Scaling::Primitive, meter)?;
    let mut previous = [Sign::NoSign; 2];
    let mut index = 0_i64;
    let mut visit = |p: &IntUniPoly| -> Result<(), Cancelled> {
        let left = match lower {
            Some(point) => p.eval_sign_at_rational(point)?,
            None => p.eval_sign_at_neg_inf(),
        };
        let right = match upper {
            Some(point) => p.eval_sign_at_rational(point)?,
            None => p.eval_sign_at_pos_inf(),
        };
        index += i64::from(sign_change(&mut previous[0], left));
        index -= i64::from(sign_change(&mut previous[1], right));
        Ok(())
    };
    let gcd = signed_prs(meter, denominator, numerator, |_, member| visit(member))?;
    if gcd.0.len() > 1 && count_real_roots_in_interval(&gcd, lower, upper)? != 0 {
        return Ok(None);
    }
    visit(&gcd)?;
    Ok(Some(index))
}

/// Sum of `sign(q(x))` at the distinct isolated zeros of `p` in `(lower, upper)`.
/// Absent bounds denote infinities. At a root of multiplicity `k`, the residue
/// of `p′ q / p` is `k q(x)`, so only its sign contributes to the Cauchy index.
pub fn tarski_query(
    p: &IntUniPoly,
    q: &IntUniPoly,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
) -> Result<i64, Cancelled> {
    tarski_query_with_meter(p, q, lower, upper, &mut UnboundedMeter::<true>)
}

/// Metered version of [`tarski_query`].
pub fn tarski_query_with_meter<M: PrsMeter>(
    p: &IntUniPoly,
    q: &IntUniPoly,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
    meter: &mut M,
) -> Result<i64, M::Error> {
    check_cancelled()?;
    if p.0.len() <= 1 || q.is_zero() || lower.zip(upper).is_some_and(|(lo, hi)| lo >= hi) {
        return Ok(0);
    }
    let p = p.primitive_with_meter(meter)?;
    let reduced = q.clone().remainder(&p, Scaling::Primitive, meter)?;
    if reduced.is_zero() {
        return Ok(0);
    }
    let numerator = p
        .derivative_with_meter(meter)?
        .product(&reduced, meter)?
        .remainder(&p, Scaling::Primitive, meter)?;
    let chain = signed_chain(meter, p, numerator)?;
    let (left, right) = endpoint_variations(&chain, lower, upper, meter)?;
    // A variation count is bounded by the length of a Vec<IntUniPoly>.
    Ok(left as i64 - right as i64)
}

/// Exponent `e` of a strict root radius `2^e` for a nonzero polynomial.
/// Returns zero for constants (including zero).
///
/// # Panics
/// If the required exponent cannot be represented by `u32`.
#[must_use]
pub fn cauchy_bound_power_of_two(p: &IntUniPoly) -> u32 {
    let Some((lead, lower)) = p.0.split_last() else {
        return 0;
    };
    // For distance k from the leading term, bound |a_(d-k)/a_d| by
    // 2^(k*(e-1)). The finite geometric sum at radius 2^e is strictly < 1.
    let exponent = lower
        .iter()
        .rev()
        .enumerate()
        .map(|(i, c)| {
            c.bits()
                .saturating_sub(lead.bits() - 1)
                .div_ceil(i as u64 + 1)
                + 1
        })
        .max()
        .unwrap_or(0);
    u32::try_from(exponent).expect("root bound exponent exceeds u32")
}

/// Brown recurrence. For each adjacent pair A, B of degrees m >= n the
/// principal subresultant at n is h = lc(B)^(m-n) / old_h^(m-n-1).
/// When m-n > 1, B is defective at m-1 and h, not lc(B), is the regular
/// coefficient at n. A final constant B need not be the original resultant.
fn subresultants<M: PrsMeter>(
    meter: &mut M,
    mut a: IntUniPoly,
    mut b: IntUniPoly,
    mut visit: impl FnMut(&mut M, usize, usize, &IntUniPoly, &BigInt) -> Result<(), M::Error>,
) -> Result<BigInt, M::Error> {
    let mut old_h = BigInt::one();
    let mut old_lead = BigInt::one();
    while let Some(n) = b.degree() {
        check_cancelled()?;
        let m = a.degree().expect("nonzero PRS dividend");
        let gap = m - n;
        let lead = &b.0[n];
        let h = match gap {
            0 => old_h.clone(),
            1 => lead.clone(),
            gap => exact_ratio(pow(lead.clone(), gap), &pow(old_h.clone(), gap - 1)),
        };
        meter.check_bits(h.bits())?;
        visit(meter, m, n, &b, &h)?;
        if n == 0 {
            return Ok(h);
        }
        let denominator = old_lead * pow(old_h, gap);
        meter.check_bits(denominator.bits())?;
        let next = a.remainder(&b, Scaling::Subresultant(&denominator), meter)?;
        old_lead = lead.clone();
        old_h = h;
        a = b;
        b = next;
    }
    Ok(BigInt::zero())
}

fn signed_chain<M: PrsMeter>(
    meter: &mut M,
    p: IntUniPoly,
    q: IntUniPoly,
) -> Result<Vec<IntUniPoly>, M::Error> {
    let mut chain = Vec::new();
    let last = signed_prs(meter, p, q, |meter, member| {
        chain.push(if meter.height_bounded() {
            member.clone()
        } else {
            member.primitive_with_meter(meter)?
        });
        Ok(())
    })?;
    if !last.is_zero() {
        chain.push(last);
    }
    Ok(chain)
}

// Stream the same signed PRS for GCD and Sturm. In a run of unit degree
// drops Brown's scale is simply the previous lead squared. Both the divisor
// and the pseudo-multiplier are then positive squares, so we can defer
// content GCDs until a member is actually requested. Across larger gaps,
// strip content at each pivot and start a fresh run on the primitive pair.
// With finite height limits always reduce at every pivot: a Brown step
// could exceed the budget before its exact division cancels the scale.
fn signed_prs<M: PrsMeter>(
    meter: &mut M,
    mut a: IntUniPoly,
    mut b: IntUniPoly,
    mut visit: impl FnMut(&mut M, &IntUniPoly) -> Result<(), M::Error>,
) -> Result<IntUniPoly, M::Error> {
    let mut denominator = BigInt::one();
    while let Some(lead) = b.leading_coeff() {
        check_cancelled()?;
        visit(meter, &a)?;
        if b.0.len() == 1 {
            a = b;
            break;
        }
        let mut next = if !meter.height_bounded() && a.0.len() == b.0.len() + 1 {
            let remainder = a.remainder(&b, Scaling::Subresultant(&denominator), meter)?;
            denominator = lead * lead;
            meter.check_bits(denominator.bits())?;
            remainder
        } else {
            denominator = BigInt::one();
            if !meter.height_bounded() {
                b.remove_content(meter)?;
            }
            a.remainder(&b, Scaling::Primitive, meter)?
        };
        next.reverse_sign();
        a = b;
        b = next;
    }
    a.remove_content(meter)?;
    Ok(a)
}

// On each open half-line, zero or one variation is exact by Descartes’ rule.
// A subinterval inherits a zero bound, but not the location of a single root.
fn descartes_count(
    p: &IntUniPoly,
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
) -> Result<Option<usize>, Cancelled> {
    let negative = lower.is_none_or(Signed::is_negative);
    let positive = upper.is_none_or(Signed::is_positive);
    let whole_axes = lower.is_none_or(Zero::is_zero) && upper.is_none_or(Zero::is_zero);
    let max_variations = usize::from(whole_axes);
    let mut previous_pos = Sign::NoSign;
    let mut previous_neg = Sign::NoSign;
    let mut pos = 0;
    let mut neg = 0;
    for (degree, c) in p.0.iter().enumerate() {
        check_cancelled()?;
        let sign = c.sign();
        if positive && sign_change(&mut previous_pos, sign) {
            pos += 1;
        }
        let reflected = if degree.is_multiple_of(2) {
            sign
        } else {
            -sign
        };
        if negative && sign_change(&mut previous_neg, reflected) {
            neg += 1;
        }
        if pos > max_variations || neg > max_variations {
            return Ok(None);
        }
    }
    let origin = negative && positive && p.0.first().is_some_and(Zero::is_zero);
    Ok(Some(neg + pos + usize::from(origin)))
}

// Synthetic division at a/d fixes the Taylor coefficients from low to high.
// On the negative ray, test the signs after reflection about the endpoint.
fn shifted_ray_is_root_free<M: PrsMeter>(
    p: &IntUniPoly,
    endpoint: &BigRational,
    meter: &mut M,
) -> Result<bool, M::Error> {
    let (lead, tail) = p.0.split_last().expect("mixed coefficient signs");
    let mut quotient = tail.to_vec();
    let mut scale = BigInt::one();
    let reflected = endpoint.is_negative();
    for order in 0..quotient.len() {
        check_cancelled()?;
        let mut previous = lead;
        let mut expected = lead.sign();
        let mut uniform = true;
        for coefficient in quotient[order..].iter_mut().rev() {
            meter.step(1)?;
            // Clear denominators once: translate d^n p(x/d) by a.
            if order == 0 && !endpoint.is_integer() {
                scale *= endpoint.denom();
                meter.check_bits(scale.bits())?;
                *coefficient *= &scale;
                meter.check_bits(coefficient.bits())?;
            }
            *coefficient += previous * endpoint.numer();
            meter.check_bits(coefficient.bits())?;
            if reflected {
                expected = -expected;
            }
            uniform &= coefficient.sign() != -expected;
            previous = coefficient;
        }
        // A sign-definite quotient stays sign-definite under further outward shifts.
        if uniform {
            break;
        }
        if previous.sign() == -expected {
            return Ok(false);
        }
    }
    Ok(true)
}

fn endpoint_variations<M: PrsMeter>(
    chain: &[IntUniPoly],
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
    meter: &mut M,
) -> Result<(usize, usize), M::Error> {
    let left = match lower {
        Some(point) => sign_variations_one_sided_with_meter(chain, point, true, meter)?,
        None => sign_variations_inf(chain, false)?,
    };
    let right = match upper {
        Some(point) => sign_variations_one_sided_with_meter(chain, point, false, meter)?,
        None => sign_variations_inf(chain, true)?,
    };
    Ok((left, right))
}

fn sign_change(previous: &mut Sign, sign: Sign) -> bool {
    if sign == Sign::NoSign {
        return false;
    }
    let changed = *previous != Sign::NoSign && *previous != sign;
    *previous = sign;
    changed
}

fn variations<T, E: From<Cancelled>>(
    chain: &[T],
    mut sign_at: impl FnMut(&T) -> Result<Sign, E>,
) -> Result<usize, E> {
    let mut previous = Sign::NoSign;
    let mut changes = 0;
    for p in chain {
        check_cancelled()?;
        changes += usize::from(sign_change(&mut previous, sign_at(p)?));
    }
    Ok(changes)
}

enum Scaling<'a> {
    Primitive,
    Subresultant(&'a BigInt),
}

impl IntUniPoly {
    fn remainder<M: PrsMeter>(
        mut self,
        divisor: &Self,
        scaling: Scaling<'_>,
        meter: &mut M,
    ) -> Result<Self, M::Error> {
        check_cancelled()?;
        let (lead, tail) = divisor.0.split_last().expect("nonzero pseudo-divisor");
        if tail.is_empty() {
            return Ok(Self::default());
        }
        if self.0.len() <= tail.len() {
            debug_assert!(matches!(scaling, Scaling::Primitive));
            self.remove_content(meter)?;
            return Ok(self);
        }
        // Brown needs (-lc)^(m-n+1), whereas Sturm needs a positive scale.
        let factor = match scaling {
            Scaling::Primitive => lead.abs(),
            Scaling::Subresultant(_) => -lead,
        };
        let mut powers_left = self.0.len() - tail.len();
        while self.0.len() > tail.len() {
            check_cancelled()?;
            let pivot = self.0.pop().expect("nonzero pivot");
            let pivot = if factor == *lead { pivot } else { -pivot };
            let shift = self.0.len() - tail.len();
            for (i, coefficient) in self.0.iter_mut().enumerate() {
                meter.step(1)?;
                *coefficient *= &factor;
                if i >= shift {
                    *coefficient -= &pivot * &tail[i - shift];
                }
                meter.check_bits(coefficient.bits())?;
            }
            powers_left -= 1;
            self.trim();
            if self.is_zero() {
                return Ok(self);
            }
            // Cancel between pivots, not just between PRS members: a large
            // degree gap would otherwise accumulate redundant powers of lc.
            if matches!(scaling, Scaling::Primitive) {
                self.remove_content(meter)?;
            }
        }
        if let Scaling::Subresultant(denominator) = scaling {
            self.rescale(&pow(factor, powers_left), denominator, meter)?;
        }
        Ok(self)
    }

    fn with_leading<M: PrsMeter>(
        &self,
        principal: &BigInt,
        meter: &mut M,
    ) -> Result<Self, M::Error> {
        let mut result = self.clone();
        result.rescale(
            principal,
            self.leading_coeff().expect("nonzero PRS term"),
            meter,
        )?;
        Ok(result)
    }

    fn rescale<M: PrsMeter>(
        &mut self,
        numerator: &BigInt,
        denominator: &BigInt,
        meter: &mut M,
    ) -> Result<(), M::Error> {
        meter.check_bits(numerator.bits())?;
        for c in &mut self.0 {
            meter.step(1)?;
            let product = &*c * numerator;
            meter.check_bits(product.bits())?;
            *c = exact_ratio(product, denominator);
        }
        Ok(())
    }

    fn habicht_sign(mut self, distance: usize) -> Self {
        if distance % 4 >= 2 {
            self.reverse_sign();
        }
        self
    }

    fn positive_leading(mut self) -> Self {
        if self.eval_sign_at_pos_inf() == Sign::Minus {
            self.reverse_sign();
        }
        self
    }

    fn reverse_sign(&mut self) {
        self.0.iter_mut().for_each(|c| *c = -std::mem::take(c));
    }

    fn trim(&mut self) {
        let length = self
            .0
            .iter()
            .rposition(|c| !c.is_zero())
            .map_or(0, |i| i + 1);
        self.0.truncate(length);
    }

    fn remove_content<M: PrsMeter>(&mut self, meter: &mut M) -> Result<BigInt, M::Error> {
        univariate_images::remove_content(&mut self.0, meter)
    }

    fn product<M: PrsMeter>(&self, other: &Self, meter: &mut M) -> Result<Self, M::Error> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::default());
        }
        let len = self
            .0
            .len()
            .checked_add(other.0.len() - 1)
            .expect("product degree overflow");
        let mut coefficients = vec![BigInt::zero(); len];
        for (i, a) in self.0.iter().enumerate() {
            check_cancelled()?;
            if !a.is_zero() {
                for (j, b) in other.0.iter().enumerate() {
                    meter.step(1)?;
                    coefficients[i + j] += a * b;
                    meter.check_bits(coefficients[i + j].bits())?;
                }
            }
        }
        Ok(Self(coefficients))
    }

    fn factor_quotient<M: PrsMeter>(
        &self,
        meter: &mut M,
        divisor: &Self,
    ) -> Result<Self, M::Error> {
        Ok(self
            .exact_div_with_meter(divisor, meter)?
            .expect("primitive GCD divides in Z[x]"))
    }

    /// Exact integer division with work and coefficient bounds.
    pub fn exact_div_with_meter<M: PrsMeter>(
        &self,
        divisor: &Self,
        meter: &mut M,
    ) -> Result<Option<Self>, M::Error> {
        Ok(univariate_images::exact_div(&self.0, &divisor.0, meter)?.map(Self))
    }

    fn horner_sign<M: PrsMeter>(
        &self,
        numer: &BigInt,
        meter: &mut M,
        mut lift: impl FnMut(&BigInt, &M) -> Result<BigInt, M::Error>,
    ) -> Result<Sign, M::Error> {
        check_cancelled()?;
        let Some((lead, tail)) = self.0.split_last() else {
            return Ok(Sign::NoSign);
        };
        if numer.is_zero() {
            return Ok(self.0[0].sign());
        }
        let mut value = lead.clone();
        for coefficient in tail.iter().rev() {
            meter.step(1)?;
            value *= numer;
            value += lift(coefficient, meter)?;
            meter.check_bits(value.bits())?;
        }
        Ok(value.sign())
    }

    fn one_sided_sign<M: PrsMeter>(
        &self,
        point: &BigRational,
        above: bool,
        meter: &mut M,
    ) -> Result<Sign, M::Error> {
        let sign = self.eval_sign_at_rational_with_meter(point, meter)?;
        if sign != Sign::NoSign || self.is_zero() {
            return Ok(sign);
        }
        if point.is_zero() {
            for (i, coefficient) in self.0.iter().enumerate() {
                meter.step(1)?;
                if !coefficient.is_zero() {
                    let sign = coefficient.sign();
                    return Ok(if i % 2 == 1 && !above { -sign } else { sign });
                }
            }
        }
        // The first nonzero Taylor coefficient controls both one-sided signs.
        let mut derivative = self.derivative_with_meter(meter)?;
        let mut odd = true;
        loop {
            check_cancelled()?;
            let sign = derivative.eval_sign_at_rational_with_meter(point, meter)?;
            if sign != Sign::NoSign {
                return Ok(if odd && !above { -sign } else { sign });
            }
            derivative = derivative.derivative_with_meter(meter)?;
            odd = !odd;
        }
    }
}

fn exact_ratio(numerator: BigInt, denominator: &BigInt) -> BigInt {
    let quotient = &numerator / denominator;
    debug_assert_eq!(&quotient * denominator, numerator);
    quotient
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::linear::{dense_modular, normal_forms::DenseMatrix};

    fn poly(values: &[i64]) -> IntUniPoly {
        IntUniPoly::from_coefficients(values.iter().copied().map(BigInt::from))
    }

    fn rational(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn factored(roots: &[(i64, i64, usize)]) -> IntUniPoly {
        let mut p = UniPolynomial::one();
        for &(numer, denom, multiplicity) in roots {
            let linear = poly(&[-numer, denom]).to_uni_polynomial();
            for _ in 0..multiplicity {
                p = p.mul(&linear);
            }
        }
        IntUniPoly::from_uni_polynomial(&p).1
    }

    #[test]
    fn large_integer_intervals_rule_out_roots_without_claiming_irrational_witnesses() {
        let p = poly(&[-2, 0, 1]).to_uni_polynomial();
        assert_eq!(
            has_integer_root_in_interval(&p, &2.into(), &500.into(), 1),
            Ok(None)
        );
        assert_eq!(
            has_integer_root_in_interval(&p, &0.into(), &500.into(), 1),
            Err(IntegerRootError::Inconclusive)
        );
        let repeated = poly(&[4, -4, 1]).to_uni_polynomial();
        assert_eq!(
            has_integer_root_in_interval(&repeated, &0.into(), &500.into(), 1),
            Err(IntegerRootError::Inconclusive)
        );
        assert_eq!(
            has_integer_root_in_interval(&repeated, &2.into(), &500.into(), 1),
            Ok(Some(2.into()))
        );
    }

    #[test]
    fn conversion_preserves_orientation_and_exact_division_stays_integral() {
        let q = UniPolynomial::from_coefficients([rational(6, 5), rational(-12, 7)]);
        let (content, p) = IntUniPoly::from_uni_polynomial(&q);
        assert_eq!(content, BigInt::from(6));
        assert_eq!(p, poly(&[7, -10, 0, 0]));
        assert_eq!(p.to_uni_polynomial(), q.scale(&rational(35, 6)));
        assert_eq!(p.derivative(), poly(&[-10]));
        assert_eq!(p.negate(), poly(&[-7, 10]));
        let zero = IntUniPoly::default();
        assert_eq!(
            IntUniPoly::from_uni_polynomial(&UniPolynomial::zero()),
            (0.into(), zero.clone())
        );
        assert_eq!(zero.degree(), None);
        assert_eq!(zero.primitive_part(), zero);
        assert_eq!(zero.exact_div(&p), Some(zero.clone()));
        assert_eq!(p.exact_div(&zero), None);
        assert_eq!(p.exact_div(&poly(&[2])), None);
        assert_eq!(p.exact_div(&poly(&[0, 1])), None);
        assert_eq!(
            poly(&[7, -10, -14, 20]).exact_div(&p),
            Some(poly(&[1, 0, -2]))
        );
    }

    #[test]
    fn homogeneous_horner_and_at_infinity_agree_with_rational_evaluation() {
        let p = poly(&[8, -4, 2, -1]);
        let chain = sturm_chain(&p).unwrap();
        assert_eq!(p.eval_sign_at_neg_inf(), Sign::Plus);
        assert_eq!(p.eval_sign_at_pos_inf(), Sign::Minus);
        for shift in [0, 1, 5, 125] {
            for n in [-51, 0, 1, 2, 4, 30] {
                let numer = BigInt::from(n);
                let point = BigRational::new(numer.clone(), BigInt::one() << shift);
                let expected = p.to_uni_polynomial().evaluate(&point).numer().sign();
                assert_eq!(p.eval_sign_at_dyadic(&numer, shift).unwrap(), expected);
                assert_eq!(p.eval_sign_at_rational(&point).unwrap(), expected);
                assert_eq!(
                    sign_variations_dyadic(&chain, &numer, shift).unwrap(),
                    sign_variations(&chain, &point).unwrap()
                );
            }
        }
        let point = rational(-5, 7);
        assert_eq!(
            p.eval_sign_at_rational(&point).unwrap(),
            p.to_uni_polynomial().evaluate(&point).numer().sign()
        );
    }

    #[test]
    fn negative_divisor_and_defective_degree_drops_preserve_sturm_signs() {
        let p = poly(&[-1, 0, 0, 0, 1]);
        let q = poly(&[0, 0, -3]);
        assert_eq!(p.pseudo_rem_signed(&q).unwrap(), poly(&[1]));
        assert_eq!(p.pseudo_rem_signed(&q.negate()).unwrap(), poly(&[1]));
        assert_eq!(p.pseudo_rem_signed(&p).unwrap(), IntUniPoly::default());
        assert_eq!(
            sturm_chain(&p.negate()).unwrap(),
            [p.negate(), poly(&[0, 0, 0, -1]), poly(&[-1])]
        );
        assert_eq!(count_real_roots_in_interval(&p, None, None).unwrap(), 2);
        assert_eq!(
            count_real_roots_in_interval(&poly(&[1, 0, 0, 0, 1]), None, None).unwrap(),
            0
        );
    }

    #[test]
    fn cauchy_index_counts_oriented_jumps_not_the_polynomial_part() {
        let d = poly(&[-1, 0, 1]);
        let n = poly(&[0, 0, 0, 1]); // x³/(x²-1) has positive residues at both poles.
        let zero = BigRational::zero();
        assert_eq!(cauchy_index(&d, &n, None, None), Ok(Some(2)));
        assert_eq!(cauchy_index(&d.negate(), &n, None, None), Ok(Some(-2)));
        assert_eq!(cauchy_index(&d, &n, Some(&zero), None), Ok(Some(1)));
        assert_eq!(cauchy_index(&d, &n, None, Some(&zero)), Ok(Some(1)));
        assert_eq!(
            cauchy_index(&poly(&[0, 0, 1]), &poly(&[1]), None, None),
            Ok(Some(0))
        );
    }

    #[test]
    fn cauchy_index_rejects_vertex_poles_and_only_on_path_common_zeros() {
        let d = poly(&[0, -2, 1]);
        let n = poly(&[0, 1]);
        let (one, two, three) = (rational(1, 1), rational(2, 1), rational(3, 1));
        assert_eq!(cauchy_index(&d, &n, None, None), Ok(None));
        assert_eq!(cauchy_index(&d, &n, Some(&one), Some(&two)), Ok(None));
        assert_eq!(cauchy_index(&d, &n, Some(&two), Some(&three)), Ok(None));
        assert_eq!(cauchy_index(&d, &n, Some(&one), Some(&three)), Ok(Some(1)));
        assert_eq!(
            cauchy_index(&IntUniPoly::default(), &n, None, None),
            Ok(None)
        );
        assert_eq!(
            cauchy_index(&poly(&[1, 0, 1]), &IntUniPoly::default(), None, None),
            Ok(Some(0))
        );
    }

    #[test]
    fn reducible_cubic_refines_dyadic_widths_in_both_orientations() {
        let cubic = poly(&[0, -2, 0, 1]);
        let scaled = cubic.to_uni_polynomial().scale(&rational(-3, 7));
        let width = BigRational::new(BigInt::one(), BigInt::one() << 257usize);
        let (mut lo, mut hi) = (rational(1, 1), rational(2, 1));
        try_refine_bracket(&scaled, &mut lo, &mut hi, &width).unwrap();
        assert!(&hi - &lo <= width);
        assert!(scaled.evaluate(&lo).is_positive() && scaled.evaluate(&hi).is_negative());
        let narrowed = (lo.clone(), hi.clone());
        cubic
            .try_refine_bracket(&mut lo, &mut hi, &rational(1, 2))
            .unwrap();
        assert_eq!((lo, hi), narrowed);
        for (a, b) in [(-1, 1), (-1, 0), (0, 1), (0, 0)] {
            let (mut lo, mut hi) = (rational(a, 2), rational(b, 2));
            cubic.try_refine_bracket(&mut lo, &mut hi, &width).unwrap();
            assert!(lo.is_zero() && hi.is_zero());
        }
    }

    #[test]
    fn invalid_or_cancelled_refinement_does_not_discard_the_bracket() {
        let p = poly(&[-2, 0, 1]);
        let (mut lo, mut hi) = (rational(1, 1), rational(2, 1));
        let width = rational(1, 32);
        assert_eq!(
            p.try_refine_bracket(&mut hi, &mut lo, &width),
            Err(BracketError::InvalidBracket)
        );
        assert_eq!(
            p.try_refine_bracket(&mut lo, &mut hi, &BigRational::zero()),
            Err(BracketError::NonPositiveWidth)
        );
        for invalid in [poly(&[1, 0, 1]), IntUniPoly::default()] {
            assert_eq!(
                invalid.try_refine_bracket(&mut lo, &mut hi, &width),
                Err(BracketError::InvalidBracket)
            );
        }
        let interrupted = symrs_core::with_timeout(Duration::ZERO, || {
            p.try_refine_bracket(&mut lo, &mut hi, &width)
        });
        assert_eq!(
            interrupted,
            Err(BracketError::Cancelled(Cancelled::timeout()))
        );
        assert_eq!((&lo, &hi), (&rational(1, 1), &rational(2, 1)));
        p.try_refine_bracket(&mut lo, &mut hi, &width).unwrap();
        assert!(&hi - &lo <= width);
    }

    #[test]
    fn sturm_matches_rational_division_across_interrupted_regular_runs() {
        // Degrees 6, 5, 3, 2, 1, 0 require a fresh regular run after the gap.
        let p = poly(&[1, 1, 0, 1, 0, 0, 1]);
        let chain = sturm_chain(&p).unwrap();
        let degrees: Vec<_> = chain.iter().filter_map(IntUniPoly::degree).collect();
        assert_eq!(degrees, [6, 5, 3, 2, 1, 0]);
        for triple in chain.windows(3) {
            let a = triple[0].to_uni_polynomial();
            let b = triple[1].to_uni_polynomial();
            let (_, remainder) = a.div_rem(&b).unwrap();
            assert_eq!(
                triple[2],
                IntUniPoly::from_uni_polynomial(&remainder.neg()).1
            );
        }
    }

    #[test]
    fn yun_layers_group_equal_multiplicities_and_skip_gaps() {
        let p = factored(&[(-3, 2, 1), (0, 1, 3), (2, 1, 3), (1, 3, 7)]);
        let scaled = IntUniPoly::from_coefficients(p.coefficients().iter().map(|c| c * -12));
        assert_eq!(
            square_free_decomposition(&scaled).unwrap(),
            [
                (poly(&[3, 2]), 1),
                (poly(&[0, -2, 1]), 3),
                (poly(&[-1, 3]), 7)
            ]
        );
        let repeated = factored(&[(0, 1, 2), (2, 1, 2), (1, 3, 6)]);
        let chain = sturm_chain(&scaled).unwrap();
        assert_eq!(chain.last().unwrap().degree(), repeated.degree());
        assert_eq!(
            primitive_gcd(&scaled, &scaled.derivative()).unwrap(),
            repeated
        );
        assert!(chain[0].exact_div(chain.last().unwrap()).is_some());
        assert_eq!(primitive_gcd(&scaled, &IntUniPoly::default()).unwrap(), p);
        assert!(square_free_decomposition(&poly(&[42])).unwrap().is_empty());
    }

    #[test]
    fn descartes_counts_each_open_half_axis_and_the_origin_separately() {
        let zero = BigRational::zero();
        for (coefficients, negative, origin, positive) in [
            (&[][..], 0, 0, 0),
            (&[4], 0, 0, 0),
            (&[0, 0, -4], 0, 1, 0),
            (&[0, 0, 0, 2, 0, -1], 1, 1, 1),
            (&[0, 0, -1, 0, 0, -1], 1, 1, 0),
            (&[-1, 0, 0, 1], 0, 0, 1),
            // One side is inconclusive: no real roots, a double root, or two roots.
            (&[7, 2, 3], 0, 0, 0),
            (&[1, 2, 1], 1, 0, 0),
            (&[2, -3, 1], 0, 0, 2),
        ] {
            let p = poly(coefficients);
            for (lower, upper, expected) in [
                (None, Some(&zero), negative),
                (Some(&zero), None, positive),
                (None, None, negative + origin + positive),
            ] {
                assert_eq!(
                    count_real_roots_in_interval(&p, lower, upper).unwrap(),
                    expected,
                    "{p:?} on ({lower:?}, {upper:?})",
                );
            }
        }
    }

    struct ArithmeticBudget {
        steps: usize,
        bits: u64,
    }

    impl PrsMeter for ArithmeticBudget {
        type Error = Box<dyn std::error::Error>;

        fn height_bounded(&self) -> bool {
            self.bits != u64::MAX
        }

        fn step(&mut self, count: usize) -> Result<(), Self::Error> {
            check_cancelled()?;
            self.steps = self
                .steps
                .checked_sub(count)
                .ok_or("arithmetic budget exceeded")?;
            Ok(())
        }

        fn check_bits(&self, bits: u64) -> Result<(), Self::Error> {
            if bits > self.bits {
                return Err("height budget exceeded".into());
            }
            Ok(())
        }
    }

    #[test]
    fn sign_definite_axes_and_their_subintervals_need_no_arithmetic() {
        let mut signs_only = ArithmeticBudget { steps: 0, bits: 0 };
        let zero = BigRational::zero();
        let (one, two) = (rational(1, 1), rational(2, 1));
        let (minus_one, minus_two, minus_five) =
            (rational(-1, 1), rational(-2, 1), rational(-5, 1));
        for degree in [40usize, 98, 196, 392] {
            let p = IntUniPoly::from_coefficients((0..=degree).map(|i| {
                if i.is_multiple_of(2) {
                    (BigInt::one() << (512 + i)) + (i + 1)
                } else {
                    BigInt::zero()
                }
            }));
            for (lower, upper) in [
                (None, None),
                (None, Some(&zero)),
                (Some(&zero), None),
                (Some(&one), None),
                (Some(&one), Some(&two)),
                (None, Some(&minus_one)),
                (Some(&minus_five), Some(&minus_two)),
            ] {
                let count =
                    count_real_roots_in_interval_with_meter(&p, lower, upper, &mut signs_only);
                assert_eq!(count.unwrap(), 0);
            }

            // An odd term makes the opposite half-axis inconclusive.
            for (odd, lower, upper) in [
                (3, rational(1, 3), rational(3, 2)),
                (-3, rational(-7, 3), rational(-1, 2)),
            ] {
                let mut asymmetric = p.clone();
                asymmetric.0[degree - 1] = odd.into();
                let count = count_real_roots_in_interval_with_meter(
                    &asymmetric,
                    Some(&lower),
                    Some(&upper),
                    &mut signs_only,
                );
                assert_eq!(count.unwrap(), 0);
            }
        }
    }

    #[test]
    fn a_sign_definite_synthetic_quotient_stops_the_shift_early() {
        let degree = 1024;
        let mut coefficients = vec![BigInt::zero(); degree + 1];
        coefficients[degree] = BigInt::one();
        coefficients[0] = -BigInt::one();
        let p = IntUniPoly::from_coefficients(coefficients);
        let mut budget = ArithmeticBudget {
            steps: degree,
            bits: 1,
        };
        let count =
            count_real_roots_in_interval_with_meter(&p, Some(&rational(1, 1)), None, &mut budget);
        assert_eq!(count.unwrap(), 0);
    }

    #[test]
    fn shifted_rays_need_at_most_one_triangular_taylor_pass() {
        for (numer, denom, degree) in [(1, 1, 20usize), (3, 2, 48), (-7, 3, 96)] {
            let endpoint = rational(numer, denom);
            let mut p = factored(&[(numer, denom, degree)]);
            let perturbation = factored(&[(numer, denom, degree / 2)]);
            for (coefficient, term) in p.0.iter_mut().zip(perturbation.0) {
                *coefficient += term;
            }
            p.0[0] += 1;
            let outside = &endpoint + rational(numer.signum(), 1);
            for far in [None, Some(&outside)] {
                let (lower, upper) = if numer > 0 {
                    (Some(&endpoint), far)
                } else {
                    (far, Some(&endpoint))
                };
                let mut budget = ArithmeticBudget {
                    steps: degree * (degree + 1) / 2,
                    bits: u64::MAX,
                };
                let count = count_real_roots_in_interval_with_meter(&p, lower, upper, &mut budget);
                assert_eq!(count.unwrap(), 0);
                assert!(budget.steps < degree * (degree + 1) / 2);
                let mut narrow = ArithmeticBudget {
                    steps: usize::MAX,
                    bits: 1,
                };
                assert!(
                    count_real_roots_in_interval_with_meter(&p, lower, upper, &mut narrow).is_err()
                );
            }
            // Moving the constant through zero creates one root on the outward ray.
            p.0[0] -= 2;
            let (lo, hi) = if numer > 0 {
                (&endpoint, &outside)
            } else {
                (&outside, &endpoint)
            };
            assert_eq!(
                count_real_roots_in_interval(&p, Some(lo), Some(hi)).unwrap(),
                1
            );
        }
    }

    #[test]
    fn subintervals_do_not_inherit_single_roots_or_ignore_repeated_roots() {
        for sign in [1, -1] {
            let (lo, hi) = if sign > 0 {
                (rational(1, 1), rational(2, 1))
            } else {
                (rational(-2, 1), rational(-1, 1))
            };
            for (p, expected) in [
                (poly(&[-3, sign]), 0),
                (poly(&[-3, 2 * sign]), 1),
                (factored(&[(sign, 1, 4), (2 * sign, 1, 2)]), 0),
                (factored(&[(3 * sign, 2, 20)]), 1),
                (
                    factored(&[(5 * sign, 4, 3), (3 * sign, 2, 2), (7 * sign, 4, 5)]),
                    3,
                ),
            ] {
                assert_eq!(
                    count_real_roots_in_interval(&p, Some(&lo), Some(&hi)).unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn open_intervals_exclude_repeated_endpoint_roots() {
        let p = factored(&[(0, 1, 2), (1, 1, 4), (2, 1, 3)]);
        let chain = sturm_chain(&p).unwrap();
        let (zero, one, two) = (rational(0, 1), rational(1, 1), rational(2, 1));
        assert_eq!(sign_variations(&chain, &one).unwrap(), 0);
        assert_eq!(sign_variations_one_sided(&chain, &one, false).unwrap(), 2);
        assert_eq!(sign_variations_one_sided(&chain, &one, true).unwrap(), 1);
        for (lower, upper, expected) in [
            (None, None, 3),
            (None, Some(&two), 2),
            (Some(&zero), None, 2),
            (Some(&zero), Some(&two), 1),
            (Some(&one), Some(&one), 0),
            (Some(&two), Some(&one), 0),
            (Some(&zero), Some(&one), 0),
        ] {
            assert_eq!(
                count_real_roots_in_interval(&p, lower, upper).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn tarski_matches_direct_sign_sums_at_distinct_rational_roots() {
        let roots = [(-5, 3, 2), (-1, 1, 3), (0, 1, 1), (1, 2, 2), (4, 1, 1)];
        let p = factored(&roots).negate();
        let points = roots.map(|(n, d, _)| rational(n, d));
        let bounds = [
            None,
            Some(&points[0]),
            Some(&points[2]),
            Some(&points[3]),
            Some(&points[4]),
        ];
        let high = factored(&[(-1, 1, 5), (1, 2, 4), (2, 1, 3)]);
        for query in [
            poly(&[1]),
            poly(&[-2]),
            poly(&[0, 1]),
            poly(&[1, -1, -2]),
            high,
            p.clone(),
            poly(&[]),
        ] {
            let rational_query = query.to_uni_polynomial();
            for lo in bounds {
                for hi in bounds {
                    let expected = points
                        .iter()
                        .filter(|&x| lo.is_none_or(|a| a < x) && hi.is_none_or(|b| x < b))
                        .map(|x| match rational_query.evaluate(x).numer().sign() {
                            Sign::Minus => -1,
                            Sign::NoSign => 0,
                            Sign::Plus => 1,
                        })
                        .sum::<i64>();
                    assert_eq!(
                        tarski_query(&p, &query, lo, hi).unwrap(),
                        expected,
                        "q={query:?}, ({lo:?},{hi:?})"
                    );
                }
            }
        }
    }

    // Independent determinant definition: keep the high columns of the
    // truncated Sylvester matrix followed by the column for the requested power.
    fn sylvester_minor(a: &IntUniPoly, b: &IntUniPoly, index: usize, power: usize) -> BigInt {
        let (m, n) = (a.degree().unwrap(), b.degree().unwrap());
        let size = m + n - 2 * index;
        let mut entries = Vec::new();
        for (p, rows) in [(a, n - index), (b, m - index)] {
            for shift in (0..rows).rev() {
                for column in ((index + 1)..(m + n - index)).rev().chain([power]) {
                    let value = column
                        .checked_sub(shift)
                        .and_then(|i| p.coefficients().get(i));
                    entries.push(value.cloned().unwrap_or_default());
                }
            }
        }
        let matrix = DenseMatrix::new(size, size, entries).unwrap();
        dense_modular::determinant(&matrix).unwrap().unwrap()
    }

    #[test]
    fn resultants_and_discriminants_match_sylvester_determinants() {
        let samples = [
            poly(&[-7]),
            poly(&[2, -3]),
            poly(&[5, 0, 0, -6]),
            poly(&[4, 0, 2]),
            poly(&[2, -1, -5, 0, 3]),
            poly(&[1, 0, -1, 0, 0, 2]),
            poly(&[5, 0, 0, 0, 0, 0, -6]),
        ];
        for a in &samples {
            for b in &samples {
                assert_eq!(
                    resultant(a, b).unwrap(),
                    sylvester_minor(a, b, 0, 0),
                    "{a:?}, {b:?}"
                );
            }
            let n = a.degree().unwrap();
            if n > 0 {
                let det = sylvester_minor(a, &a.derivative(), 0, 0);
                let sign = if n * (n - 1) / 2 % 2 == 0 { 1 } else { -1 };
                assert_eq!(
                    discriminant(a).unwrap() * a.leading_coeff().unwrap(),
                    det * sign
                );
            }
        }
        assert_eq!(resultant(&samples[0], &poly(&[])).unwrap(), BigInt::zero());
        assert_eq!(discriminant(&poly(&[1])).unwrap(), BigInt::zero());
        assert_eq!(discriminant(&poly(&[1, -2, 1])).unwrap(), BigInt::zero());
    }

    #[test]
    fn habicht_preserves_defective_members_regular_rescalings_and_zeros() {
        let p = poly(&[0, -1, 0, 1]);
        assert_eq!(
            sturm_habicht_sequence(&p, &p.derivative()).unwrap(),
            [poly(&[4]), poly(&[0, 6]), p.derivative(), p]
        );
        for p in [
            poly(&[5, 0, 0, 0, 0, -3]),
            poly(&[1, 2, 0, -4, 0, 2]),
            poly(&[0, 0, 0, 2, 0, 0, -3]),
            poly(&[2, 0, 0, 0, -1, 0, 0, 0, 2]),
        ] {
            for q in [p.derivative(), poly(&[-2, 1, -3]), poly(&[-7])] {
                let indexed = sturm_habicht_sequence(&p, &q).unwrap();
                let d = p.degree().unwrap();
                assert_eq!(indexed[d], p);
                assert_eq!(indexed[d - 1], q);
                for (j, member) in indexed.iter().enumerate().take(q.degree().unwrap()) {
                    let distance = d - j;
                    let sign = if distance * (distance - 1) / 2 % 2 == 0 {
                        1
                    } else {
                        -1
                    };
                    let expected = IntUniPoly::from_coefficients(
                        (0..=j).map(|k| sylvester_minor(&p, &q, j, k) * sign),
                    );
                    assert_eq!(member, &expected, "p={p:?}, q={q:?}, j={j}");
                }
            }
        }
    }

    #[test]
    fn dyadic_radius_uses_distance_not_just_maximum_coefficient() {
        let mut coefficients = vec![BigInt::zero(); 33];
        coefficients[0] = -(BigInt::one() << 4096usize);
        coefficients[32] = BigInt::one();
        let p = IntUniPoly::from_coefficients(coefficients);
        let e = cauchy_bound_power_of_two(&p);
        assert!(e > 128 && e <= 130);
        let bound = BigInt::one() << e;
        assert_eq!(p.eval_sign_at_dyadic(&bound, 0).unwrap(), Sign::Plus);
        assert_eq!(p.eval_sign_at_dyadic(&-bound, 0).unwrap(), Sign::Plus);
    }

    #[test]
    fn cancellation_reaches_all_prs_entry_points() {
        let p = poly(&[1, 2, 3]);
        let q = p.derivative();
        symrs_core::with_timeout(Duration::ZERO, || {
            assert!(primitive_gcd(&p, &q).is_err());
            assert!(square_free_decomposition(&p).is_err());
            assert!(cauchy_index(&p, &q, None, None).is_err());
            assert!(IntUniPoly::try_from_uni_polynomial(&p.to_uni_polynomial()).is_err());
            assert!(sturm_chain(&p).is_err());
            assert!(sturm_habicht_sequence(&p, &q).is_err());
            assert!(resultant(&p, &q).is_err());
            assert!(discriminant(&p).is_err());
            assert!(count_real_roots_in_interval(&p, None, None).is_err());
            assert!(tarski_query(&p, &q, None, None).is_err());
            assert!(p.eval_sign_at_dyadic(&BigInt::one(), 10).is_err());
        });
    }

    #[test]
    fn dense_large_coefficients_stay_within_the_hadamard_envelope() {
        for n in [8usize, 16, 24, 32] {
            let mut state = 0x2d0f_fa2b_b177_0ccd_5a87_9e13_942c_b71du128;
            let p = IntUniPoly::from_coefficients((0..=n).map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let c = BigInt::from((state >> 33) | (1u128 << 95));
                if i % 3 == 0 { -c } else { c }
            }));
            let start = Instant::now();
            let chain = sturm_chain(&p).unwrap();
            let sturm = start.elapsed();
            let start = Instant::now();
            let habicht = sturm_habicht_sequence(&p, &p.derivative()).unwrap();
            let indexed = start.elapsed();
            let start = Instant::now();
            let gcd = primitive_gcd(&p, &p.derivative()).unwrap();
            let gcd_time = start.elapsed();
            assert_eq!(gcd, poly(&[1]));
            let start = Instant::now();
            let res = resultant(&p, &p.derivative()).unwrap();
            let resultant_time = start.elapsed();
            // These degrees are multiples of four, so H_0 = Res(p, p′).
            assert_eq!(habicht[0].leading_coeff(), Some(&res));
            let peak_bits = |polys: &[IntUniPoly]| {
                polys
                    .iter()
                    .flat_map(IntUniPoly::coefficients)
                    .map(BigInt::bits)
                    .max()
                    .unwrap()
            };
            let (primitive_bits, determinant_bits) = (peak_bits(&chain), peak_bits(&habicht));
            // Every minor has at most 2n-1 rows, each with <= n+1 entries of
            // at most 96 + ceil(log2 n) bits (including differentiation).
            let bound = (2 * n - 1) as u64
                * (96
                    + u64::from(n.next_power_of_two().ilog2())
                    + u64::from((n + 1).next_power_of_two().ilog2()).div_ceil(2));
            eprintln!(
                "degree={n} sturm={sturm:?} peak={primitive_bits} bits habicht={indexed:?} peak={determinant_bits} bits bound={bound} gcd={gcd_time:?} resultant={resultant_time:?}"
            );
            assert_eq!(chain.len(), n + 1);
            assert_eq!(habicht.len(), n + 1);
            assert!(primitive_bits <= determinant_bits && determinant_bits <= bound);
            assert!(chain.iter().all(|member| member.content().is_one()));
            assert!(!habicht[0].is_zero());
        }
    }
}
