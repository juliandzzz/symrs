//! Composed resultants via Newton sums. The roots are scaled to algebraic
//! integers so that the only divisions in power-sum inversion are exact.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::check_cancelled;

use super::{ExtensionError, IntUniPoly, UniPolynomial};

#[derive(Clone, Copy)]
pub(super) enum Composition {
    Sum,
    Product,
}

impl Composition {
    /// The monic polynomial with roots a_i + b_j or a_i b_j, including multiplicities.
    pub(super) fn resultant(
        self,
        a: &IntUniPoly,
        b: &IntUniPoly,
    ) -> Result<UniPolynomial, ExtensionError> {
        let a = a.coefficients();
        let b = b.coefficients();
        let (m, n) = (a.len() - 1, b.len() - 1);
        let degree = checked_degree(m, n)?;
        let scale = &a[m] * &b[n];
        // For sums scale both root sets by AB. For products scale each by
        // its own leading coefficient, giving the same output scale AB.
        let one = BigInt::one();
        let (left, right) = match self {
            Self::Sum => (&b[n], &a[m]),
            Self::Product => (&one, &one),
        };
        let x = power_sums(a, left, degree)?;
        let y = power_sums(b, right, degree)?;
        let mut moments = Vec::with_capacity(degree + 1);
        for k in 0..=degree {
            check_cancelled()?;
            let moment = match self {
                Self::Sum => binomial_convolution(&x, &y, k)?,
                Self::Product => &x[k] * &y[k],
            };
            moments.push(moment);
        }
        from_moments(&moments, &scale)
    }
}

// The embeddings of Q[t]/(f) restrict transitively to Q[g(t)]. Thus
// Res_t(f(t), x - g(t)) is a power of one irreducible polynomial, even
// when several conjugates have the same image. No refactorization is needed.
pub(super) fn image(f: &UniPolynomial, g: &UniPolynomial) -> Result<UniPolynomial, ExtensionError> {
    use crate::rational::univariate_prs::square_free_decomposition;
    use crate::{EliminationError, PolynomialError, RationalFunctionError, Symbol};

    let t = Symbol::new("_qqbar_t");
    let x = Symbol::new("_qqbar_x");
    let relation =
        UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&x) - g.to_polynomial(&t);
    let norm =
        crate::resultant(&f.to_polynomial(&t), &relation, &t).map_err(|error| match error {
            EliminationError::Cancelled(e)
            | EliminationError::Polynomial(PolynomialError::Cancelled(e))
            | EliminationError::RationalFunction(RationalFunctionError::Polynomial(
                PolynomialError::Cancelled(e),
            )) => ExtensionError::Cancelled(e),
            EliminationError::ResourceLimit { .. }
            | EliminationError::Polynomial(PolynomialError::ResourceLimit(_)) => {
                ExtensionError::ResourceLimit
            }
            _ => ExtensionError::CertificationFailed,
        })?;
    let norm = UniPolynomial::from_polynomial(&norm, &x, usize::MAX)
        .map_err(|_| ExtensionError::CertificationFailed)?;
    let primitive = IntUniPoly::try_from_uni_polynomial(&norm)?;
    match square_free_decomposition(&primitive)?.as_slice() {
        [(factor, _)] => Ok(factor.to_monic()),
        _ => Err(ExtensionError::CertificationFailed),
    }
}

pub(super) fn checked_degree(a: usize, b: usize) -> Result<usize, ExtensionError> {
    a.checked_mul(b)
        .filter(|&degree| {
            degree < crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<BigRational>()
                && u32::try_from(degree).is_ok()
        })
        .ok_or(ExtensionError::ResourceLimit)
}

fn power_sums(
    coefficients: &[BigInt],
    extra: &BigInt,
    count: usize,
) -> Result<Vec<BigInt>, ExtensionError> {
    let degree = coefficients.len() - 1;
    let scale = extra * &coefficients[degree];
    let mut weight = extra.clone();
    let mut descending = Vec::with_capacity(degree);
    for c in coefficients[..degree].iter().rev() {
        check_cancelled()?;
        descending.push(c * &weight);
        weight *= &scale;
    }
    let mut sums = Vec::with_capacity(count + 1);
    sums.push(BigInt::from(degree));
    for k in 1..=count {
        check_cancelled()?;
        let mut sum = BigInt::zero();
        for (c, s) in descending.iter().zip(sums[1..].iter().rev()) {
            sum -= c * s;
        }
        if k <= degree {
            sum -= &descending[k - 1] * k;
        }
        sums.push(sum);
    }
    Ok(sums)
}

fn binomial_convolution(x: &[BigInt], y: &[BigInt], k: usize) -> Result<BigInt, ExtensionError> {
    let mut choose = BigInt::one();
    let mut sum = BigInt::zero();
    for (j, a) in x[..=k].iter().enumerate() {
        check_cancelled()?;
        sum += &choose * a * &y[k - j];
        choose = choose * (k - j) / (j + 1);
    }
    Ok(sum)
}

fn from_moments(moments: &[BigInt], scale: &BigInt) -> Result<UniPolynomial, ExtensionError> {
    let mut descending = Vec::with_capacity(moments.len());
    descending.push(BigInt::one());
    for k in 1..moments.len() {
        check_cancelled()?;
        let mut sum = BigInt::zero();
        for (c, s) in descending.iter().zip(moments[1..=k].iter().rev()) {
            sum -= c * s;
        }
        if !(&sum % k).is_zero() {
            return Err(ExtensionError::CertificationFailed);
        }
        descending.push(sum / k);
    }
    let mut denominator = BigInt::one();
    let mut result = Vec::with_capacity(moments.len());
    for c in descending {
        check_cancelled()?;
        result.push(BigRational::new(c, denominator.clone()));
        denominator *= scale;
    }
    result.reverse();
    Ok(UniPolynomial::from_coefficients(result))
}

// log₂ M(f)/deg(f) is the absolute logarithmic height of a root and scales
// linearly under powers. If k squarings remain, even ignoring intervening
// multiplications by the base gives a 2^k lower bound on this growth.
pub(super) fn check_power_storage(poly: &IntUniPoly, squarings: u32) -> Result<(), ExtensionError> {
    let c = poly.coefficients();
    let degree = c.len() - 1;
    let edge = c[0].bits().max(c[degree].bits());
    let height = c.iter().map(BigInt::bits).max().unwrap_or_default();
    // max(|a₀|, |a_d|, H/2^d) ≤ M(f) ≤ (d+1)H ≤ 2^d H.
    let lower = edge
        .max(height.saturating_sub(degree as u64))
        .saturating_sub(1);
    let capacity = 8 * crate::MAX_DENSE_WORKSPACE_BYTES as u128 + degree as u128;
    if (u128::from(lower) << squarings) > capacity * degree as u128 {
        return Err(ExtensionError::ResourceLimit);
    }
    Ok(())
}

// If f(t)=h(t^n), then h is already irreducible; no resultant or factorization
// is needed to raise the chosen root to the n-th power.
pub(super) fn deflate(poly: &IntUniPoly, n: u32) -> Option<UniPolynomial> {
    let stride = n as usize;
    let c = poly.coefficients();
    if !(c.len() - 1).is_multiple_of(stride)
        || c.iter()
            .enumerate()
            .any(|(i, a)| !a.is_zero() && !i.is_multiple_of(stride))
    {
        return None;
    }
    Some(UniPolynomial::from_coefficients(
        c.iter()
            .step_by(stride)
            .cloned()
            .map(BigRational::from_integer),
    ))
}

pub(super) fn reflected(poly: &IntUniPoly) -> IntUniPoly {
    let c = poly.coefficients();
    IntUniPoly::from_coefficients(c.iter().enumerate().map(|(i, a)| {
        if (c.len() - 1 - i).is_multiple_of(2) {
            a.clone()
        } else {
            -a
        }
    }))
}

// Distinct conjugates collide under squaring iff f(x) and f(-x) have a common
// root. By irreducibility this is precisely the even case (zero is handled earlier).
pub(super) fn square(poly: &IntUniPoly) -> Result<UniPolynomial, ExtensionError> {
    if let Some(deflated) = deflate(poly, 2) {
        return Ok(deflated);
    }
    let product = poly
        .to_uni_polynomial()
        .try_mul(&reflected(poly).to_uni_polynomial())
        .map_err(|error| match error {
            crate::PolynomialError::Cancelled(e) => ExtensionError::Cancelled(e),
            _ => ExtensionError::ResourceLimit,
        })?;
    Ok(UniPolynomial::from_coefficients(
        product.coefficients().iter().step_by(2).cloned(),
    ))
}
