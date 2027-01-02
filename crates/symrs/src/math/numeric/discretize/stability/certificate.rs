//! Exact polynomial certificates for Runge–Kutta and Fourier stability.

use num_rational::BigRational;
use num_traits::Signed;
use symrs_algebra::rational::univariate_prs::{
    IntUniPoly, sign_variations, sign_variations_inf, sign_variations_one_sided,
    square_free_decomposition, sturm_chain,
};
use symrs_algebra::{
    RationalFunction, linear::matrix::RationalFunctionMatrix, rational::univariate::UniPolynomial,
};
use symrs_core::Cancelled;

use super::StabilityError;

/// The reduced stability function `P(z)/Q(z)`, normalized to `Q(0)=1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StabilityFunction {
    numerator: UniPolynomial,
    denominator: UniPolynomial,
}

impl StabilityFunction {
    pub(super) fn reduced(p: UniPolynomial, q: UniPolynomial) -> Self {
        let gcd = p.gcd(&q);
        let q = q.exact_quotient(&gcd).unwrap();
        let scale = q.coefficient(0).recip();
        Self {
            numerator: p.exact_quotient(&gcd).unwrap().scale(&scale),
            denominator: q.scale(&scale),
        }
    }

    pub const fn numerator(&self) -> &UniPolynomial {
        &self.numerator
    }

    pub const fn denominator(&self) -> &UniPolynomial {
        &self.denominator
    }

    /// `|Q(iy)|² − |P(iy)|²`, as a polynomial in `y²`.
    pub fn e_polynomial(&self) -> UniPolynomial {
        squared_at_imaginary(&self.denominator).sub(&squared_at_imaginary(&self.numerator))
    }

    /// Checks the closed left half-plane; Hurwitz is applied to the reflected
    /// denominator `Q(−z)` so all poles of R must have strictly positive real part.
    pub fn is_a_stable(&self) -> Result<bool, StabilityError> {
        if self.numerator.degree() > self.denominator.degree()
            || !nonnegative_half_line(&self.e_polynomial())?
        {
            return Ok(false);
        }
        let reflected = UniPolynomial::from_coefficients(
            self.denominator
                .coefficients()
                .iter()
                .enumerate()
                .map(|(i, c)| if i.is_multiple_of(2) { c.clone() } else { -c }),
        );
        is_hurwitz(&reflected)
    }

    pub fn is_l_stable(&self) -> Result<bool, StabilityError> {
        Ok(self.numerator.degree() < self.denominator.degree() && self.is_a_stable()?)
    }
}

/// Transforms `[-1,1)` to `[0,+∞)` and checks `p(1)` separately.
pub(super) fn nonnegative_cosine(poly: &UniPolynomial) -> Result<bool, Cancelled> {
    let Some(degree) = poly.degree() else {
        return Ok(true);
    };
    if poly.evaluate(&q(1)).is_negative() {
        return Ok(false);
    }
    let x_minus_one = UniPolynomial::from_coefficients([q(-1), q(1)]);
    let x_plus_one = UniPolynomial::from_coefficients([q(1), q(1)]);
    let mut positive_powers = vec![UniPolynomial::one()];
    for i in 0..degree {
        positive_powers.push(positive_powers[i].mul(&x_plus_one));
    }
    let mut left = UniPolynomial::one();
    let mut mapped = UniPolynomial::zero();
    for (i, c) in poly.coefficients().iter().enumerate() {
        mapped = mapped.add(&left.mul(&positive_powers[degree - i]).scale(c));
        left = left.mul(&x_minus_one);
    }
    nonnegative_half_line(&mapped)
}

pub(super) fn positive_cosine(poly: &UniPolynomial) -> Result<bool, Cancelled> {
    if !(poly.evaluate(&q(-1)).is_positive() && poly.evaluate(&q(1)).is_positive()) {
        return Ok(false);
    }
    let (_, p) = IntUniPoly::from_uni_polynomial(poly);
    let chain = sturm_chain(&p)?;
    Ok(sign_variations(&chain, &q(-1))? == sign_variations(&chain, &q(1))?)
}

fn squared_at_imaginary(poly: &UniPolynomial) -> UniPolynomial {
    let part = |offset| {
        UniPolynomial::from_coefficients(
            poly.coefficients()
                .iter()
                .skip(offset)
                .step_by(2)
                .enumerate()
                .map(|(i, c)| if i.is_multiple_of(2) { c.clone() } else { -c }),
        )
    };
    let (a, b) = (part(0), part(1));
    a.mul(&a)
        .add(&b.mul(&b).mul(&UniPolynomial::monomial(1, q(1))))
}

fn is_hurwitz(poly: &UniPolynomial) -> Result<bool, StabilityError> {
    let degree = poly.degree().unwrap();
    let scale = poly.leading_coefficient().unwrap().recip();
    let descending: Vec<_> = poly
        .coefficients()
        .iter()
        .rev()
        .map(|c| c * &scale)
        .collect();
    for size in 1..=degree {
        let mut entries = Vec::with_capacity(size * size);
        for i in 0..size {
            for j in 0..size {
                let value = (2 * j + 1)
                    .checked_sub(i)
                    .and_then(|k| descending.get(k))
                    .cloned()
                    .unwrap_or_default();
                entries.push(RationalFunction::from(value));
            }
        }
        let matrix = RationalFunctionMatrix::new(size, size, entries)?;
        if !matrix.determinant()?.as_rational().unwrap().is_positive() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn nonnegative_half_line(poly: &UniPolynomial) -> Result<bool, Cancelled> {
    if poly.leading_coefficient().is_some_and(Signed::is_negative) {
        return Ok(false);
    }
    // Only odd-multiplicity zeros strictly above zero change the sign.
    let (_, p) = IntUniPoly::from_uni_polynomial(poly);
    for (factor, multiplicity) in square_free_decomposition(&p)? {
        if multiplicity % 2 == 0 {
            continue;
        }
        let chain = sturm_chain(&factor)?;
        if sign_variations_one_sided(&chain, &q(0), true)? > sign_variations_inf(&chain, true)? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_stability_is_not_a_certificate() {
        let p = UniPolynomial::from_coefficients([q(1), q(0), q(1)]);
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(positive_cosine(&p).is_err());
            assert!(nonnegative_half_line(&p).is_err());
        });
    }

    #[test]
    fn sturm_distinguishes_even_touches_from_sign_changes_and_endpoint_poles() {
        let p = UniPolynomial::from_coefficients([q(-1), q(2)]);
        assert!(nonnegative_cosine(&p.mul(&p)).unwrap());
        assert!(!nonnegative_cosine(&p).unwrap());
        assert!(!positive_cosine(&p.mul(&p)).unwrap());
        let at_zero = UniPolynomial::monomial(1, q(1));
        assert!(nonnegative_half_line(&at_zero).unwrap());
        let p = UniPolynomial::from_coefficients([q(1), q(0), q(1)]);
        assert!(!is_hurwitz(&p).unwrap());
    }
}
