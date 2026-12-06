//! Exact polynomial certificates for Runge–Kutta and Fourier stability.

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::{
    RationalFunction, linear::matrix::RationalFunctionMatrix, rational::univariate::UniPolynomial,
};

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
            || !nonnegative_half_line(&self.e_polynomial())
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
pub(super) fn nonnegative_cosine(poly: &UniPolynomial) -> bool {
    let Some(degree) = poly.degree() else {
        return true;
    };
    if poly.evaluate(&q(1)).is_negative() {
        return false;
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

pub(super) fn positive_cosine(poly: &UniPolynomial) -> bool {
    if !(poly.evaluate(&q(-1)).is_positive() && poly.evaluate(&q(1)).is_positive()) {
        return false;
    }
    let Some(degree) = poly.degree() else {
        return false;
    };
    if degree == 0 {
        return true;
    }
    let sequence = sturm(poly);
    variations(sequence.iter().map(|p| p.evaluate(&q(-1))))
        == variations(sequence.iter().map(|p| p.evaluate(&q(1))))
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

fn nonnegative_half_line(poly: &UniPolynomial) -> bool {
    let Some(leading) = poly.leading_coefficient() else {
        return true;
    };
    if leading.is_negative() {
        return false;
    }
    let mut repeated = poly.gcd(&poly.derivative());
    let mut layer = poly.exact_quotient(&repeated).unwrap();
    let mut odd = true;
    while layer.degree().is_some_and(|d| d != 0) {
        let next_layer = layer.gcd(&repeated);
        if odd && has_positive_root(&layer.exact_quotient(&next_layer).unwrap()) {
            return false;
        }
        repeated = repeated.exact_quotient(&next_layer).unwrap();
        layer = next_layer;
        odd = !odd;
    }
    true
}

fn has_positive_root(poly: &UniPolynomial) -> bool {
    if poly.degree().is_none_or(|d| d == 0) {
        return false;
    }
    let sequence = sturm(poly);
    let near_zero = variations(
        sequence
            .iter()
            .filter_map(|p| p.coefficients().iter().find(|c| !c.is_zero()).cloned()),
    );
    let at_infinity = variations(
        sequence
            .iter()
            .filter_map(|p| p.leading_coefficient().cloned()),
    );
    near_zero > at_infinity
}

fn sturm(poly: &UniPolynomial) -> Vec<UniPolynomial> {
    let mut sequence = vec![poly.clone(), poly.derivative()];
    loop {
        let n = sequence.len();
        let (_, remainder) = sequence[n - 2].div_rem(&sequence[n - 1]).unwrap();
        if remainder.is_zero() {
            return sequence;
        }
        sequence.push(remainder.neg());
    }
}

fn variations(values: impl IntoIterator<Item = BigRational>) -> usize {
    let (_, count) =
        values
            .into_iter()
            .filter(|v| !v.is_zero())
            .fold((None, 0), |(last, count), v| {
                let sign = v.is_positive();
                (
                    Some(sign),
                    count + usize::from(last.is_some_and(|last| last != sign)),
                )
            });
    count
}

pub(super) fn q(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sturm_distinguishes_even_touches_from_sign_changes_and_endpoint_poles() {
        let p = UniPolynomial::from_coefficients([q(-1), q(2)]);
        assert!(nonnegative_cosine(&p.mul(&p)));
        assert!(!nonnegative_cosine(&p));
        assert!(!positive_cosine(&p.mul(&p)));
        let at_zero = UniPolynomial::monomial(1, q(1));
        assert!(nonnegative_half_line(&at_zero));
        let p = UniPolynomial::from_coefficients([q(1), q(0), q(1)]);
        assert!(!is_hurwitz(&p).unwrap());
    }
}
