//! Operations on the polynomial subalgebra of weighted Chebyshev ℓ¹.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use std::ops::{Add, Mul, Sub};
use symrs_algebra::UniPolynomial;
use symrs_algebra::ball::{Error, RealBall, Result};

/// Weighted real ℓ¹ space on even sequences on `ℤ`, stored for `k >= 0`.
///
/// The exact weight used is `nu.upper()`. For a symmetric Fourier sequence
/// `a[-k] = a[k]` or the Chebyshev expansion `a[0] + 2 sum_{k > 0} a[k] T_k`,
/// the norm is `|a[0]| + 2 sum_{k > 0} |a[k]| ν^k`. Since `ν >= 1`, the
/// weight satisfies `ν^|i+j| <= ν^|i| ν^|j|`, so discrete convolution is
/// submultiplicative and the complete space is a Banach algebra.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightedL1Space {
    nu: RealBall,
}

impl WeightedL1Space {
    /// Returns [`Error::Domain`] unless the weight ball lies in `[1, +∞)`.
    pub fn new(nu: RealBall) -> Result<Self> {
        if nu.lower() < BigRational::one() {
            return Err(Error::Domain("Chebyshev weight must be at least one"));
        }
        Ok(Self { nu })
    }

    /// The weight ball; its upper endpoint is the exact weight base.
    pub fn nu(&self) -> &RealBall {
        &self.nu
    }

    /// Exact norm of a finite even sequence given on nonnegative modes.
    pub fn norm(&self, coefficients: &[BigRational]) -> BigRational {
        let Some((constant, rest)) = coefficients.split_first() else {
            return BigRational::zero();
        };
        let weight = self.nu.upper();
        let tail = &weight * weighted_abs_norm(rest, &weight);
        constant.abs() + &tail + &tail
    }

    /// Discrete convolution of two finite even sequences, with all modes retained.
    ///
    /// Both inputs and the output are stored on nonnegative modes only.
    pub fn convolve(lhs: &[BigRational], rhs: &[BigRational]) -> Vec<BigRational> {
        let product = from_even_sequence(lhs).mul(&from_even_sequence(rhs));
        let two = BigRational::from_integer(2.into());
        let mut output = product.series.coefficients;
        for value in output.iter_mut().skip(1) {
            *value /= &two;
        }
        output
    }
}

/// An exact expansion `sum_k coefficients[k] T_k(x)` in the first-kind basis.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChebyshevSeries {
    coefficients: Vec<BigRational>,
}

impl ChebyshevSeries {
    /// Converts an exact monomial polynomial without sampling or rounding.
    pub fn from_polynomial(polynomial: &UniPolynomial) -> Self {
        let x =
            ChebyshevPolynomial::from_coefficients(vec![BigRational::zero(), BigRational::one()]);
        x.compose_monomial(polynomial).series
    }

    /// Coefficients in increasing order, with the full constant coefficient first.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Reconstructs the exact monomial polynomial via Clenshaw recurrence.
    pub fn to_polynomial(&self) -> UniPolynomial {
        let x = UniPolynomial::monomial(1, BigRational::one());
        self.clenshaw(&x, UniPolynomial::constant)
    }

    fn clenshaw<T>(&self, x: &T, lift: impl Fn(BigRational) -> T) -> T
    where
        T: Add<Output = T> + Sub<Output = T>,
        for<'a> &'a T: Add<Output = T> + Mul<Output = T>,
    {
        let Some((constant, nonconstant)) = self.coefficients.split_first() else {
            return lift(BigRational::zero());
        };
        let twice_x = x + x;
        let mut next = lift(BigRational::zero());
        let mut after_next = lift(BigRational::zero());
        for coefficient in nonconstant.iter().rev() {
            let current = &twice_x * &next - after_next + lift(coefficient.clone());
            after_next = next;
            next = current;
        }
        x * &next - after_next + lift(constant.clone())
    }

    /// Drops terms above `degree` and returns a rigorous uniform error bound.
    ///
    /// Since `|T_k(x)| <= 1` on `[-1, 1]`, the sum of omitted coefficient
    /// magnitudes bounds the error, and is exact when just one term is dropped.
    pub fn economize(&self, degree: usize) -> (Self, BigRational) {
        let count = if degree < self.coefficients.len() {
            degree + 1
        } else {
            self.coefficients.len()
        };
        let (retained, omitted) = self.coefficients.split_at(count);
        (
            Self {
                coefficients: retained.to_vec(),
            },
            omitted.iter().map(Signed::abs).sum(),
        )
    }
}

/// A finite rational expansion `sum_k b_k T_k(x)` in first-kind Chebyshev polynomials.
///
/// Coefficients multiply `T_k` directly, including at `k > 0`. In a convention
/// using `a_0 + 2 sum_{k > 0} a_k T_k`, these are `b_0 = a_0, b_k = 2 a_k`.
/// For `ν >= 1`, `||b||_ν = sum_k |b_k| ν^k` is a Banach-algebra norm on
/// the space of all real sequences with finite norm. Indeed, the product
/// identity for `T_j T_k` and `ν^|j-k| <= ν^(j+k)` give submultiplicativity
/// on polynomials, which extends by density to the complete weighted ℓ¹.
/// The polynomial operations here retain all modes.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ChebyshevPolynomial {
    series: ChebyshevSeries,
}

impl ChebyshevPolynomial {
    /// Constructs an exact polynomial; trailing zero coefficients are removed.
    pub fn from_coefficients(mut coefficients: Vec<BigRational>) -> Self {
        let nonzero = coefficients
            .iter()
            .rposition(|coefficient| !coefficient.is_zero());
        coefficients.truncate(nonzero.map_or(0, |degree| degree + 1));
        Self {
            series: ChebyshevSeries { coefficients },
        }
    }

    /// Composes an exact monomial polynomial with this Chebyshev polynomial.
    pub fn compose_monomial(&self, polynomial: &UniPolynomial) -> Self {
        polynomial
            .coefficients()
            .iter()
            .rev()
            .fold(Self::default(), |acc, constant| {
                acc.mul(self)
                    .add(&Self::from_coefficients(vec![constant.clone()]))
            })
    }

    /// Chebyshev coefficients in order of increasing degree.
    pub fn coefficients(&self) -> &[BigRational] {
        self.series.coefficients()
    }

    /// Computes `sum_k |b_k| ν^k` exactly.
    pub fn weighted_norm(&self, space: &WeightedL1Space) -> BigRational {
        weighted_abs_norm(self.coefficients(), &space.nu.upper())
    }

    /// Evaluates the polynomial at a rational argument via Clenshaw recurrence.
    pub fn evaluate(&self, x: &BigRational) -> BigRational {
        self.series.clenshaw(x, std::convert::identity)
    }

    /// Adds two polynomials without changing basis.
    pub fn add(&self, rhs: &Self) -> Self {
        let (longer, shorter) = if self.coefficients().len() >= rhs.coefficients().len() {
            (self.coefficients(), rhs.coefficients())
        } else {
            (rhs.coefficients(), self.coefficients())
        };
        let mut sum = longer.to_vec();
        for (out, term) in sum.iter_mut().zip(shorter) {
            *out += term;
        }
        Self::from_coefficients(sum)
    }

    /// Multiplies all coefficients by an exact scalar.
    pub fn scale(&self, factor: &BigRational) -> Self {
        if factor.is_zero() {
            return Self::default();
        }
        Self::from_coefficients(
            self.coefficients()
                .iter()
                .map(|value| value * factor)
                .collect(),
        )
    }

    /// Multiplies by the Chebyshev product identity `2 T_j T_k = T_(j+k) + T_|j-k|`.
    pub fn mul(&self, rhs: &Self) -> Self {
        if self.coefficients().is_empty() || rhs.coefficients().is_empty() {
            return Self::default();
        }
        let half = BigRational::new(1.into(), 2.into());
        let length = self
            .coefficients()
            .len()
            .checked_add(rhs.coefficients().len() - 1)
            .expect("two addressable rational slices");
        let mut product = vec![BigRational::zero(); length];
        for (j, lhs) in self
            .coefficients()
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
        {
            for (k, rhs) in rhs
                .coefficients()
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
            {
                if j == 0 || k == 0 {
                    product[j + k] += lhs * rhs;
                } else {
                    let term = lhs * rhs * &half;
                    product[j + k] += &term;
                    product[j.abs_diff(k)] += term;
                }
            }
        }
        Self::from_coefficients(product)
    }

    /// Returns the exact polynomial `Jp(x) = integral_{-1}^x p(s) ds`.
    pub fn integrate_from_left(&self) -> Self {
        let mut integral = vec![
            BigRational::zero();
            self.coefficients()
                .len()
                .checked_add(1)
                .expect("addressable rational slice")
        ];
        for (k, coefficient) in self
            .coefficients()
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
        {
            match k {
                0 => add_primitive_term(&mut integral, 1, coefficient.clone()),
                1 => add_primitive_term(&mut integral, 2, coefficient / rational_divisor(4)),
                _ => {
                    add_primitive_term(
                        &mut integral,
                        k + 1,
                        coefficient / rational_divisor(2 * (k + 1)),
                    );
                    add_primitive_term(
                        &mut integral,
                        k - 1,
                        -coefficient / rational_divisor(2 * (k - 1)),
                    );
                }
            }
        }
        Self::from_coefficients(integral)
    }
}

fn add_primitive_term(output: &mut [BigRational], degree: usize, coefficient: BigRational) {
    output[degree] += &coefficient;
    if degree.is_multiple_of(2) {
        output[0] -= coefficient;
    } else {
        output[0] += coefficient;
    }
}

fn rational_divisor(value: usize) -> BigRational {
    BigRational::from_integer(value.into())
}

fn weighted_abs_norm(coefficients: &[BigRational], weight: &BigRational) -> BigRational {
    coefficients
        .iter()
        .rev()
        .fold(BigRational::zero(), |norm, value| {
            norm * weight + value.abs()
        })
}

fn from_even_sequence(coefficients: &[BigRational]) -> ChebyshevPolynomial {
    let mut full = coefficients.to_vec();
    for value in full.iter_mut().skip(1) {
        *value = &*value + &*value;
    }
    ChebyshevPolynomial::from_coefficients(full)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::BinaryPrecision;
    use symrs_algebra::UniPolynomial;

    #[test]
    fn weighted_product_matches_exact_polynomials() {
        let x = UniPolynomial::monomial(1, BigRational::one());
        let p = &x * &x + &x;
        let q = &x * &x - &x;
        let argument =
            ChebyshevPolynomial::from_coefficients(vec![BigRational::zero(), BigRational::one()]);
        let left = argument.compose_monomial(&p);
        let right = argument.compose_monomial(&q);
        let eighth = BigRational::new(1.into(), 8.into());
        let expected = ChebyshevPolynomial::from_coefficients(vec![
            -&eighth,
            BigRational::zero(),
            BigRational::zero(),
            BigRational::zero(),
            eighth,
        ]);
        let product = left.mul(&right);
        assert_eq!(product, expected);
        let precision = BinaryPrecision::new(64).unwrap();
        let weight = WeightedL1Space::new(RealBall::from_rational(
            &BigRational::new(3.into(), 2.into()),
            precision,
        ))
        .unwrap();
        assert!(
            product.weighted_norm(&weight)
                <= left.weighted_norm(&weight) * right.weighted_norm(&weight)
        );
        assert!(WeightedL1Space::new(RealBall::zero(precision)).is_err());
    }

    #[test]
    fn even_sequence_convolution_and_norm_include_both_signed_modes() {
        let precision = BinaryPrecision::new(64).unwrap();
        let weight = RealBall::from_bounds(
            BigRational::new(5.into(), 4.into()),
            BigRational::new(3.into(), 2.into()),
            precision,
        )
        .unwrap();
        let space = WeightedL1Space::new(weight).unwrap();
        let lhs = [1, 2].map(rational_integer);
        let rhs = [-1, 3].map(rational_integer);
        let product = WeightedL1Space::convolve(&lhs, &rhs);
        assert_eq!(product, [11, 1, 6].map(rational_integer));
        assert_eq!(space.norm(&lhs), rational_integer(7));
        assert_eq!(space.norm(&product), rational_integer(41));
        assert!(space.norm(&product) <= space.norm(&lhs) * space.norm(&rhs));
    }

    fn rational_integer(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    #[test]
    fn left_integral_matches_primitive_including_low_modes() {
        let expected = &UniPolynomial::monomial(5, BigRational::one())
            + &UniPolynomial::monomial(2, BigRational::one());
        let argument =
            ChebyshevPolynomial::from_coefficients(vec![BigRational::zero(), BigRational::one()]);
        let integrand = argument.compose_monomial(&expected.derivative());
        let integral = integrand.integrate_from_left();
        assert_eq!(integral, argument.compose_monomial(&expected));
        assert!(integral.evaluate(&-BigRational::one()).is_zero());
        assert_eq!(
            integral.evaluate(&BigRational::one()),
            BigRational::from_integer(2.into())
        );
    }
}
