//! Expression conversion, modular evaluation, and certified GCD for the integer kernel.

mod brown_grid;
mod exact_gcd;
mod gcd_image;
mod zippel_gcd;
mod zippel_samples;

pub use zippel_gcd::{CompactGcdImage, CompactGcdLifter, CompactGcdPlan, CompactGcdSession};

use num_bigint::BigInt;
use num_rational::{BigRational, Ratio};
use num_traits::{One, Signed, ToPrimitive, Zero};
use rayon::prelude::*;
use symrs_core::PolyTermCoeff;

#[cfg(test)]
use crate::Symbol;
use crate::{
    Expr, Zp64,
    polynomial::{CompactPoly, PackedMonomial, PolynomialError, SmallInt, Term, union_variables},
};

/// Per-image interpolation and sparse-division limits, and the number of
/// prime attempts allowed for one modular GCD. Unbounded by default.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GcdLimits {
    /// Byte budget for dense interpolation tables and solver scratch.
    pub max_interpolation_bytes: usize,
    /// Maximum number of terms merged by one sparse Euclidean projection.
    pub max_sparse_merge_work: usize,
    /// Maximum number of prime attempts, counting unlucky specializations.
    pub max_primes: usize,
}

impl Default for GcdLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl GcdLimits {
    /// Removes configurable work limits; representation and storage checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_interpolation_bytes: usize::MAX,
            max_sparse_merge_work: usize::MAX,
            max_primes: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_interpolation_bytes(mut self, max_interpolation_bytes: usize) -> Self {
        self.max_interpolation_bytes = max_interpolation_bytes;
        self
    }

    #[must_use]
    pub const fn with_max_sparse_merge_work(mut self, max_sparse_merge_work: usize) -> Self {
        self.max_sparse_merge_work = max_sparse_merge_work;
        self
    }

    #[must_use]
    pub const fn with_max_primes(mut self, max_primes: usize) -> Self {
        self.max_primes = max_primes;
        self
    }
}

impl CompactPoly {
    /// Converts the integer term stream directly to a canonical expression.
    pub fn to_expr(&self) -> Expr {
        self.expression(&CoefficientScale::Unit)
    }

    /// Returns the canonical expression for `self / denominator`.
    ///
    /// # Panics
    /// Panics if `denominator` is zero.
    pub fn to_expr_scaled(&self, denominator: &BigInt) -> Expr {
        self.expression(&CoefficientScale::new(denominator))
    }

    fn expression(&self, scale: &CoefficientScale<'_>) -> Expr {
        // One contiguous buffer keeps the unpacked rows alive for the bulk constructor.
        let arity = self.variables.len();
        let mut exponents = Vec::with_capacity(arity * self.terms.len());
        let mut inline_only = matches!(scale, CoefficientScale::Unit);
        for term in &self.terms {
            exponents.extend(term.monomial.exponents());
            inline_only = inline_only && term.coefficient.map_integer(|_| true, |_| false);
        }
        let row = |index: usize| &exponents[index * arity..][..arity];
        if inline_only {
            return Expr::from_polynomial_coeff_terms(
                &self.variables,
                self.terms.iter().enumerate().map(|(index, term)| {
                    let coefficient = term.coefficient.map_integer(PolyTermCoeff::Int, |_| {
                        unreachable!("checked all coefficients while unpacking")
                    });
                    (row(index), coefficient)
                }),
            );
        }
        let decode = |term: &Term| scale.decode(&term.coefficient);
        let coefficients: Vec<_> = if self.terms.len() >= 16_384 {
            self.terms.par_iter().map(decode).collect()
        } else {
            self.terms.iter().map(decode).collect()
        };
        Expr::from_polynomial_coeff_terms(
            &self.variables,
            coefficients.iter().enumerate().map(|(index, coefficient)| {
                let coefficient = match coefficient {
                    ScaledCoeff::Int(n) => PolyTermCoeff::Int(*n),
                    ScaledCoeff::Rational(r) => PolyTermCoeff::Rational(r),
                };
                (row(index), coefficient)
            }),
        )
    }

    /// Evaluates at one value per ambient variable, in ring order.
    /// Values outside the canonical residue range are reduced automatically.
    pub fn eval_zp64(&self, field: Zp64, values: &[u64]) -> Option<u64> {
        if self.variables.len() != values.len() {
            return None;
        }
        let values = values
            .iter()
            .map(|&x| field.normalize(x))
            .collect::<Vec<_>>();
        Some(self.terms.iter().fold(0, |sum, term| {
            let mut value = term.coefficient.reduce_zp64(field);
            for (exponent, &point) in term.monomial.exponents().zip(&values) {
                if exponent != 0 {
                    value = field.mul(value, field.pow(point, u64::from(exponent)));
                }
            }
            field.add(sum, value)
        }))
    }
}

impl SmallInt {
    /// Reduces the value to the canonical residue in `[0, p)`.
    pub fn reduce_zp64(&self, field: Zp64) -> u64 {
        self.map_integer(
            |value| {
                let magnitude = field.normalize(value.unsigned_abs());
                if value < 0 {
                    field.neg(magnitude)
                } else {
                    magnitude
                }
            },
            |value| field.reduce_bigint(value),
        )
    }
}

/// Common nonzero divisor for a stream of compact integer coefficients.
pub(crate) enum CoefficientScale<'a> {
    Unit,
    Divide {
        divisor: &'a BigInt,
        small: Option<i64>,
        binary_shift: Option<u64>,
    },
}

impl<'a> CoefficientScale<'a> {
    pub(crate) fn new(divisor: &'a BigInt) -> Self {
        assert!(!divisor.is_zero(), "zero polynomial denominator");
        if divisor.is_one() {
            return Self::Unit;
        }
        Self::Divide {
            divisor,
            small: divisor.to_i64(),
            binary_shift: divisor.trailing_zeros().filter(|n| n + 1 == divisor.bits()),
        }
    }

    pub(crate) fn apply(&self, value: &SmallInt) -> BigRational {
        match self.decode(value) {
            ScaledCoeff::Int(n) => BigRational::from_integer(n.into()),
            ScaledCoeff::Rational(r) => r,
        }
    }

    fn decode(&self, value: &SmallInt) -> ScaledCoeff {
        let Self::Divide {
            divisor,
            small,
            binary_shift,
        } = *self
        else {
            return value.map_integer(ScaledCoeff::Int, |n| {
                ScaledCoeff::Rational(BigRational::from_integer(n.clone()))
            });
        };
        if let Some(d) = small
            && let Some(n) = value.map_integer(Some, |_| None)
        {
            return ScaledCoeff::ratio(n, d);
        }
        let mut numerator = value.to_bigint();
        let ratio = if let Some(bits) = binary_shift {
            // Removing min(v2(n), bits) makes the remaining dyadic ratio coprime.
            if divisor.is_negative() {
                numerator = -numerator;
            }
            let shift = numerator.trailing_zeros().unwrap_or(bits).min(bits);
            BigRational::new_raw(numerator >> shift, BigInt::one() << (bits - shift))
        } else {
            BigRational::new(numerator, divisor.clone())
        };
        ScaledCoeff::Rational(ratio)
    }
}

enum ScaledCoeff {
    Int(i64),
    Rational(BigRational),
}

impl ScaledCoeff {
    fn ratio(n: i64, d: i64) -> Self {
        // Reduce unsigned magnitudes: i64::MIN / -1 is an exact wide integer.
        let (num, den) = Ratio::new(n.unsigned_abs(), d.unsigned_abs()).into_raw();
        let signed = if (n < 0) != (d < 0) {
            -i128::from(num)
        } else {
            i128::from(num)
        };
        if den == 1
            && let Ok(value) = i64::try_from(signed)
        {
            return Self::Int(value);
        }
        Self::Rational(BigRational::new_raw(signed.into(), den.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Polynomial;

    #[test]
    fn direct_expression_matches_exact_scaling_for_inline_and_wide_terms() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let wide = (BigInt::one() << 100u32) * 21u32;
        let input = Expr::add([
            Expr::integer(i64::MIN),
            Expr::mul([Expr::integer(6), x.clone(), y]),
            Expr::mul([Expr::integer(wide), Expr::pow(x, 4).unwrap()]),
        ]);
        let polynomial = Polynomial::from_expr(&input).unwrap();
        let (compact, _) = CompactPoly::from_polynomial(&polynomial);
        assert_eq!(compact.to_expr(), input);
        for denominator in [
            BigInt::one(),
            BigInt::from(-1),
            BigInt::from(6),
            BigInt::from(-8),
            BigInt::from(i64::MIN),
            -(BigInt::one() << 90u32),
            (BigInt::one() << 96u32) + 3,
        ] {
            let mut scaled = polynomial.clone();
            for value in scaled.terms.values_mut() {
                *value = BigRational::new(value.numer().clone(), denominator.clone());
            }
            assert_eq!(compact.to_expr_scaled(&denominator), scaled.to_expr());
        }
    }

    #[test]
    fn direct_expression_handles_empty_and_zero_arity_streams() {
        let constant = CompactPoly::constant(Vec::new(), SmallInt::from(-12));
        assert_eq!(constant.to_expr(), Expr::integer(-12));
        assert_eq!(
            constant.to_expr_scaled(&BigInt::from(-8)),
            Expr::rational(3, 2).unwrap()
        );
        assert_eq!(CompactPoly::default().to_expr(), Expr::integer(0));
    }

    #[test]
    #[should_panic(expected = "zero polynomial denominator")]
    fn zero_divisor_is_rejected_even_for_zero() {
        CompactPoly::default().to_expr_scaled(&BigInt::zero());
    }
}
