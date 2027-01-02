//! The pure SU(2) elliptic curve and its weak-coupling period data.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use std::convert::Infallible;
use symrs_algebra::linear::{CanonicalField, FieldRing};
use symrs_algebra::series::{SeriesError, TruncatedPowerSeries};
use symrs_core::check_cancelled;

/// The curve `y² = (x − u)(x² − Λ⁴)` at exact rational `u` and `Λ²`.
/// Degenerate fibers are retained and have zero discriminant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Su2Curve {
    u: BigRational,
    lambda_squared: BigRational,
}

/// Exact coefficient arrays for the Frobenius pair at `z = Λ⁴/u² = 0`.
/// For positive real `u > Λ² > 0`, the electric period is `a = √u A(z)` and
/// the geometric dual is `(i/π) [a (log(u/Λ²) + log(8) − 2) + √u B(z)]`.
/// The geometric cycle is fixed by the derivative ratio `i K(1−m)/K(m)`,
/// where `K` takes the elliptic parameter `m = 2Λ²/(u+Λ²)`. Its leading
/// asymptotic `(i/π) log(8u/Λ²)` fixes the additive electric period.
/// The same expressions define a formal series with the logarithm explicit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Su2Periods {
    electric: Vec<BigRational>,
    dual_regular: Vec<BigRational>,
}

impl Su2Curve {
    #[must_use]
    pub fn new(u: BigRational, lambda_squared: BigRational) -> Self {
        Self { u, lambda_squared }
    }

    /// The finite branch points `[u, Λ², −Λ²]`; the fourth is at infinity.
    #[must_use]
    pub fn branch_points(&self) -> [BigRational; 3] {
        [
            self.u.clone(),
            self.lambda_squared.clone(),
            -&self.lambda_squared,
        ]
    }

    /// Coefficients of the right-hand cubic in increasing degree.
    #[must_use]
    pub fn rhs_coefficients(&self) -> [BigRational; 4] {
        let lambda_fourth = self.lambda_squared.pow(2);
        [
            &self.u * &lambda_fourth,
            -lambda_fourth,
            -&self.u,
            BigRational::one(),
        ]
    }

    /// Discriminant of the monic right-hand cubic, `4Λ⁴(u² − Λ⁴)²`.
    #[must_use]
    pub fn discriminant(&self) -> BigRational {
        let lambda_fourth = self.lambda_squared.pow(2);
        let gap = self.u.pow(2) - &lambda_fourth;
        integer(4) * lambda_fourth * gap.pow(2)
    }
}

impl Su2Periods {
    /// Coefficients of `A(z)`, starting with `A(0) = 1`.
    #[must_use]
    pub fn electric(&self) -> &[BigRational] {
        &self.electric
    }

    /// Coefficients of `B(z)`, starting with `B(0) = 0`.
    #[must_use]
    pub fn dual_regular(&self) -> &[BigRational] {
        &self.dual_regular
    }
}

/// Solve `(u² − Λ⁴) f″ + f/4 = 0` through degree `order` in `z`.
#[must_use]
pub fn su2_periods(order: usize) -> Su2Periods {
    let electric: Vec<_> = electric_series(order).collect();
    let mut dual_regular = vec![BigRational::zero()];
    for n in 1..=order {
        let degree = integer(n);
        let previous = integer(n - 1);
        // P(B) = (1 − z) θA for P = (1 − z) θ² + z/16, θ = z d/dz.
        let forcing = &degree * &electric[n] - previous * &electric[n - 1];
        dual_regular.push(frobenius_ratio(n) * &dual_regular[n - 1] + forcing / degree.pow(2));
    }
    Su2Periods {
        electric,
        dual_regular,
    }
}

/// Coefficients of `u/a²` in `q/a⁴` through degree `order`, with `q = Λ⁴/4`.
pub fn su2_mirror_map(order: usize) -> Result<Vec<BigRational>, SeriesError<Infallible>> {
    mirror_map(order, &CanonicalField::new())
}

fn mirror_map<F: symrs_algebra::linear::FieldContext<BigRational, Error = Infallible>>(
    order: usize,
    field: &F,
) -> Result<Vec<BigRational>, SeriesError<Infallible>> {
    let len = order.checked_add(1).ok_or(SeriesError::Overflow)?;
    check_cancelled()?;
    let mut coefficients = Vec::new();
    coefficients
        .try_reserve_exact(len)
        .map_err(|_| SeriesError::Overflow)?;
    for term in electric_series(order) {
        check_cancelled()?;
        coefficients.push(term);
    }
    // z = x·4 A(z)^4, U(x) = A(z)^−2. Extract all degrees in one blocked
    // Lagrange substitution rather than rebuilding A^(4n−2) for every n.
    let ring = FieldRing(field);
    let a = TruncatedPowerSeries::new(coefficients);
    let square = a.mul(&a, &ring)?;
    let phi = square.mul(&square, &ring)?.scale(&integer(4), &ring)?;
    Ok(square
        .inv(field)?
        .lagrange_compose(&phi, field)?
        .into_coefficients())
}

/// Coefficients of `F_inst/a²` in `q/a⁴`, starting with zero, in the
/// `−ε₁ε₂ log Z` convention. This excludes the classical, one-loop and
/// polynomial ambiguity of the geometric primitive.
pub fn su2_prepotential(order: usize) -> Result<Vec<BigRational>, SeriesError<Infallible>> {
    // The Wronskian of a and D = (π/i) a_D in u is 1, so
    // d(D/a)/da = (du/da)/a². Integrating a·(D/a) and multiplying by
    // −4 gives [x^k] F_inst/a² = [x^k] (u/a²) / k, x = q/a⁴.
    let mut coefficients = su2_mirror_map(order)?;
    coefficients[0] = BigRational::zero();
    for (n, coefficient) in coefficients.iter_mut().enumerate().skip(1) {
        check_cancelled()?;
        *coefficient /= integer(n);
    }
    Ok(coefficients)
}

fn electric_series(order: usize) -> impl Iterator<Item = BigRational> {
    std::iter::once(BigRational::one()).chain((1..=order).scan(BigRational::one(), |last, n| {
        *last *= frobenius_ratio(n);
        Some(last.clone())
    }))
}

fn frobenius_ratio(n: usize) -> BigRational {
    (integer(n - 1).pow(2) - BigRational::new(1.into(), 16.into())) / integer(n).pow(2)
}

fn integer(value: impl Into<BigInt>) -> BigRational {
    BigRational::from_integer(value.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use symrs_core::{CancellationToken, with_cancellation};

    #[derive(Default)]
    struct CountProducts(Cell<usize>);

    impl symrs_algebra::linear::FieldContext<BigRational> for CountProducts {
        type Error = Infallible;
        fn zero(&self) -> BigRational {
            Zero::zero()
        }
        fn one(&self) -> BigRational {
            One::one()
        }
        fn is_zero(&self, x: &BigRational) -> bool {
            Zero::is_zero(x)
        }
        fn add(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Infallible> {
            Ok(x + y)
        }
        fn sub(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Infallible> {
            Ok(x - y)
        }
        fn mul(&self, x: &BigRational, y: &BigRational) -> Result<BigRational, Infallible> {
            self.0.set(self.0.get() + 1);
            Ok(x * y)
        }
        fn neg(&self, x: &BigRational) -> BigRational {
            -x
        }
        fn try_inv(&self, x: &BigRational) -> Option<BigRational> {
            (!Zero::is_zero(x)).then(|| x.recip())
        }
    }

    #[test]
    fn mirror_map_product_counts_are_subcubic() {
        let mut previous = Vec::new();
        let mut products = 0;
        for order in [8, 16, 32] {
            let field = CountProducts::default();
            let terms = mirror_map(order, &field).unwrap();
            assert_eq!(terms.len(), order + 1);
            assert!(terms.starts_with(&previous));
            assert!(terms[order] > BigRational::zero());
            let count = field.0.get();
            assert!(count > order * order);
            if products > 0 {
                assert!(count < 7 * products, "{order}: {products} -> {count}");
            }
            products = count;
            previous = terms;
        }
    }

    #[test]
    fn mirror_map_rejects_overflow_and_propagates_cancellation() {
        assert_eq!(su2_mirror_map(usize::MAX), Err(SeriesError::Overflow));
        let token = CancellationToken::new();
        token.cancel();
        assert!(matches!(
            with_cancellation(&token, || su2_prepotential(100)),
            Err(SeriesError::Cancelled(_))
        ));
    }
}
