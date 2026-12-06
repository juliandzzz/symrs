//! Exact counting and Euler coefficients over prime fields.

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::modular::Zp64;

use super::{KodairaSymbol, WeierstrassCurve, reduce_integer};
use crate::{AntError, Result};

/// Bounds the prime in exact counting by a quadratic-character sum.
#[derive(Clone, Copy, Debug)]
pub struct PointCountLimits {
    max_prime: u64,
}

impl Default for PointCountLimits {
    fn default() -> Self {
        Self {
            max_prime: 1_000_000,
        }
    }
}

impl PointCountLimits {
    #[must_use]
    pub const fn with_max_prime(mut self, prime: u64) -> Self {
        self.max_prime = prime;
        self
    }
}

impl WeierstrassCurve {
    /// Counts all points, including infinity, on the good reduction over `F_p`.
    ///
    /// Uses an exact character sum taking O(p log p) field operations and
    /// constant auxiliary storage; characteristic two is handled directly.
    ///
    /// # Errors
    /// Rejects a composite modulus, bad reduction, or a prime beyond the count limit.
    pub fn count_points(&self, prime: u64, limits: PointCountLimits) -> Result<u128> {
        let field = Zp64::new(prime).ok_or(AntError::NotPrime(prime))?;
        check_count_limit(field, limits)?;
        let minimal = self.minimal_at(field);
        if (minimal.invariants().discriminant.numer() % prime).is_zero() {
            return Err(AntError::InvalidInput(
                "point counting requires good reduction",
            ));
        }
        Ok(count_good_reduction(minimal.coefficients(), field))
    }

    /// Returns the Euler coefficient `a_p`, also at bad primes.
    ///
    /// At good primes this is `p + 1 - #E(F_p)`. At bad primes it is `+1`
    /// for split multiplicative, `-1` for nonsplit multiplicative, and `0`
    /// for additive reduction.
    ///
    /// # Errors
    /// Rejects a composite modulus, or a good prime beyond the count limit.
    pub fn frobenius_trace(&self, prime: u64, limits: PointCountLimits) -> Result<i128> {
        let field = Zp64::new(prime).ok_or(AntError::NotPrime(prime))?;
        let minimal = self.minimal_at(field);
        let reduction = minimal.reduction_at(field);
        match reduction.kodaira {
            KodairaSymbol::I0 => {
                check_count_limit(field, limits)?;
                let count = count_good_reduction(minimal.coefficients(), field);
                Ok(i128::from(prime) + 1 - i128::try_from(count).expect("count at most 2p+1"))
            }
            KodairaSymbol::I(_) => Ok(match reduction.split_multiplicative {
                Some(true) => 1,
                Some(false) => -1,
                None => unreachable!("multiplicative reduction always has a splitting type"),
            }),
            _ => Ok(0),
        }
    }
}

fn check_count_limit(field: Zp64, limits: PointCountLimits) -> Result<()> {
    if field.characteristic() > limits.max_prime {
        return Err(AntError::ResourceLimit("finite-field character sum prime"));
    }
    Ok(())
}

fn count_good_reduction(coefficients: &[BigRational; 5], field: Zp64) -> u128 {
    let p = field.characteristic();
    let [a1, a2, a3, a4, a6] =
        std::array::from_fn(|i| reduce_integer(field, coefficients[i].numer()));
    let mut count = 1;
    for x in 0..p {
        let rhs = field.add(
            field.mul(field.add(field.mul(field.add(x, a2), x), a4), x),
            a6,
        );
        let linear = field.add(field.mul(a1, x), a3);
        if p == 2 {
            count += u128::from(rhs == 0) + u128::from(rhs == field.add(1, linear));
        } else {
            // (2y + a₁x + a₃)² has this value, with two roots iff it is a nonzero square.
            let discriminant = field.add(field.mul(linear, linear), field.mul(4 % p, rhs));
            count += if discriminant == 0 {
                1
            } else if field.pow(discriminant, (p - 1) / 2) == 1 {
                2
            } else {
                0
            };
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eleven_a_one_counts_and_euler_coefficients() {
        let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
        let limits = PointCountLimits::default();
        for (prime, count, trace) in [(2, 5, -2), (3, 5, -1), (5, 5, 1), (7, 10, -2)] {
            assert_eq!(curve.count_points(prime, limits).unwrap(), count);
            assert_eq!(curve.frobenius_trace(prime, limits).unwrap(), trace);
        }
        assert_eq!(
            curve.frobenius_trace(11, limits.with_max_prime(7)).unwrap(),
            1
        );
        assert!(matches!(
            curve.count_points(11, limits),
            Err(AntError::InvalidInput(_))
        ));
        assert_eq!(curve.count_points(9, limits), Err(AntError::NotPrime(9)));
        assert!(matches!(
            curve.count_points(7, limits.with_max_prime(5)),
            Err(AntError::ResourceLimit(_))
        ));
    }

    #[test]
    fn count_uses_a_locally_minimal_model() {
        let scaled = WeierstrassCurve::from_integers([0, -4, 8, -160, -1280]).unwrap();
        assert_eq!(
            scaled.count_points(2, PointCountLimits::default()).unwrap(),
            5
        );
        let additive = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        assert_eq!(
            additive
                .frobenius_trace(2, PointCountLimits::default())
                .unwrap(),
            0
        );
    }
}
