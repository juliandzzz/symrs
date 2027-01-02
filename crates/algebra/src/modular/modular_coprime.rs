//! One-sided modular certificates for multivariate polynomial coprimality.

use super::{Zp64, ff_kernel};
use crate::Polynomial;

const FIELD_PRIMES: [u64; 3] = [2_147_483_647, 1_000_000_007, 998_244_353];

/// Returns true only when a degree-preserving finite-field image proves the
/// inputs coprime over Q. Failure to certify is not evidence of a common factor.
pub(crate) fn certifies_coprime(left: &Polynomial, right: &Polynomial) -> bool {
    if left.is_zero() || right.is_zero() || left.variables() != right.variables() {
        return false;
    }
    let Some(weights) = kronecker_weights(left, right) else {
        return false;
    };

    for prime in FIELD_PRIMES {
        let field = Zp64::new(prime).expect("fixed prime characteristic");
        let Some(left_image) = encode_mod_prime(left, &weights, field) else {
            continue;
        };
        let Some(right_image) = encode_mod_prime(right, &weights, field) else {
            continue;
        };
        if ff_kernel::gcd(field, &left_image, &right_image).is_ok_and(|gcd| gcd.len() == 1) {
            return true;
        }
    }
    false
}

/// A common factor of primitive integer lifts maps to a common univariate
/// factor. If both input degrees survive modulo p, additivity of univariate
/// degrees forces the common factor's degree to survive too. Thus a constant
/// modular GCD proves the Q-polynomial GCD is constant; a lost input degree is
/// rejected, and all inconclusive cases use the exact GCD caller.
/// Mixed radices keep the substitution injective on the input exponent box.
fn kronecker_weights(left: &Polynomial, right: &Polynomial) -> Option<Vec<usize>> {
    if left.variables().len() < 2 || left.variables() != right.variables() {
        return None;
    }

    let mut max_exponents = vec![0usize; left.variables().len()];
    for (monomial, _) in left.terms().chain(right.terms()) {
        symrs_core::check_cancelled().ok()?;
        for (maximum, exponent) in max_exponents.iter_mut().zip(monomial) {
            *maximum = (*maximum).max(*exponent as usize);
        }
    }
    // A dense Kronecker image can grow exponentially in the arity. Allow
    // a small scratch buffer, then only linear growth in the input support.
    let terms = left.term_count().saturating_add(right.term_count());
    let max_slots = terms.saturating_mul(8).max(64 * 1024 / size_of::<u64>());
    let mut weights = Vec::with_capacity(max_exponents.len());
    let mut slots = 1usize;
    for maximum in max_exponents {
        weights.push(slots);
        slots = slots.checked_mul(maximum.checked_add(1)?)?;
        if slots > max_slots {
            return None;
        }
    }
    Some(weights)
}

fn encoded_exponent(monomial: &[u32], weights: &[usize]) -> Option<usize> {
    monomial
        .iter()
        .zip(weights)
        .try_fold(0usize, |degree, (&power, &weight)| {
            degree.checked_add((power as usize).checked_mul(weight)?)
        })
}

/// A modular image is usable only if the encoded leading term survives. This
/// excludes unlucky primes that could erase a nonconstant common factor.
fn encode_mod_prime(polynomial: &Polynomial, weights: &[usize], field: Zp64) -> Option<Vec<u64>> {
    let degree = polynomial.terms().try_fold(0, |degree, (monomial, _)| {
        Some(degree.max(encoded_exponent(monomial, weights)?))
    })?;
    let mut coefficients = vec![0; degree.checked_add(1)?];
    for (monomial, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled().ok()?;
        let exponent = encoded_exponent(monomial, weights)?;
        coefficients[exponent] = field.reduce_rational(coefficient)?;
    }
    ff_kernel::trim(&mut coefficients);
    (coefficients.len().checked_sub(1) == Some(degree)).then_some(coefficients)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("polynomial expression")
    }

    #[test]
    fn modular_kronecker_image_certifies_multivariate_coprimality() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let left = polynomial(Expr::add([
            Expr::pow(x.clone(), 2).expect("square"),
            Expr::pow(y.clone(), 2).expect("square"),
            Expr::integer(1),
        ]));
        let right = polynomial(Expr::add([
            Expr::mul([x.clone(), y.clone()]),
            x,
            y,
            Expr::integer(2),
        ]));

        assert!(certifies_coprime(&left, &right));
    }

    #[test]
    fn certifies_degree_preserving_images_beyond_256() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let common = Expr::add([Expr::pow(x, 20).unwrap(), Expr::pow(y, 20).unwrap()]);
        let left = polynomial(common.clone() + 1);
        let right = polynomial(common + 2);
        assert!(certifies_coprime(&left, &right));
    }

    #[test]
    fn common_factor_blocks_a_coprimality_certificate() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let factor = Expr::add([x.clone(), y.clone(), Expr::integer(1)]);
        let left = polynomial(Expr::mul([
            factor.clone(),
            Expr::add([x, Expr::integer(1)]),
        ]));
        let right = polynomial(Expr::mul([factor, Expr::add([y, Expr::integer(2)])]));

        assert!(!certifies_coprime(&left, &right));
    }

    #[test]
    fn degree_losing_prime_is_rejected_before_testing_the_gcd() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let factor = Expr::add([
            Expr::mul([Expr::integer(FIELD_PRIMES[0] as i64), x.clone()]),
            Expr::integer(1),
        ]);
        let left = polynomial(Expr::mul([
            factor.clone(),
            Expr::add([x, y.clone(), Expr::integer(1)]),
        ]));
        let right = polynomial(Expr::mul([factor, Expr::add([y, Expr::integer(1)])]));
        let weights = kronecker_weights(&left, &right).expect("bounded encoding");

        assert!(encode_mod_prime(&left, &weights, Zp64::new(FIELD_PRIMES[0]).unwrap()).is_none());
        let field = Zp64::new(FIELD_PRIMES[1]).unwrap();
        let left_image = encode_mod_prime(&left, &weights, field)
            .expect("second prime preserves the input degree");
        let right_image = encode_mod_prime(&right, &weights, field)
            .expect("second prime preserves the input degree");
        assert!(
            ff_kernel::gcd(field, &left_image, &right_image)
                .unwrap()
                .len()
                > 1
        );
        assert!(!certifies_coprime(&left, &right));
    }
}
