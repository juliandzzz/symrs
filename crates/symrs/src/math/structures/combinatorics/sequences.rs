//! Exact classical combinatorial numbers and univariate polynomial families.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::ntheory::{BernoulliError, bernoulli_numbers};

use super::{CombinatoricsError, binomial_row, zero_coefficients};

/// Largest index for which a dense rational recurrence row is addressable.
pub const MAX_SEQUENCE_INDEX: usize = super::MAX_COEFFICIENTS - 1;

// All fixed-width recurrence factors are bounded by 6n+1.
const _: () = assert!(MAX_SEQUENCE_INDEX < usize::MAX / 6);

/// Signed Stirling number of the first kind, `[x^k] x(x-1)···(x-n+1)`.
pub fn stirling_first_kind(n: usize, k: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    Ok(if k > n {
        BigInt::zero()
    } else {
        stirling_row(n, k, StirlingKind::First)?.remove(k)
    })
}

/// Stirling number of the second kind: partitions of `n` labels into `k` nonempty blocks.
pub fn stirling_second_kind(n: usize, k: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    Ok(if k > n {
        BigInt::zero()
    } else {
        stirling_row(n, k, StirlingKind::Second)?.remove(k)
    })
}

/// Bell number: the number of set partitions of `n` labels.
pub fn bell_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    Ok(stirling_row(n, n, StirlingKind::Second)?.into_iter().sum())
}

/// The Touchard polynomial `sum_k S(n,k) x^k`.
pub fn touchard_polynomial(n: usize) -> Result<UniPolynomial, CombinatoricsError> {
    check_index(n)?;
    Ok(UniPolynomial::from_coefficients(
        stirling_row(n, n, StirlingKind::Second)?
            .into_iter()
            .map(BigRational::from_integer),
    ))
}

/// Eulerian number `A(n,k)`: permutations of `n` labels with `k` descents.
pub fn eulerian_number(n: usize, k: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    if n == 0 {
        return Ok(BigInt::from(u8::from(k == 0)));
    }
    if k >= n {
        return Ok(BigInt::zero());
    }
    let mut row = zero_coefficients::<BigInt>(k + 1)?;
    row[0] = BigInt::one();
    for size in 2..=n {
        crate::check_cancelled()?;
        for j in (1..=k.min(size - 1)).rev() {
            crate::check_cancelled()?;
            row[j] = &row[j] * (j + 1) + &row[j - 1] * (size - j);
        }
    }
    Ok(row.remove(k))
}

/// Bernoulli number with the convention `B_1 = -1/2`.
pub fn bernoulli_number(n: usize) -> Result<BigRational, CombinatoricsError> {
    check_index(n)?;
    if n > 1 && n % 2 == 1 {
        return Ok(BigRational::zero());
    }
    Ok(bernoulli_values(n)?.remove(n))
}

/// The Bernoulli polynomial `sum_k binomial(n,k) B_(n-k) x^k`.
pub fn bernoulli_polynomial(n: usize) -> Result<UniPolynomial, CombinatoricsError> {
    check_index(n)?;
    Ok(UniPolynomial::from_coefficients(
        binomial_row(n)
            .zip(bernoulli_values(n)?.into_iter().rev())
            .map(|(choose, value)| value * choose),
    ))
}

/// Genocchi number `2(1-2^n) B_n`, from the EGF `2x/(exp(x)+1)`.
pub fn genocchi_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    let bernoulli = bernoulli_number(n)?;
    if bernoulli.is_zero() {
        return Ok(BigInt::zero());
    }
    let value = bernoulli * ((BigInt::one() - (BigInt::one() << n)) * 2u8);
    debug_assert!(value.is_integer());
    Ok(value.to_integer())
}

/// Number of Motzkin paths of length `n`.
pub fn motzkin_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    second_order(n, 1, |i, prev, prev_prev| {
        (prev * (2 * i + 1) + prev_prev * (3 * i - 3)) / (i + 2)
    })
}

/// Number of Schröder paths of semilength `n`, allowing horizontal steps on the axis.
pub fn large_schroeder_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    second_order(n, 2, |i, prev, prev_prev| {
        (prev * (6 * i - 3) - prev_prev * (i - 2)) / (i + 1)
    })
}

/// Number of Schröder paths of semilength `n` with no horizontal step on the axis.
pub fn little_schroeder_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    let large = large_schroeder_number(n)?;
    Ok(if n == 0 { large } else { large / 2u8 })
}

/// Narayana number: Dyck paths of semilength `n` with `k` peaks.
pub fn narayana_number(n: usize, k: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    if n == 0 {
        return Ok(BigInt::from(u8::from(k == 0)));
    }
    if k == 0 || k > n {
        return Ok(BigInt::zero());
    }
    let mut choose_k_minus_one = BigInt::one();
    for i in 1..=(k - 1).min(n - k + 1) {
        crate::check_cancelled()?;
        choose_k_minus_one *= n - (i - 1);
        choose_k_minus_one /= i;
    }
    let choose_k = &choose_k_minus_one * (n - k + 1) / k;
    Ok(choose_k_minus_one * choose_k / n)
}

/// Number of Dyck paths of semilength `n`.
pub fn catalan_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    (1..=n).try_fold(BigInt::one(), |value, i| {
        crate::check_cancelled()?;
        Ok(value * (4 * i - 2) / (i + 1))
    })
}

/// Number of fixed-point-free permutations on `n` labels.
pub fn derangement_number(n: usize) -> Result<BigInt, CombinatoricsError> {
    check_index(n)?;
    (1..=n).try_fold(BigInt::one(), |value, i| {
        crate::check_cancelled()?;
        Ok(value * i + if i % 2 == 0 { 1 } else { -1 })
    })
}

fn bernoulli_values(n: usize) -> Result<Vec<BigRational>, CombinatoricsError> {
    bernoulli_numbers(n).map_err(|error| match error {
        BernoulliError::Cancelled(reason) => CombinatoricsError::Cancelled(reason),
        BernoulliError::Allocation => CombinatoricsError::CoefficientCapacity { length: n + 1 },
    })
}

fn check_index(n: usize) -> Result<(), CombinatoricsError> {
    crate::check_cancelled()?;
    if n > MAX_SEQUENCE_INDEX {
        return Err(CombinatoricsError::SequenceIndexLimitExceeded {
            requested: n,
            maximum: MAX_SEQUENCE_INDEX,
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum StirlingKind {
    First,
    Second,
}

fn stirling_row(n: usize, k: usize, kind: StirlingKind) -> Result<Vec<BigInt>, CombinatoricsError> {
    let mut row = zero_coefficients::<BigInt>(k + 1)?;
    row[0] = BigInt::one();
    for size in 1..=n {
        crate::check_cancelled()?;
        for j in (1..=k.min(size)).rev() {
            crate::check_cancelled()?;
            let factor = match kind {
                StirlingKind::First => 1 - size as i64,
                StirlingKind::Second => j as i64,
            };
            row[j] = &row[j - 1] + &row[j] * factor;
        }
        row[0] = BigInt::zero();
    }
    Ok(row)
}

fn second_order(
    n: usize,
    second: u8,
    step: impl Fn(usize, &BigInt, &BigInt) -> BigInt,
) -> Result<BigInt, CombinatoricsError> {
    let first = BigInt::one();
    if n == 0 {
        return Ok(first);
    }
    let mut prev_prev = first;
    let mut prev = BigInt::from(second);
    for i in 2..=n {
        crate::check_cancelled()?;
        let next = step(i, &prev, &prev_prev);
        prev_prev = prev;
        prev = next;
    }
    Ok(prev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stirling_transforms_and_touchard_counts() {
        assert_eq!(stirling_first_kind(5, 2).unwrap(), (-50).into());
        assert_eq!(stirling_second_kind(5, 2).unwrap(), 15.into());
        assert_eq!(stirling_first_kind(0, 0).unwrap(), BigInt::one());
        assert_eq!(stirling_second_kind(5, usize::MAX).unwrap(), BigInt::zero());
        for n in 0..=8 {
            for k in 0..=n {
                let product: BigInt = (k..=n)
                    .map(|i| {
                        stirling_first_kind(n, i).unwrap() * stirling_second_kind(i, k).unwrap()
                    })
                    .sum();
                assert_eq!(product, BigInt::from(u8::from(n == k)));
            }
            assert_eq!(
                touchard_polynomial(n)
                    .unwrap()
                    .evaluate(&BigRational::one()),
                BigRational::from_integer(bell_number(n).unwrap())
            );
        }
        assert_eq!(bell_number(8).unwrap(), 4140.into());
        assert_eq!(eulerian_number(4, 1).unwrap(), 11.into());
        assert_eq!(eulerian_number(0, 0).unwrap(), BigInt::one());
    }

    #[test]
    fn bernoulli_difference_identity_and_genocchi_values() {
        assert_eq!(
            bernoulli_number(1).unwrap(),
            BigRational::new((-1).into(), 2.into())
        );
        assert_eq!(
            bernoulli_number(12).unwrap(),
            BigRational::new((-691).into(), 2730.into())
        );
        for n in 1..=8 {
            let p = bernoulli_polynomial(n).unwrap();
            for integer in -2..=2 {
                let x = BigRational::from_integer(integer.into());
                assert_eq!(
                    p.evaluate(&(&x + BigRational::one())) - p.evaluate(&x),
                    x.pow((n - 1) as i32) * BigInt::from(n),
                );
            }
        }
        assert_eq!(genocchi_number(1).unwrap(), BigInt::one());
        assert_eq!(genocchi_number(8).unwrap(), 17.into());
    }

    #[test]
    fn recurrences_accept_indices_beyond_512() {
        let n = 1_024;
        assert_eq!(
            stirling_second_kind(n, 2).unwrap(),
            (BigInt::one() << (n - 1)) - 1_u8
        );
        assert_eq!(
            narayana_number(n, 2).unwrap(),
            BigInt::from(n * (n - 1) / 2)
        );
        assert_eq!(
            catalan_number(n).unwrap() * (n + 1),
            binomial_row(2 * n).nth(n).unwrap()
        );
        assert_eq!(bernoulli_number(513).unwrap(), BigRational::zero());
    }

    #[test]
    fn path_and_derangement_sequences_and_exact_budget() {
        for (f, values) in [
            (motzkin_number as fn(usize) -> _, [1, 1, 2, 4, 9, 21, 51]),
            (large_schroeder_number, [1, 2, 6, 22, 90, 394, 1806]),
            (little_schroeder_number, [1, 1, 3, 11, 45, 197, 903]),
            (catalan_number, [1, 1, 2, 5, 14, 42, 132]),
            (derangement_number, [1, 0, 1, 2, 9, 44, 265]),
        ] {
            for (n, expected) in values.into_iter().enumerate() {
                assert_eq!(f(n).unwrap(), BigInt::from(expected));
            }
        }
        for n in 0..=20 {
            let sum: BigInt = (0..=n).map(|k| narayana_number(n, k).unwrap()).sum();
            assert_eq!(sum, catalan_number(n).unwrap());
        }
        assert!(matches!(
            bell_number(usize::MAX),
            Err(CombinatoricsError::SequenceIndexLimitExceeded { .. })
        ));
    }
}
