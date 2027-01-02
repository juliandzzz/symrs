//! Exact Bernoulli numbers from the integer tangent-number recurrence.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::HighPrecisionError;

/// Failure to construct a dense Bernoulli table.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BernoulliError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("cannot reserve storage for Bernoulli coefficients")]
    Allocation,
}

/// Returns B₀ through Bₙ in ascending order, with B₁ = −1/2.
pub fn bernoulli_numbers(n: usize) -> Result<Vec<BigRational>, BernoulliError> {
    symrs_core::check_cancelled()?;
    let len = n.checked_add(1).ok_or(BernoulliError::Allocation)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| BernoulliError::Allocation)?;
    values.push(BigRational::one());
    if n > 0 {
        values.push(BigRational::new((-1).into(), 2.into()));
    }
    for (k, tangent) in signed_tangents(n / 2)? {
        symrs_core::check_cancelled()?;
        let power = BigInt::one() << k;
        values.push(BigRational::new(tangent * k, (&power - 1) << k));
        if k < n {
            values.push(BigRational::zero());
        }
    }
    Ok(values)
}

/// The sequence `4^(2j-1) B_(2j)/(2j)!`, for `1 <= j <= count`.
pub(crate) fn scaled_bernoulli(
    count: usize,
) -> Result<impl Iterator<Item = BigRational>, HighPrecisionError> {
    let mut factorial = BigInt::one();
    Ok(signed_tangents(count)?.map(move |(k, tangent)| {
        if k > 2 {
            factorial *= k - 2;
            factorial *= k - 1;
        }
        let denominator = &factorial * ((BigInt::one() << k) - 1);
        BigRational::new(tangent << (k - 2), denominator)
    }))
}

impl From<BernoulliError> for HighPrecisionError {
    fn from(error: BernoulliError) -> Self {
        match error {
            BernoulliError::Cancelled(reason) => Self::Cancelled(reason),
            BernoulliError::Allocation => Self::MagnitudeOverflow,
        }
    }
}

// For k = 2, 4, …, return (k, (−1)^(k/2−1) T_(k−1)) where the signed
// tangent number equals 2^k (2^k − 1) B_k / k. Scaled sums can cancel
// these powers before constructing any rational.
fn signed_tangents(count: usize) -> Result<impl Iterator<Item = (usize, BigInt)>, BernoulliError> {
    let row = tangent_numbers(count)?;
    // A row of count BigInts occupies more than 2*count bytes.
    Ok(row.into_iter().enumerate().map(|(i, value)| {
        (
            2 * (i + 1),
            if i.is_multiple_of(2) { value } else { -value },
        )
    }))
}

fn tangent_numbers(count: usize) -> Result<Vec<BigInt>, BernoulliError> {
    let mut row = Vec::new();
    row.try_reserve_exact(count)
        .map_err(|_| BernoulliError::Allocation)?;
    let mut factorial = BigInt::one();
    for j in 0..count {
        symrs_core::check_cancelled()?;
        row.push(factorial.clone());
        factorial *= j + 1;
    }
    // Differentiate powers using (tan^r)′ = r(tan^(r−1) + tan^(r+1)).
    for k in 1..count {
        symrs_core::check_cancelled()?;
        for j in k..count {
            row[j] = &row[j - 1] * (j - k) + &row[j] * (j - k + 2);
        }
    }
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bernoulli_prefix_uses_the_negative_first_number_and_exact_even_values() {
        assert_eq!(bernoulli_numbers(0).unwrap(), [BigRational::one()]);
        let values = bernoulli_numbers(13).unwrap();
        assert_eq!(values.len(), 14);
        assert_eq!(values[1], BigRational::new((-1).into(), 2.into()));
        assert_eq!(values[12], BigRational::new((-691).into(), 2730.into()));
        assert!(values.iter().skip(3).step_by(2).all(Zero::is_zero));
        assert_eq!(
            bernoulli_numbers(usize::MAX),
            Err(BernoulliError::Allocation)
        );
    }

    #[test]
    fn scaled_corrections_agree_with_the_exact_sequence() {
        let values = bernoulli_numbers(20).unwrap();
        let mut factorial = BigInt::one();
        for (i, coefficient) in scaled_bernoulli(10).unwrap().enumerate() {
            let k = 2 * (i + 1);
            factorial *= (k - 1) * k;
            assert_eq!(
                coefficient * &factorial,
                &values[k] * (BigInt::one() << (2 * (k - 1)))
            );
        }
    }
}
