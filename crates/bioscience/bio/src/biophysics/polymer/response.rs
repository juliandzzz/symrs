//! Exact thermodynamic-limit WLC response from the spherical rotor.

use std::collections::TryReserveError;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// Failure to size an exact WLC coefficient table.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum WlcSeriesError {
    /// The requested order plus its constant coefficient cannot be indexed.
    #[error("WLC extension series order exceeds the index range")]
    OrderOverflow,
    /// The coefficient table could not be reserved.
    #[error(transparent)]
    Capacity(#[from] TryReserveError),
}

/// Exact Taylor coefficients of the thermodynamic-limit WLC fractional
/// extension, in ascending powers of `h = F p/(k_B T)`, including the
/// constant coefficient and the specified order. This is a local expansion
/// at zero load, not a finite-force interpolation or finite-contour law.
///
/// In persistence-length units the transfer generator is `Δ/2 + h x`,
/// where `x` is the direction cosine and `Δ` the spherical Laplacian. The
/// extension is the derivative of its largest eigenvalue. The axisymmetric
/// eigenfunction is expanded in Legendre polynomials with `a_0(h)=1`,
/// giving `λ(h)=h a_1(h)/3`. Multiplication by `x` only couples adjacent
/// Legendre modes, so at Taylor degree `k` no mode above `k` is needed.
/// Reflection `x → -x` makes the eigenvalue even and the extension odd.
/// The triangular recurrence uses `O(order²)` stored rational coefficients
/// and `O(order³)` rational operations, excluding bit complexity.
///
/// # Errors
/// Returns [`WlcSeriesError`] on index overflow or a failed table reservation.
pub fn thermodynamic_extension_series(order: usize) -> Result<Vec<BigRational>, WlcSeriesError> {
    let count = order.checked_add(1).ok_or(WlcSeriesError::OrderOverflow)?;
    let mut extension = reserved(count)?;
    let mut eigenvalue = reserved(count)?;
    let mut modes: Vec<Vec<BigRational>> = reserved(count)?;
    extension.push(BigRational::zero());
    eigenvalue.push(BigRational::zero());
    modes.push(vec![BigRational::one()]);
    for k in 1..=order {
        let previous = &modes[k - 1];
        eigenvalue.push(
            previous
                .get(1)
                .map_or_else(BigRational::zero, |a1| a1 / BigInt::from(3)),
        );
        let mut row = reserved(k + 1)?;
        row.resize_with(k + 1, BigRational::zero);
        let first = if k.is_multiple_of(2) { 2 } else { 1 };
        for (l, value) in row.iter_mut().enumerate().skip(first).step_by(2) {
            *value = mode_coefficient(l, &modes, &eigenvalue);
        }
        let derivative_factor = BigRational::new(BigInt::from(k + 1), BigInt::from(3));
        extension.push(&row[1] * derivative_factor);
        modes.push(row);
    }
    Ok(extension)
}

fn mode_coefficient(
    index: usize,
    modes: &[Vec<BigRational>],
    eigenvalue: &[BigRational],
) -> BigRational {
    let k = modes.len();
    let previous = &modes[k - 1];
    let l = BigInt::from(index);
    let next_l = &l + 1u8;
    let from_lower = BigRational::new(l.clone(), &l * 2u8 - 1u8);
    let mut coupled = &previous[index - 1] * from_lower;
    if let Some(higher_mode) = previous.get(index + 1) {
        let from_higher = BigRational::new(next_l.clone(), &l * 2u8 + 3u8);
        coupled += higher_mode * from_higher;
    }
    // Parity eliminates odd λ coefficients; a mode of index l starts at h^l.
    for (j, lambda) in eigenvalue[..=k - index]
        .iter()
        .enumerate()
        .skip(2)
        .step_by(2)
    {
        coupled -= lambda * &modes[k - j][index];
    }
    let inverse_decay_rate = BigRational::new(2.into(), l * next_l);
    coupled * inverse_decay_rate
}

fn reserved<T>(count: usize) -> Result<Vec<T>, TryReserveError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    Ok(values)
}
