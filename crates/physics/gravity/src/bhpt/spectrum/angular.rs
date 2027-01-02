use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::check_cancelled;

use super::{SpectrumError, spherical_eigenvalue, validate_mode};

/// Computes the exact rational coefficients `[A_0, ..., A_order]` of
/// the `c = 0` branch of the spin-weighted spheroidal eigenvalue.
///
/// This implements formal perturbation theory, not a convergence claim at
/// finite or complex `c`. The spherical basis is restricted to fixed `s,m`
/// (integers). Multiplication by `x` changes `l` by at most one, so through
/// order `k` only modes with `|l' - l| <= k` can contribute.
///
/// See [Cook & Zalutskiy (2014), Eqs. (52)–(54)](https://arxiv.org/abs/1410.7698)
/// for the angular operator in the spherical basis. Here a diagonal rescaling
/// removes square roots before doing perturbation theory.
///
/// # Errors
/// Returns an error for an inadmissible mode or if the order-dependent
/// workspace cannot be represented or allocated.
pub fn spheroidal_eigenvalue_series(
    spin: i32,
    ell: u32,
    m: i32,
    order: usize,
) -> Result<Vec<BigRational>, SpectrumError> {
    validate_mode(spin, ell, m)?;
    check_cancelled()?;
    let radius = u64::try_from(order).map_err(|_| SpectrumError::SeriesWorkspace(order))?;
    let spherical = spherical_eigenvalue(spin, ell);
    let ell = u64::from(ell);
    let first = ell
        .saturating_sub(radius)
        .max(u64::from(spin.unsigned_abs().max(m.unsigned_abs())));
    let center = usize::try_from(ell - first).map_err(|_| SpectrumError::SeriesWorkspace(order))?;
    let width = order
        .checked_add(center)
        .and_then(|n| n.checked_add(1))
        .ok_or(SpectrumError::SeriesWorkspace(order))?;
    let mut eigenvalues = workspace(order + 1, order)?;
    eigenvalues.push(BigRational::from_integer(spherical));
    if order == 0 {
        return Ok(eigenvalues);
    }

    let mut basis = workspace(width, order)?;
    let mut vectors = workspace(order, order)?;
    let l = BigInt::from(ell);
    let s = BigInt::from(spin);
    let m = BigInt::from(m);
    let two_s = BigRational::from_integer(&s * 2);
    for offset in 0..width {
        check_cancelled()?;
        let j = BigInt::from(first) + BigInt::from(offset);
        basis.push(CosineRow::new(&j, &s, &m, &l));
    }
    let mut leading = zero_vector(width, order)?;
    leading[center] = BigRational::one();
    vectors.push(leading);

    // Fix the eigenvector component at l to exactly one. Projection onto
    // that component gives A_k; the complement is solved with diagonal gaps.
    let mut x_previous: Option<Vec<BigRational>> = None;
    for k in 1..=order {
        check_cancelled()?;
        let x_current = apply_cosine(&basis, &vectors[k - 1], order)?;
        let mut rhs = if let Some(previous) = x_previous.take() {
            apply_cosine(&basis, &previous, order)?
        } else {
            zero_vector(width, order)?
        };
        for (value, x) in rhs.iter_mut().zip(&x_current) {
            *value = &two_s * x - &*value;
        }
        eigenvalues.push(rhs[center].clone());
        if k < order {
            rhs[center] = BigRational::zero();
            for (j, value) in rhs
                .iter_mut()
                .enumerate()
                .take(center + k + 1)
                .skip(center.saturating_sub(k))
            {
                if j != center {
                    for p in 1..k {
                        check_cancelled()?;
                        *value -= &eigenvalues[p] * &vectors[k - p][j];
                    }
                    *value /= &basis[j].gap;
                }
            }
            vectors.push(rhs);
            x_previous = Some(x_current);
        }
    }
    Ok(eigenvalues)
}

/// Computes exact rational coefficients `[lambda_0, ..., lambda_order]` for
/// the radial separation constant `lambda = A - 2*m*c + c²`.
///
/// This is the same formal angular branch as [`spheroidal_eigenvalue_series`];
/// only the linear and quadratic coefficients are shifted. Pass `A`, not
/// `lambda`, to [`super::kerr_leaver_radial`].
///
/// # Errors
/// Returns the same errors as [`spheroidal_eigenvalue_series`].
pub fn radial_separation_series(
    spin: i32,
    ell: u32,
    m: i32,
    order: usize,
) -> Result<Vec<BigRational>, SpectrumError> {
    let mut coefficients = spheroidal_eigenvalue_series(spin, ell, m, order)?;
    if order >= 1 {
        coefficients[1] -= BigRational::from_integer(BigInt::from(2 * i64::from(m)));
    }
    if order >= 2 {
        coefficients[2] += BigRational::one();
    }
    Ok(coefficients)
}

struct CosineRow {
    diagonal: BigRational,
    upper: BigRational,
    gap: BigRational,
}

impl CosineRow {
    fn new(j: &BigInt, s: &BigInt, m: &BigInt, ell: &BigInt) -> Self {
        let q = j + 1u32;
        let q2 = &q * &q;
        let diagonal = if j.is_zero() {
            BigRational::zero()
        } else {
            BigRational::new(-s * m, j * &q)
        };
        Self {
            diagonal,
            upper: BigRational::new((&q2 - m * m) * (&q2 - s * s), &q2 * (4u32 * &q2 - 1u32)),
            gap: BigRational::from_integer((ell - j) * (ell + &q)),
        }
    }
}

fn apply_cosine(
    basis: &[CosineRow],
    vector: &[BigRational],
    order: usize,
) -> Result<Vec<BigRational>, SpectrumError> {
    // In the rescaled basis d_(j+1) = F_j d_j; the subdiagonal is 1
    // and the superdiagonal is F_j², with F_j from Eq. (52b).
    let mut product = workspace(basis.len(), order)?;
    for (j, row) in basis.iter().enumerate() {
        check_cancelled()?;
        let mut value = &row.diagonal * &vector[j];
        if j != 0 {
            value += &vector[j - 1];
        }
        if j + 1 < basis.len() {
            value += &row.upper * &vector[j + 1];
        }
        product.push(value);
    }
    Ok(product)
}

fn workspace<T>(capacity: usize, order: usize) -> Result<Vec<T>, SpectrumError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| SpectrumError::SeriesWorkspace(order))?;
    Ok(result)
}

fn zero_vector(width: usize, order: usize) -> Result<Vec<BigRational>, SpectrumError> {
    let mut entries = workspace(width, order)?;
    entries.resize_with(width, BigRational::zero);
    Ok(entries)
}
