use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{
    MAX_MELLIN_LABEL, MellinError, factorial, half_dimension, integer, rising, validate_label,
    validate_scalar_dimension,
};

/// Identical bosonic generalized-free-field OPE data for a double-trace label `(n, spin)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GffOpeData {
    /// The unperturbed dimension `2 delta + 2 n + spin`.
    pub dimension: BigRational,
    /// Squared OPE coefficient in the unit lightcone-block convention of this module.
    /// Zero means that this label is absent from the OPE.
    pub coefficient_squared: BigRational,
}

/// Returns exact OPE data in the expansion of `1 + U^delta + (U/V)^delta`.
///
/// The identity has coefficient one and is not included in the double-trace family.
/// In one dimension only `spin = 0` is defined; the block there is normalized as
/// `z^dimension ₂F₁(dimension, dimension; 2 dimension; z)`.
///
/// Uses Fitzpatrick–Kaplan ([arXiv:1112.4845], eq. (43)) with both Wick pairings
/// for identical fields.
///
/// [arXiv:1112.4845]: https://arxiv.org/abs/1112.4845
///
/// # Errors
/// Rejects zero spacetime dimension, nonpositive or below-bound `delta`, and nonzero spin in 1D.
/// Returns [`MellinError::Size`] if `n` or `spin` exceeds [`MAX_MELLIN_LABEL`].
pub fn gff_ope_data(
    spacetime_dimension: u32,
    delta: &BigRational,
    n: u32,
    spin: u32,
) -> Result<GffOpeData, MellinError> {
    let h = half_dimension(spacetime_dimension)?;
    validate_scalar_dimension(delta, &h)?;
    if spacetime_dimension == 1 && spin != 0 {
        return Err(MellinError::SpinInOneDimension);
    }
    validate_label(n, MAX_MELLIN_LABEL)?;
    validate_label(spin, MAX_MELLIN_LABEL)?;
    let dimension = (delta + integer(n)) * integer(2) + integer(spin);
    let excess = delta - &h + BigRational::one();
    let coefficient_squared = if spin % 2 == 1 || (n != 0 && excess.is_zero()) {
        BigRational::zero()
    } else {
        mean_field_coefficient(delta, &h, n, spin, &excess)
    };
    Ok(GffOpeData {
        dimension,
        coefficient_squared,
    })
}

// The d=1, spin=0 specialization is the SL(2) bosonic GFF formula, by duplication.
fn mean_field_coefficient(
    delta: &BigRational,
    h: &BigRational,
    n: u32,
    spin: u32,
    excess: &BigRational,
) -> BigRational {
    let twice_delta = delta * integer(2);
    let radial = integer(n);
    let angular = integer(spin);
    let radial_numerator = rising(excess, n);
    let angular_numerator = rising(delta, n) * rising(&(delta + &radial), spin);
    let denominator = rising(&(h + &angular), n)
        * rising(
            &(&twice_delta + &radial - h * integer(2) + BigRational::one()),
            n,
        )
        * rising(
            &(&twice_delta + &radial * integer(2) + &angular - BigRational::one()),
            spin,
        )
        * rising(&(&twice_delta + &radial + &angular - h), n)
        * BigRational::from_integer(factorial(n) * factorial(spin));
    integer(2) * &radial_numerator * &radial_numerator * &angular_numerator * &angular_numerator
        / denominator
}
