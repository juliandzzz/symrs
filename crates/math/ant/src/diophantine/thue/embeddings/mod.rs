use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::ball::{ComplexBall, RealBall};
use symrs_algebra::extension::{AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError};
use symrs_algebra::high_precision::BinaryPrecision;

use crate::number_field::{NumberField, NumberFieldElement};
use crate::{AntError, Result};

pub(super) fn isolate(field: &NumberField, precision: BinaryPrecision) -> Result<Vec<ComplexBall>> {
    let coefficients: Vec<_> = field
        .polynomial()
        .iter()
        .cloned()
        .map(BigRational::from_integer)
        .collect();
    let (real, complex_pairs) = field.signature();
    // log10(2) < 1/3, so this decimal refinement is finer than the binary grid.
    let digits = precision.bits().div_ceil(3) + 4;
    let mut result = Vec::with_capacity(field.degree());
    for i in 0..real {
        let mut root = AlgebraicRoot::new(coefficients.iter().cloned(), i).map_err(root_error)?;
        let (lo, hi) = root.refine(digits);
        result.push(ComplexBall::from_real(ball(lo, hi, precision)?));
    }
    if field.degree() == 3 && complex_pairs == 1 {
        let alpha = result[0].real();
        let two = RealBall::from_rational(&BigRational::from_integer(2.into()), precision);
        let a = RealBall::from_rational(&coefficients[2], precision);
        let b = RealBall::from_rational(&coefficients[1], precision);
        let re = lift(a.add(alpha).neg().div(&two))?;
        let im = lift(b.sub(&re.mul(alpha).mul(&two)).sub(&re.mul(&re)).sqrt())?;
        result.push(ComplexBall::new(re.clone(), im.clone()));
        result.push(ComplexBall::new(re, im.neg()));
        return Ok(result);
    }
    for i in 0..complex_pairs {
        let mut root =
            ComplexAlgebraicRoot::new(coefficients.iter().cloned(), 2 * i).map_err(root_error)?;
        let ((rl, ru), (il, iu)) = root.refine(digits).map_err(root_error)?;
        let re = ball(rl, ru, precision)?;
        let im = ball(il, iu, precision)?;
        result.push(ComplexBall::new(re.clone(), im.clone()));
        result.push(ComplexBall::new(re, im.neg()));
    }
    Ok(result)
}

pub(super) fn evaluate(element: &NumberFieldElement, root: &ComplexBall) -> ComplexBall {
    element
        .coefficients()
        .iter()
        .rev()
        .fold(ComplexBall::zero(root.precision()), |value, c| {
            value
                .mul(root)
                .add(&ComplexBall::from_real(RealBall::from_rational(
                    c,
                    root.precision(),
                )))
        })
}

pub(super) fn log_abs(value: &ComplexBall) -> Result<RealBall> {
    let two = RealBall::from_rational(&BigRational::from_integer(2.into()), value.precision());
    lift(value.norm_squared().ln().and_then(|ln| ln.div(&two)))
}

pub(super) fn lift<T>(value: symrs_algebra::ball::Result<T>) -> Result<T> {
    value.map_err(|_| AntError::ResourceLimit("Thue ball arithmetic precision"))
}

/// Upper bounds on the coefficients of γ from bounds on each |σ_i(γ)|.
pub(super) fn coefficient_box(
    roots: &[ComplexBall],
    bounds: &[BigRational],
    index: &BigInt,
) -> Result<Vec<BigInt>> {
    let d = roots.len();
    let mut totals = vec![BigRational::zero(); d];
    for (i, root) in roots.iter().enumerate() {
        let mut denominator = BigRational::one();
        let mut numerator = vec![BigRational::one()];
        for (j, other) in roots.iter().enumerate() {
            if i == j {
                continue;
            }
            let gap = root.sub(other).abs().lower();
            if !gap.is_positive() {
                return Err(AntError::ResourceLimit("Thue root separation precision"));
            }
            denominator *= gap;
            let modulus = other.abs().upper();
            numerator.push(BigRational::zero());
            for k in (1..numerator.len()).rev() {
                numerator[k] = &numerator[k] * &modulus + &numerator[k - 1];
            }
            numerator[0] *= modulus;
        }
        for (total, coeff) in totals.iter_mut().zip(numerator) {
            *total += coeff * &bounds[i] / &denominator;
        }
    }
    Ok(totals
        .into_iter()
        .map(|x| (x * index).to_integer())
        .collect())
}

fn ball(lo: &BigRational, hi: &BigRational, precision: BinaryPrecision) -> Result<RealBall> {
    lift(RealBall::from_bounds(lo.clone(), hi.clone(), precision))
}

fn root_error(error: ExtensionError) -> AntError {
    match error {
        ExtensionError::RootIndexOutOfBounds { .. }
        | ExtensionError::InvalidMinimalPolynomial
        | ExtensionError::ReducibleMinimalPolynomial => {
            AntError::Arithmetic("Thue embedding isolation")
        }
        _ => AntError::ResourceLimit("Thue embedding isolation"),
    }
}
