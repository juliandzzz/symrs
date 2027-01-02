//! Certified archimedean images in the defining power basis.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::ball::{ComplexBall, RealBall, linear};
use symrs_algebra::extension::{AlgebraicRoot, ComplexAlgebraicRoot, ExtensionError};
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_core::check_cancelled;

use super::{NumberField, NumberFieldElement};
use crate::{AntError, Result};

/// One place per real root and one per upper-half-plane conjugate pair.
pub(crate) struct Embeddings {
    places: Vec<ComplexBall>,
    real: usize,
}

impl Embeddings {
    pub(crate) fn new(field: &NumberField, precision: BinaryPrecision) -> Result<Self> {
        check_cancelled()?;
        let (real, complex_pairs) = field.signature();
        // log10(2) < 1/3, so decimal refinement is finer than the binary grid.
        let digits = precision.bits().div_ceil(3) + 4;
        let mut roots = Vec::new();
        roots
            .try_reserve_exact(real + complex_pairs)
            .map_err(|_| AntError::ResourceLimit("embedding count"))?;
        for i in 0..real {
            let root = RealPlace::new(field, i)?.enclose(digits, precision)?;
            roots.push(ComplexBall::from_real(root));
        }
        let coefficients = field.0.modulus.coefficients();
        for i in 0..complex_pairs {
            check_cancelled()?;
            let upper = if complex_pairs == 1 {
                last_conjugate(coefficients, &roots, precision)?
            } else {
                // Only even indices require isolation: the following root is its conjugate.
                let mut root = ComplexAlgebraicRoot::new(coefficients.iter().cloned(), 2 * i)
                    .map_err(root_error)?;
                let (re, im) = root.refine(digits).map_err(root_error)?;
                ComplexBall::new(interval(re, precision)?, interval(im, precision)?)
            };
            roots.push(upper);
        }
        Ok(Self {
            places: roots,
            real,
        })
    }

    pub(crate) fn precision(&self) -> BinaryPrecision {
        self.places[0].precision()
    }

    /// Expand the upper representatives in the same order used for element images.
    pub(crate) fn roots(&self) -> Result<Vec<ComplexBall>> {
        self.expand(|root| Ok(root.clone()))
    }

    pub(crate) fn images(&self, element: &NumberFieldElement) -> Result<Vec<ComplexBall>> {
        self.expand(|root| evaluate(element, root))
    }

    pub(crate) fn logs(&self, element: &NumberFieldElement) -> Result<Vec<RealBall>> {
        self.places
            .iter()
            .map(|root| log_abs(&evaluate(element, root)?))
            .collect()
    }

    fn expand(
        &self,
        mut image: impl FnMut(&ComplexBall) -> Result<ComplexBall>,
    ) -> Result<Vec<ComplexBall>> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(self.places.len() + (self.places.len() - self.real))
            .map_err(|_| AntError::ResourceLimit("embedding count"))?;
        for (i, root) in self.places.iter().enumerate() {
            check_cancelled()?;
            let value = image(root)?;
            if i < self.real {
                result.push(value);
            } else {
                let conjugate = value.conjugate();
                result.extend([value, conjugate]);
            }
        }
        Ok(result)
    }

    /// Bounds integral coordinates from radii in real, Re and Im coordinates.
    pub(crate) fn integral_box(
        &self,
        field: &NumberField,
        radii: &[BigRational],
    ) -> Result<Vec<BigInt>> {
        let images = field
            .integral_basis()
            .iter()
            .map(|row| self.coordinates(&field.power_element(row.clone())))
            .collect::<Result<Vec<_>>>()?;
        let inverse = linear::inverse(&images, self.precision())?.ok_or(
            AntError::ResourceLimit("integral basis embedding precision"),
        )?;
        // For row coordinates x we have xB = σ(γ), hence x = σ(γ) B⁻¹.
        Ok((0..field.degree())
            .map(|j| {
                inverse
                    .iter()
                    .zip(radii)
                    .map(|(row, radius)| row[j].abs().upper() * radius)
                    .sum::<BigRational>()
                    .to_integer()
            })
            .collect())
    }

    pub(super) fn coordinates(&self, element: &NumberFieldElement) -> Result<Vec<RealBall>> {
        let mut coordinates = Vec::with_capacity(element.field().degree());
        for (i, root) in self.places.iter().enumerate() {
            let value = evaluate(element, root)?;
            coordinates.push(value.real().clone());
            if i >= self.real {
                coordinates.push(value.imaginary().clone());
            }
        }
        Ok(coordinates)
    }
}

/// An individual real place can be refined without isolating unrequested places.
#[derive(Clone, Debug)]
pub(crate) struct RealPlace(AlgebraicRoot);

impl RealPlace {
    pub(crate) fn new(field: &NumberField, index: usize) -> Result<Self> {
        check_cancelled()?;
        let coefficients = field.0.modulus.coefficients();
        Ok(Self(
            AlgebraicRoot::new(coefficients.iter().cloned(), index).map_err(root_error)?,
        ))
    }

    pub(crate) fn enclose(&mut self, digits: u32, precision: BinaryPrecision) -> Result<RealBall> {
        interval(self.0.try_refine(digits).map_err(root_error)?, precision)
    }

    pub(crate) fn image(
        &mut self,
        element: &NumberFieldElement,
        digits: u32,
        precision: BinaryPrecision,
    ) -> Result<RealBall> {
        let root = self.enclose(digits, precision)?;
        Ok(evaluate(element, &ComplexBall::from_real(root))?
            .real()
            .clone())
    }
}

pub(crate) fn evaluate(element: &NumberFieldElement, root: &ComplexBall) -> Result<ComplexBall> {
    let mut value = ComplexBall::zero(root.precision());
    for coefficient in element.coefficients().iter().rev() {
        check_cancelled()?;
        let term = RealBall::from_rational(coefficient, root.precision());
        value = value.mul(root).add(&ComplexBall::from_real(term));
    }
    Ok(value)
}

pub(crate) fn log_abs(value: &ComplexBall) -> Result<RealBall> {
    if value.contains_zero() {
        return Err(AntError::ResourceLimit("embedding logarithm precision"));
    }
    Ok(value.norm_squared().ln()?.div_int(2)?)
}

fn interval(
    (lo, hi): (&BigRational, &BigRational),
    precision: BinaryPrecision,
) -> Result<RealBall> {
    Ok(RealBall::from_bounds(lo.clone(), hi.clone(), precision)?)
}

// With one conjugate pair left, the first two elementary symmetric sums
// determine its real part and squared modulus without 2D root isolation.
fn last_conjugate(
    coefficients: &[BigRational],
    roots: &[ComplexBall],
    precision: BinaryPrecision,
) -> Result<ComplexBall> {
    let d = coefficients.len() - 1;
    let mut sum = RealBall::from_rational(&coefficients[d - 1], precision).neg();
    let mut pairs = RealBall::from_rational(&coefficients[d - 2], precision);
    for root in roots {
        sum = sum.sub(root.real());
        pairs = pairs.sub(&root.real().mul(&sum));
    }
    let re = sum.div_int(2)?;
    let im_squared = pairs.sub(&re.mul(&re));
    if !im_squared.is_strictly_positive() {
        return Err(AntError::ResourceLimit("conjugate pair precision"));
    }
    Ok(ComplexBall::new(re, im_squared.sqrt()?))
}

fn root_error(error: ExtensionError) -> AntError {
    match error {
        ExtensionError::Cancelled(reason) => AntError::Cancelled(reason),
        ExtensionError::ResourceLimit => AntError::ResourceLimit("archimedean root isolation"),
        _ => AntError::Arithmetic("archimedean root isolation"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_bigint::BigInt;

    #[test]
    fn mixed_cubic_places_and_conjugates_share_the_monic_presentation() -> Result<()> {
        let coefficients = [-1, 0, 0, 2]
            .into_iter()
            .map(|x| BigRational::from_integer(x.into()))
            .collect();
        let field = NumberField::from_rationals(coefficients)?;
        let p = BinaryPrecision::new(72)?;
        let embeddings = Embeddings::new(&field, p)?;
        assert_eq!(embeddings.logs(&field.one())?.len(), 2);
        let roots = embeddings.roots()?;
        assert!(roots[0].is_real());
        assert!(roots[1].imaginary().is_strictly_positive());
        assert_eq!(roots[1].conjugate(), roots[2]);
        let two = ComplexBall::from_real(RealBall::from_integer(2, p));
        for root in &roots {
            assert!(
                root.pow_u32(3)
                    .mul(&two)
                    .sub(&ComplexBall::one(p))
                    .contains_zero()
            );
        }
        let coordinates = embeddings.coordinates(&field.generator())?;
        assert_eq!(coordinates.len(), 3);
        assert!(coordinates[0].encloses(roots[0].real()));
        assert!(coordinates[1].encloses(roots[1].real()));
        assert!(coordinates[2].encloses(roots[1].imaginary()));
        Ok(())
    }

    #[test]
    fn selected_places_preserve_order_and_refinement_cancellation() -> Result<()> {
        let field = NumberField::new([-2, 0, 1].map(BigInt::from).to_vec())?;
        let p = BinaryPrecision::new(64)?;
        let embeddings = Embeddings::new(&field, p)?;
        let roots = embeddings.roots()?;
        assert!(roots[0].real().is_strictly_negative());
        assert!(roots[1].real().is_strictly_positive());
        let mut place = RealPlace::new(&field, 1)?;
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            assert!(matches!(place.enclose(40, p), Err(AntError::Cancelled(_))));
            assert!(matches!(
                Embeddings::new(&field, p),
                Err(AntError::Cancelled(_))
            ));
        });
        Ok(())
    }
}
