//! Certified polynomial roots, interval Newton and preconditioned Krawczyk enclosures.

mod polynomial;

pub use polynomial::certify_polynomial_roots;

use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{Error, RealBall, Result};

/// Computes the interval Newton image `m - f(m) / f'(X)` of `region = X`.
///
/// The inputs must enclose the value at the exact midpoint `m` and the
/// derivative on all of `X`. The image encloses every zero in `X` by
/// the mean-value theorem; an image by itself is not an existence proof.
pub fn interval_newton_step(
    region: &RealBall,
    value_at_center: &RealBall,
    derivative: &RealBall,
) -> Result<RealBall> {
    let center = RealBall::from_rational(region.midpoint(), region.precision());
    Ok(center.sub(&value_at_center.div(derivative)?))
}

/// Proves existence and uniqueness in `region`, and returns a narrower
/// enclosure of that zero when the Newton image is strictly interior.
///
/// The callbacks must enclose a single real function and its derivative,
/// with that function continuously differentiable on the region. Exclusion
/// of zero from the derivative gives strict monotonicity. Strict inclusion
/// of the image gives an endpoint sign change (or the midpoint is a zero).
pub fn certify_unique_root_1d(
    region: &RealBall,
    value: impl FnOnce(&RealBall) -> Result<RealBall>,
    derivative: impl FnOnce(&RealBall) -> Result<RealBall>,
) -> Result<RealBall> {
    let center = RealBall::from_rational(region.midpoint(), region.precision());
    let image = interval_newton_step(region, &value(&center)?, &derivative(region)?)?;
    if !region.strictly_encloses(&image) {
        return Err(Error::NoCertificate);
    }
    Ok(image)
}

/// Image and norm bounds for the map `T(x) = x - C F(x)` on a real box.
/// Computing the image alone makes no claim that `F` has a zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KrawczykBox {
    image: Vec<RealBall>,
    correction_upper: BigRational,
    contraction_upper: BigRational,
    strict_self_map: bool,
}

impl KrawczykBox {
    /// `value_at_center` must enclose `F(m)` at the exact box midpoint;
    /// `jacobian` must enclose every Jacobian on the box, both for the same
    /// continuously differentiable `F`. Rows of `preconditioner` specify
    /// the exact rational matrix `C`, typically close to an inverse Jacobian.
    pub fn new(
        region: &[RealBall],
        value_at_center: &[RealBall],
        jacobian: &[Vec<RealBall>],
        preconditioner: &[Vec<BigRational>],
    ) -> Result<Self> {
        let n = region.len();
        if n == 0
            || value_at_center.len() != n
            || !is_square(jacobian, n)
            || !is_square(preconditioner, n)
        {
            return Err(Error::DimensionMismatch);
        }
        let displacement: Vec<_> = region
            .iter()
            .map(|x| RealBall::ordered_bounds(-x.radius(), x.radius().clone(), x.precision()))
            .collect();
        let columns = (0..n)
            .map(|j| {
                jacobian
                    .iter()
                    .map(|row| row[j].clone())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut result = Self {
            image: Vec::with_capacity(n),
            correction_upper: BigRational::zero(),
            contraction_upper: BigRational::zero(),
            strict_self_map: true,
        };
        for (i, (x, row)) in region.iter().zip(preconditioner).enumerate() {
            let precision = x.precision();
            let point = RealBall::from_rational(x.midpoint(), precision);
            let row: Vec<_> = row
                .iter()
                .map(|entry| RealBall::from_rational(entry, precision))
                .collect();
            let correction = RealBall::dot(&row, value_at_center, precision)?;
            let defect = columns
                .iter()
                .enumerate()
                .map(|(j, column)| {
                    let entry = RealBall::dot(&row, column, precision)?;
                    Ok(if i == j {
                        RealBall::one(precision).sub(&entry)
                    } else {
                        entry.neg()
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let image =
                point
                    .sub(&correction)
                    .add(&RealBall::dot(&defect, &displacement, precision)?);
            result.include_row(x, image, &correction, &defect);
        }
        Ok(result)
    }

    pub fn image(&self) -> &[RealBall] {
        &self.image
    }

    /// Intersects a candidate subbox of the original region with this image.
    /// Every zero in the candidate is retained. Returns `false` on disjoint
    /// boxes without modifying the candidate; `true` is not an existence proof.
    ///
    /// # Errors
    /// Returns a dimension error for nonconforming boxes and propagates cancellation.
    pub fn contract(&self, region: &mut [RealBall]) -> Result<bool> {
        if region.len() != self.image.len() {
            return Err(Error::DimensionMismatch);
        }
        let mut contracted = Vec::with_capacity(region.len());
        for (x, y) in region.iter().zip(&self.image) {
            symrs_core::check_cancelled()?;
            let Some(overlap) = x.intersect(y) else {
                return Ok(false);
            };
            contracted.push(overlap);
        }
        for (x, refined) in region.iter_mut().zip(contracted) {
            *x = refined;
        }
        Ok(true)
    }

    /// Upper bound for the infinity norm of `C F(m)`.
    pub fn correction_upper(&self) -> &BigRational {
        &self.correction_upper
    }

    /// Uniform upper bound for the infinity operator norm of `I - C DF`.
    pub fn contraction_upper(&self) -> &BigRational {
        &self.contraction_upper
    }

    /// Strict inclusion makes `T` a self-map, and a norm below one makes
    /// it a contraction. That bound also makes `C DF(m)` invertible by the
    /// Neumann-series lemma, so `C` is invertible and fixed points are zeros.
    pub fn certify(self) -> Result<Vec<RealBall>> {
        if !self.strict_self_map || self.contraction_upper >= BigRational::one() {
            return Err(Error::NoCertificate);
        }
        Ok(self.image)
    }

    fn include_row(
        &mut self,
        region: &RealBall,
        image: RealBall,
        correction: &RealBall,
        defect: &[RealBall],
    ) {
        let row_norm: BigRational = defect.iter().map(|entry| entry.abs().upper()).sum();
        self.correction_upper =
            std::mem::take(&mut self.correction_upper).max(correction.abs().upper());
        self.contraction_upper = std::mem::take(&mut self.contraction_upper).max(row_norm);
        self.strict_self_map &= region.strictly_encloses(&image);
        self.image.push(image);
    }
}

/// Proves exactly one zero in `region` and encloses it in the returned box.
/// The callbacks must enclose `F` at the supplied point and `DF` on the
/// entire supplied box, for a continuously differentiable `F`.
pub fn certify_unique_root_nd(
    region: &[RealBall],
    preconditioner: &[Vec<BigRational>],
    value: impl FnOnce(&[RealBall]) -> Result<Vec<RealBall>>,
    jacobian: impl FnOnce(&[RealBall]) -> Result<Vec<Vec<RealBall>>>,
) -> Result<Vec<RealBall>> {
    if region.is_empty() || !is_square(preconditioner, region.len()) {
        return Err(Error::DimensionMismatch);
    }
    let center: Vec<_> = region
        .iter()
        .map(|x| RealBall::from_rational(x.midpoint(), x.precision()))
        .collect();
    KrawczykBox::new(region, &value(&center)?, &jacobian(region)?, preconditioner)?.certify()
}

fn is_square<T>(rows: &[Vec<T>], dimension: usize) -> bool {
    rows.len() == dimension && rows.iter().all(|row| row.len() == dimension)
}
