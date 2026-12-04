//! Exact short Weierstrass curves and isogenies in characteristic greater than three.
//!
//! The algorithms are variable-time and intended for symbolic computation, not
//! for operations on secret keys or scalars.

use std::num::NonZeroU64;

use num_bigint::BigUint;
use symrs_algebra::modular::finite_field::PrimeField;
use thiserror::Error;

use crate::ext_field::{ExtFieldElem, FiniteExtField};

mod arithmetic;
mod division;
mod velu;

use arithmetic::{Affine, Curve};
pub use division::{DivisionPolynomial, MAX_DIVISION_POLYNOMIAL_INDEX};
pub use velu::{MAX_VELU_KERNEL_ORDER, VeluIsogeny, velu_isogeny};

/// Maximum number of bits in an input to scalar multiplication.
pub const MAX_SCALAR_BITS: u64 = 8192;

/// Invalid inputs or an exhausted explicit bound in elliptic-curve arithmetic.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum EccError {
    /// The short Weierstrass formulas require a field of characteristic greater than three.
    #[error("short Weierstrass curves do not support characteristic {characteristic}")]
    UnsupportedCharacteristic { characteristic: u64 },
    /// The discriminant of the proposed curve vanishes.
    #[error("short Weierstrass curve is singular")]
    SingularCurve,
    /// Extension field elements do not belong to the requested field presentation.
    #[error("elliptic-curve inputs belong to different fields")]
    DifferentFields,
    /// The point belongs to a different curve, including its field presentation.
    #[error("point belongs to a different elliptic curve")]
    DifferentCurves,
    /// The supplied affine coordinates do not satisfy the curve equation.
    #[error("coordinates do not satisfy the elliptic-curve equation")]
    PointNotOnCurve,
    /// No positive multiple through the specified bound gave the identity.
    #[error("point order exceeds search bound {bound}")]
    PointOrderLimit { bound: NonZeroU64 },
    /// The scalar exceeds the supported bit length.
    #[error("scalar bit length {bits} exceeds the limit {max}")]
    ScalarBitLimit { bits: u64, max: u64 },
    /// The polynomial index exceeds the dense polynomial bound.
    #[error("division polynomial index {index} exceeds the limit {max}")]
    DivisionIndexLimit { index: usize, max: usize },
    /// The pairing order is less than two or is not coprime to the characteristic.
    #[error(
        "pairing order {order} must be at least two and coprime to characteristic {characteristic}"
    )]
    InvalidPairingOrder { order: u64, characteristic: u64 },
    /// An argument required to be in the specified torsion subgroup is not in it.
    #[error("point is not killed by pairing order {order}")]
    PointNotInTorsion { order: u64 },
    /// The reduced Tate pairing requires the field to contain all roots of unity of the given order.
    #[error("pairing order {order} does not divide the field cardinality minus one")]
    MissingRootsOfUnity { order: u64 },
    /// A supplied kernel has order zero or exceeds the certification bound.
    #[error("kernel order {order} must be in 1..={max}")]
    InvalidKernelOrder { order: usize, max: usize },
    /// The proposed point set is not a subgroup.
    #[error("proposed kernel is not a subgroup")]
    KernelNotSubgroup,
    /// Repeating a point does not increase the order of the kernel.
    #[error("proposed kernel contains duplicate points")]
    DuplicateKernelPoint,
    /// The generator does not have the requested exact order.
    #[error("kernel generator does not have exact order {order}")]
    WrongKernelGeneratorOrder { order: usize },
}

/// A nonsingular curve `y² = x³ + ax + b` over a prime field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimeCurve(Curve<PrimeField, u64>);

/// A validated point on a prime-field curve, including its identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimePoint {
    curve: PrimeCurve,
    affine: Option<Affine<u64>>,
}

/// A nonsingular curve `y² = x³ + ax + b` over a finite extension field.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtensionCurve(Curve<FiniteExtField, ExtFieldElem>);

/// A validated point on an extension-field curve, including its identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExtensionPoint {
    curve: ExtensionCurve,
    affine: Option<Affine<ExtFieldElem>>,
}

impl PrimeCurve {
    /// Constructs a curve, reducing the coefficients modulo the field characteristic.
    ///
    /// # Errors
    /// Rejects characteristic two or three and a vanishing discriminant.
    pub fn new(field: PrimeField, a: u64, b: u64) -> Result<Self, EccError> {
        Curve::new_prime(field, a, b).map(Self)
    }

    /// Returns the field of definition.
    pub fn field(&self) -> PrimeField {
        *self.0.field()
    }

    /// Returns the canonical coefficients `(a, b)`.
    pub fn coefficients(&self) -> (u64, u64) {
        let (a, b) = self.0.coefficients();
        (*a, *b)
    }

    /// Constructs the point at infinity.
    pub fn identity(&self) -> PrimePoint {
        self.wrap(None)
    }

    /// Reduces the affine coordinates modulo the characteristic and validates them.
    ///
    /// # Errors
    /// Returns [`EccError::PointNotOnCurve`] if the equation does not hold.
    pub fn point(&self, x: u64, y: u64) -> Result<PrimePoint, EccError> {
        self.0.prime_affine(x, y).map(|p| self.wrap(Some(p)))
    }

    /// Returns the sum, or an error if either point is from a different curve.
    pub fn add(&self, p: &PrimePoint, q: &PrimePoint) -> Result<PrimePoint, EccError> {
        Ok(self.wrap(self.0.add(self.require(p)?, self.require(q)?)))
    }

    /// Returns twice the point, or an error if it is from a different curve.
    pub fn double(&self, p: &PrimePoint) -> Result<PrimePoint, EccError> {
        self.add(p, p)
    }

    /// Returns the group inverse, or an error if the point is from a different curve.
    pub fn negate(&self, p: &PrimePoint) -> Result<PrimePoint, EccError> {
        Ok(self.wrap(self.0.negate(self.require(p)?)))
    }

    /// Multiplies a point from this curve by a nonnegative integer.
    ///
    /// # Errors
    /// Rejects different curves and scalars above [`MAX_SCALAR_BITS`].
    pub fn scalar_mul(&self, p: &PrimePoint, scalar: &BigUint) -> Result<PrimePoint, EccError> {
        let point = self.require(p)?;
        require_scalar_bits(scalar)?;
        Ok(self.wrap(self.0.scalar_mul(point, scalar)))
    }

    /// Computes the exact point order by at most `bound` successive additions.
    ///
    /// # Errors
    /// Rejects a point from a different curve or returns [`EccError::PointOrderLimit`]
    /// if no positive multiple through `bound` is the identity.
    pub fn point_order(&self, p: &PrimePoint, bound: NonZeroU64) -> Result<u64, EccError> {
        self.0.point_order(self.require(p)?, bound)
    }

    /// Base-changes this curve to an extension of the same characteristic.
    pub fn extend(&self, field: FiniteExtField) -> Result<ExtensionCurve, EccError> {
        self.0.base_change(field).map(ExtensionCurve)
    }

    /// Computes the Weil pairing of two points killed by `order`.
    ///
    /// Uses the convention `(-1)^m f_P(Q)/f_Q(P)` with `f_P` and `f_Q` monic at
    /// infinity. Equal or identity arguments pair to one.
    ///
    /// # Errors
    /// Rejects different curves, orders below two or divisible by the characteristic,
    /// and points not killed by the order.
    pub fn weil_pairing(
        &self,
        p: &PrimePoint,
        q: &PrimePoint,
        order: u64,
    ) -> Result<u64, EccError> {
        self.0
            .weil_pairing(self.require(p)?, self.require(q)?, order)
    }

    /// Computes the reduced Tate pairing of `p` and the class of `q` modulo `order`.
    ///
    /// # Errors
    /// Rejects different curves, invalid orders, orders not dividing the field
    /// cardinality minus one, and a first point not killed by the order.
    pub fn tate_pairing(
        &self,
        p: &PrimePoint,
        q: &PrimePoint,
        order: u64,
    ) -> Result<u64, EccError> {
        self.0
            .tate_pairing(self.require(p)?, self.require(q)?, order)
    }

    /// Constructs the Vélu isogeny for an explicitly supplied finite subgroup.
    pub fn velu_isogeny(&self, kernel: &[PrimePoint]) -> Result<VeluIsogeny, EccError> {
        velu_isogeny(self, kernel)
    }

    /// Computes the standard `ψ_index` with `ψ_0 = 0`, `ψ_1 = 1`, `ψ_2 = 2y`.
    ///
    /// Reduces `y²` by the curve equation so the output is univariate, apart
    /// from a `2y` factor for positive even indices.
    ///
    /// # Errors
    /// Rejects indices above [`MAX_DIVISION_POLYNOMIAL_INDEX`].
    pub fn division_polynomial(&self, index: usize) -> Result<DivisionPolynomial, EccError> {
        let (a, b) = self.coefficients();
        division::division_polynomial(self.field(), a, b, index)
    }

    fn add_same_curve(&self, p: &PrimePoint, q: &PrimePoint) -> PrimePoint {
        self.wrap(self.0.add(p.affine.as_ref(), q.affine.as_ref()))
    }

    fn require<'p>(&self, point: &'p PrimePoint) -> Result<Option<&'p Affine<u64>>, EccError> {
        if *self != point.curve {
            return Err(EccError::DifferentCurves);
        }
        Ok(point.affine.as_ref())
    }

    fn wrap(&self, affine: Option<Affine<u64>>) -> PrimePoint {
        PrimePoint {
            curve: *self,
            affine,
        }
    }
}

impl PrimePoint {
    /// Returns the curve of definition.
    pub fn curve(&self) -> PrimeCurve {
        self.curve
    }

    /// Returns canonical `(x, y)` coordinates, or `None` for the identity.
    pub fn coordinates(&self) -> Option<(u64, u64)> {
        self.affine.as_ref().map(|p| (*p.x(), *p.y()))
    }

    /// Tests whether the point is the identity.
    pub fn is_identity(&self) -> bool {
        self.affine.is_none()
    }
}

impl ExtensionCurve {
    /// Constructs a curve over the specified field with coefficients in that field.
    ///
    /// # Errors
    /// Rejects a mismatched field, characteristic two or three, or a vanishing discriminant.
    pub fn new(field: FiniteExtField, a: ExtFieldElem, b: ExtFieldElem) -> Result<Self, EccError> {
        Curve::new_extension(field, a, b).map(Self)
    }

    /// Returns the field of definition.
    pub fn field(&self) -> &FiniteExtField {
        self.0.field()
    }

    /// Returns the coefficients `(a, b)`.
    pub fn coefficients(&self) -> (&ExtFieldElem, &ExtFieldElem) {
        self.0.coefficients()
    }

    /// Constructs the point at infinity.
    pub fn identity(&self) -> ExtensionPoint {
        self.wrap(None)
    }

    /// Constructs a point from validated affine coordinates in this field.
    ///
    /// # Errors
    /// Rejects a mismatched field or coordinates that do not satisfy the curve equation.
    pub fn point(&self, x: ExtFieldElem, y: ExtFieldElem) -> Result<ExtensionPoint, EccError> {
        self.0.extension_affine(x, y).map(|p| self.wrap(Some(p)))
    }

    /// Embeds a point from a prime curve whose base change is this curve.
    pub fn embed_prime(&self, p: &PrimePoint) -> Result<ExtensionPoint, EccError> {
        self.0
            .embed_prime(&p.curve.0, p.affine.as_ref())
            .map(|p| self.wrap(p))
    }

    /// Returns the sum, or an error if either point is from a different curve.
    pub fn add(&self, p: &ExtensionPoint, q: &ExtensionPoint) -> Result<ExtensionPoint, EccError> {
        Ok(self.wrap(self.0.add(self.require(p)?, self.require(q)?)))
    }

    /// Returns twice the point, or an error if it is from a different curve.
    pub fn double(&self, p: &ExtensionPoint) -> Result<ExtensionPoint, EccError> {
        self.add(p, p)
    }

    /// Returns the group inverse, or an error if the point is from a different curve.
    pub fn negate(&self, p: &ExtensionPoint) -> Result<ExtensionPoint, EccError> {
        Ok(self.wrap(self.0.negate(self.require(p)?)))
    }

    /// Multiplies a point from this curve by a nonnegative integer.
    ///
    /// # Errors
    /// Rejects different curves and scalars above [`MAX_SCALAR_BITS`].
    pub fn scalar_mul(
        &self,
        p: &ExtensionPoint,
        scalar: &BigUint,
    ) -> Result<ExtensionPoint, EccError> {
        let point = self.require(p)?;
        require_scalar_bits(scalar)?;
        Ok(self.wrap(self.0.scalar_mul(point, scalar)))
    }

    /// Computes the exact point order by at most `bound` successive additions.
    ///
    /// # Errors
    /// Rejects a point from a different curve or returns [`EccError::PointOrderLimit`]
    /// if no positive multiple through `bound` is the identity.
    pub fn point_order(&self, p: &ExtensionPoint, bound: NonZeroU64) -> Result<u64, EccError> {
        self.0.point_order(self.require(p)?, bound)
    }

    /// Computes the Weil pairing of two points killed by `order`.
    ///
    /// Uses the convention and validation of [`PrimeCurve::weil_pairing`].
    pub fn weil_pairing(
        &self,
        p: &ExtensionPoint,
        q: &ExtensionPoint,
        order: u64,
    ) -> Result<ExtFieldElem, EccError> {
        self.0
            .weil_pairing(self.require(p)?, self.require(q)?, order)
    }

    /// Computes the reduced Tate pairing of `p` and the class of `q` modulo `order`.
    ///
    /// Uses the validation of [`PrimeCurve::tate_pairing`] with the extension cardinality.
    pub fn tate_pairing(
        &self,
        p: &ExtensionPoint,
        q: &ExtensionPoint,
        order: u64,
    ) -> Result<ExtFieldElem, EccError> {
        self.0
            .tate_pairing(self.require(p)?, self.require(q)?, order)
    }

    fn require<'p>(
        &self,
        point: &'p ExtensionPoint,
    ) -> Result<Option<&'p Affine<ExtFieldElem>>, EccError> {
        if self != &point.curve {
            return Err(EccError::DifferentCurves);
        }
        Ok(point.affine.as_ref())
    }

    fn wrap(&self, affine: Option<Affine<ExtFieldElem>>) -> ExtensionPoint {
        ExtensionPoint {
            curve: self.clone(),
            affine,
        }
    }
}

impl ExtensionPoint {
    /// Returns the curve of definition.
    pub fn curve(&self) -> &ExtensionCurve {
        &self.curve
    }

    /// Returns `(x, y)` coordinates, or `None` for the identity.
    pub fn coordinates(&self) -> Option<(&ExtFieldElem, &ExtFieldElem)> {
        self.affine.as_ref().map(|p| (p.x(), p.y()))
    }

    /// Tests whether the point is the identity.
    pub fn is_identity(&self) -> bool {
        self.affine.is_none()
    }
}

fn require_scalar_bits(scalar: &BigUint) -> Result<(), EccError> {
    let bits = scalar.bits();
    if bits > MAX_SCALAR_BITS {
        return Err(EccError::ScalarBitLimit {
            bits,
            max: MAX_SCALAR_BITS,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
