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
mod tests {
    use super::*;

    #[test]
    fn exhaustive_small_prime_group_law_and_scalar_multiplication() {
        let curve = prime_curve(5, 4, 0);
        let points = rational_points(&curve);
        let identity = curve.identity();
        assert_eq!(points.len(), 8);
        for p in &points {
            assert_eq!(curve.add(p, &identity).unwrap(), *p);
            assert!(
                curve
                    .add(p, &curve.negate(p).unwrap())
                    .unwrap()
                    .is_identity()
            );
            assert_eq!(curve.double(p).unwrap(), curve.add(p, p).unwrap());
            let mut multiple = identity;
            for n in 0u64..=16 {
                assert_eq!(curve.scalar_mul(p, &n.into()).unwrap(), multiple);
                multiple = curve.add(&multiple, p).unwrap();
            }
            for q in &points {
                let sum = curve.add(p, q).unwrap();
                assert_eq!(curve.add(q, p).unwrap(), sum);
                for r in &points {
                    assert_eq!(
                        curve.add(&sum, r).unwrap(),
                        curve.add(p, &curve.add(q, r).unwrap()).unwrap()
                    );
                }
            }
        }
        let q = curve.point(2, 1).unwrap();
        assert_eq!(curve.point_order(&q, bound(4)), Ok(4));
        assert_eq!(
            curve.point_order(&q, bound(3)),
            Err(EccError::PointOrderLimit { bound: bound(3) })
        );
        assert_eq!(curve.point_order(&identity, bound(1)), Ok(1));
        let huge = (BigUint::from(1u8) << 80usize) + 1u8;
        assert_eq!(curve.scalar_mul(&q, &huge), Ok(q));
    }

    #[test]
    fn curve_inputs_validate_fields_equations_and_bit_limits() {
        assert!(matches!(
            PrimeCurve::new(PrimeField::new(3).unwrap(), 1, 1),
            Err(EccError::UnsupportedCharacteristic { characteristic: 3 })
        ));
        let curve = prime_curve(5, 4, 0);
        assert_eq!(
            PrimeCurve::new(curve.field(), 0, 0),
            Err(EccError::SingularCurve)
        );
        assert_eq!(curve.point(0, 1), Err(EccError::PointNotOnCurve));
        assert_eq!(curve.point(7, 6), curve.point(2, 1));
        assert_eq!(
            curve.add(&curve.identity(), &prime_curve(5, 0, 1).identity()),
            Err(EccError::DifferentCurves)
        );
        let scalar = BigUint::from(1u8) << MAX_SCALAR_BITS;
        let error = EccError::ScalarBitLimit {
            bits: MAX_SCALAR_BITS + 1,
            max: MAX_SCALAR_BITS,
        };
        assert_eq!(
            curve.scalar_mul(&curve.identity(), &scalar),
            Err(error.clone())
        );
        let field = FiniteExtField::new(5, &[3, 0, 1]).unwrap();
        let extension = curve.extend(field.clone()).unwrap();
        let foreign = FiniteExtField::new(5, &[2, 0, 1]).unwrap();
        assert_eq!(
            extension.point(foreign.zero(), field.zero()),
            Err(EccError::DifferentFields)
        );
        assert_eq!(
            extension.scalar_mul(&extension.identity(), &scalar),
            Err(error)
        );
        assert_eq!(
            extension.embed_prime(&prime_curve(5, 0, 1).identity()),
            Err(EccError::DifferentCurves)
        );
        assert_eq!(
            extension.embed_prime(&prime_curve(7, 0, 1).identity()),
            Err(EccError::DifferentFields)
        );
        assert_eq!(
            ExtensionCurve::new(field.clone(), field.zero(), field.zero()),
            Err(EccError::SingularCurve)
        );
        let nonconstant_b = field.element(&[0, 1]).unwrap();
        let native =
            ExtensionCurve::new(field.clone(), field.zero(), nonconstant_b.clone()).unwrap();
        assert_eq!(native.coefficients(), (&field.zero(), &nonconstant_b));
    }

    #[test]
    fn division_polynomials_vanish_exactly_at_finite_torsion() {
        for curve in [
            prime_curve(5, 0, 1),
            prime_curve(5, 4, 0),
            prime_curve(13, 2, 2),
        ] {
            let points = rational_points(&curve);
            for n in 0..=MAX_DIVISION_POLYNOMIAL_INDEX {
                let psi = curve.division_polynomial(n).unwrap();
                assert_eq!(psi.has_two_y_factor(), n != 0 && n.is_multiple_of(2));
                for p in &points[1..] {
                    let (x, y) = p.coordinates().unwrap();
                    let field = curve.field();
                    let value = psi
                        .x_polynomial()
                        .coefficients()
                        .iter()
                        .rev()
                        .fold(0, |v, &c| field.add(field.multiply(v, x), c));
                    let vanishes = value == 0 || (psi.has_two_y_factor() && y == 0);
                    let multiple = curve.scalar_mul(p, &n.into()).unwrap();
                    assert_eq!(vanishes, multiple.is_identity(), "{curve:?} {n} {p:?}");
                }
            }
        }
        let curve = prime_curve(29, 2, 3);
        assert_eq!(
            curve
                .division_polynomial(21)
                .unwrap()
                .x_polynomial()
                .degree(),
            Some(220)
        );
        assert_eq!(
            curve
                .division_polynomial(22)
                .unwrap()
                .x_polynomial()
                .degree(),
            Some(240)
        );
        let index = MAX_DIVISION_POLYNOMIAL_INDEX + 1;
        assert_eq!(
            curve.division_polynomial(index),
            Err(EccError::DivisionIndexLimit {
                index,
                max: MAX_DIVISION_POLYNOMIAL_INDEX
            })
        );
    }

    #[test]
    fn weil_pairing_is_nondegenerate_and_bilinear_on_full_prime_torsion() {
        let three = prime_curve(7, 0, 2);
        let p3 = three.point(0, 3).unwrap();
        let q3 = three.point(3, 1).unwrap();
        // Both are flexes: f_P(Q) = 2 and f_Q(P) = 3 in F_7.
        assert_eq!(three.weil_pairing(&p3, &q3, 3), Ok(4));
        check_prime_weil_bilinearity(&three, &p3, &q3, 3);
        let two = prime_curve(5, 4, 0);
        assert_eq!(
            two.weil_pairing(&two.point(0, 0).unwrap(), &two.point(1, 0).unwrap(), 2),
            Ok(4)
        );
        let four = prime_curve(17, 1, 0);
        let p4 = four.point(1, 6).unwrap();
        let q4 = four.point(3, 8).unwrap();
        check_prime_weil_bilinearity(&four, &p4, &q4, 4);
    }

    #[test]
    fn reduced_tate_pairing_is_bilinear_and_handles_divisor_intersections() {
        let curve = prime_curve(7, 0, 2);
        let p = curve.point(0, 3).unwrap();
        let q = curve.point(3, 1).unwrap();
        assert_eq!(curve.tate_pairing(&p, &q, 3), Ok(4));
        assert_eq!(curve.tate_pairing(&p, &p, 3), Ok(1));
        let points = rational_points(&curve);
        for x in &points {
            for y in &points {
                let sum = curve.add(x, y).unwrap();
                let f = curve.field();
                assert_eq!(
                    curve.tate_pairing(&p, &sum, 3).unwrap(),
                    f.multiply(
                        curve.tate_pairing(&p, x, 3).unwrap(),
                        curve.tate_pairing(&p, y, 3).unwrap()
                    )
                );
                assert_eq!(
                    curve.tate_pairing(&sum, &q, 3).unwrap(),
                    f.multiply(
                        curve.tate_pairing(x, &q, 3).unwrap(),
                        curve.tate_pairing(y, &q, 3).unwrap()
                    )
                );
            }
        }
        let two = prime_curve(5, 4, 0);
        let t = two.point(1, 0).unwrap();
        // x − 1 has leading coefficient (3·1² − 1)^−1 in the local parameter y.
        assert_eq!(two.tate_pairing(&t, &t, 2), Ok(4));
        assert_eq!(two.tate_pairing(&t, &two.point(2, 1).unwrap(), 2), Ok(1));
    }

    #[test]
    fn extension_miller_pairings_match_an_exact_quadratic_fixture() {
        let prime = prime_curve(5, 0, 1);
        let base_point = prime.point(0, 1).unwrap();
        assert_eq!(
            prime.tate_pairing(&base_point, &base_point, 3),
            Err(EccError::MissingRootsOfUnity { order: 3 })
        );
        let field = FiniteExtField::new(5, &[3, 0, 1]).unwrap();
        let curve = prime.extend(field.clone()).unwrap();
        let p = curve.embed_prime(&base_point).unwrap();
        let q = curve
            .point(field.one(), field.element(&[0, 1]).unwrap())
            .unwrap();
        // For t² = 2, f_P(Q) = 1 − t and f_Q(P) = −1 − t.
        let zeta = field.element(&[2, 2]).unwrap();
        assert_eq!(zeta.pow(&3u64.into()).unwrap(), field.one());
        assert_eq!(curve.weil_pairing(&p, &q, 3).unwrap(), zeta);
        assert_eq!(curve.tate_pairing(&p, &q, 3).unwrap(), zeta);
        assert_eq!(
            curve.weil_pairing(&q, &p, 3).unwrap(),
            zeta.inverse().unwrap()
        );
        assert_eq!(curve.weil_pairing(&p, &p, 3).unwrap(), field.one());
        let sum = curve.add(&p, &q).unwrap();
        let double = curve.double(&q).unwrap();
        assert_eq!(curve.point_order(&sum, bound(3)), Ok(3));
        assert_eq!(curve.negate(&q).unwrap(), double);
        assert_eq!(
            curve
                .embed_prime(&prime.double(&base_point).unwrap())
                .unwrap(),
            curve.double(&p).unwrap()
        );
        assert_eq!(
            curve.weil_pairing(&sum, &double, 3).unwrap(),
            zeta.mul(&zeta).unwrap()
        );
        assert_eq!(
            curve.tate_pairing(&p, &double, 3).unwrap(),
            zeta.mul(&zeta).unwrap()
        );
    }

    #[test]
    fn quadratic_base_change_pairs_the_independent_two_torsion_points() {
        let prime = prime_curve(7, 1, 0);
        let field = FiniteExtField::new(7, &[1, 0, 1]).unwrap();
        let curve = prime.extend(field.clone()).unwrap();
        let p = curve.embed_prime(&prime.point(0, 0).unwrap()).unwrap();
        let q = curve
            .point(field.element(&[0, 1]).unwrap(), field.zero())
            .unwrap();
        assert_eq!(curve.weil_pairing(&p, &q, 2).unwrap(), field.constant(6));
    }

    #[test]
    fn pairing_orders_and_torsion_are_validated_even_for_identity_arguments() {
        let curve = prime_curve(5, 4, 0);
        let p = curve.point(2, 1).unwrap();
        let zero = curve.identity();
        assert_eq!(
            curve.weil_pairing(&zero, &p, 2),
            Err(EccError::PointNotInTorsion { order: 2 })
        );
        assert_eq!(
            curve.weil_pairing(&p, &p, 2),
            Err(EccError::PointNotInTorsion { order: 2 })
        );
        assert_eq!(
            curve.tate_pairing(&p, &zero, 2),
            Err(EccError::PointNotInTorsion { order: 2 })
        );
        for order in [0, 1, 5, 10] {
            let err = EccError::InvalidPairingOrder {
                order,
                characteristic: 5,
            };
            assert_eq!(curve.weil_pairing(&zero, &zero, order), Err(err.clone()));
            assert_eq!(curve.tate_pairing(&zero, &zero, order), Err(err));
        }
    }

    #[test]
    fn velu_degree_three_and_five_match_known_quotients_and_preserve_addition() {
        let facts = [
            (prime_curve(13, 2, 2), 3, (12, 5), (4, 9), (2, 1), (2, 5)),
            (prime_curve(19, 1, 14), 5, (11, 8), (12, 7), (1, 4), (8, 11)),
        ];
        for (source, order, (gx, gy), target, (px, py), image) in facts {
            let generator = source.point(gx, gy).unwrap();
            let isogeny = VeluIsogeny::from_generator(&generator, order).unwrap();
            assert_eq!(isogeny.degree(), order);
            assert_eq!(isogeny.source(), source);
            assert_eq!(isogeny.target().coefficients(), target);
            assert_eq!(
                isogeny
                    .evaluate(&source.point(px, py).unwrap())
                    .unwrap()
                    .coordinates(),
                Some(image)
            );
            let mut kernel = isogeny.kernel().to_vec();
            kernel.reverse();
            let explicit = velu_isogeny(&source, &kernel).unwrap();
            assert_eq!(explicit.target(), isogeny.target());
            assert_eq!(explicit.kernel(), isogeny.kernel());
            check_isogeny(&isogeny);
        }
    }

    #[test]
    fn velu_certifies_explicit_noncyclic_kernels_and_rejects_non_subgroups() {
        let curve = prime_curve(5, 4, 0);
        let zero = curve.identity();
        let p = curve.point(0, 0).unwrap();
        let q = curve.point(1, 0).unwrap();
        let r = curve.point(4, 0).unwrap();
        let isogeny = curve.velu_isogeny(&[p, zero, q, r]).unwrap();
        assert_eq!(isogeny.degree(), 4);
        check_isogeny(&isogeny);
        assert_eq!(
            curve.velu_isogeny(&[p]).unwrap_err(),
            EccError::KernelNotSubgroup
        );
        assert_eq!(
            velu_isogeny(&curve, &[zero, p, q]).unwrap_err(),
            EccError::KernelNotSubgroup
        );
        assert_eq!(
            velu_isogeny(&curve, &[zero, p, p]).unwrap_err(),
            EccError::DuplicateKernelPoint
        );
        assert_eq!(
            VeluIsogeny::from_generator(&p, 4).unwrap_err(),
            EccError::WrongKernelGeneratorOrder { order: 4 }
        );
        assert_eq!(
            VeluIsogeny::from_generator(&p, 1).unwrap_err(),
            EccError::WrongKernelGeneratorOrder { order: 1 }
        );
        assert_eq!(
            velu_isogeny(&curve, &[]).unwrap_err(),
            EccError::InvalidKernelOrder {
                order: 0,
                max: MAX_VELU_KERNEL_ORDER
            }
        );
        assert_eq!(
            isogeny.evaluate(&prime_curve(5, 0, 1).identity()),
            Err(EccError::DifferentCurves)
        );
        assert_eq!(
            velu_isogeny(&curve, &[zero, prime_curve(5, 0, 1).identity()]).unwrap_err(),
            EccError::DifferentCurves,
        );
        let identity_map = velu_isogeny(&curve, &[zero]).unwrap();
        assert_eq!(identity_map.target(), curve);
        assert_eq!(identity_map.evaluate(&p), Ok(p));
    }

    fn prime_curve(p: u64, a: u64, b: u64) -> PrimeCurve {
        PrimeCurve::new(PrimeField::new(p).unwrap(), a, b).unwrap()
    }

    fn bound(n: u64) -> NonZeroU64 {
        NonZeroU64::new(n).unwrap()
    }

    fn rational_points(curve: &PrimeCurve) -> Vec<PrimePoint> {
        let p = curve.field().characteristic();
        let mut points = vec![curve.identity()];
        for x in 0..p {
            for y in 0..p {
                if let Ok(point) = curve.point(x, y) {
                    points.push(point);
                }
            }
        }
        points
    }

    fn check_prime_weil_bilinearity(
        curve: &PrimeCurve,
        p: &PrimePoint,
        q: &PrimePoint,
        order: u64,
    ) {
        let f = curve.field();
        let w = curve.weil_pairing(p, q, order).unwrap();
        assert_eq!(f.pow(w, order), 1);
        for i in 1..order {
            assert_ne!(f.pow(w, i), 1);
        }
        let mut combos = Vec::new();
        for a in 0..order {
            for b in 0..order {
                let ap = curve.scalar_mul(p, &a.into()).unwrap();
                let bq = curve.scalar_mul(q, &b.into()).unwrap();
                combos.push((a, b, curve.add(&ap, &bq).unwrap()));
            }
        }
        for (a, b, x) in &combos {
            for (c, d, y) in &combos {
                let determinant = (a * d + order * order - b * c) % order;
                assert_eq!(
                    curve.weil_pairing(x, y, order).unwrap(),
                    f.pow(w, determinant),
                    "{x:?}, {y:?}"
                );
            }
        }
    }

    fn check_isogeny(isogeny: &VeluIsogeny) {
        let source = isogeny.source();
        let target = isogeny.target();
        let points = rational_points(&source);
        let images: Vec<_> = points
            .iter()
            .map(|p| isogeny.evaluate(p).unwrap())
            .collect();
        for (p, image_p) in points.iter().zip(&images) {
            assert_eq!(image_p.is_identity(), isogeny.kernel().contains(p));
            for (q, image_q) in points.iter().zip(&images) {
                let sum = source.add(p, q).unwrap();
                assert_eq!(
                    isogeny.evaluate(&sum).unwrap(),
                    target.add(image_p, image_q).unwrap()
                );
            }
        }
    }
}
