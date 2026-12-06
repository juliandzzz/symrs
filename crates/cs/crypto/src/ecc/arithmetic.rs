//! Shared validated affine arithmetic for the prime and extension curve APIs.

use std::num::NonZeroU64;

use num_bigint::BigUint;
use num_traits::Zero;
use symrs_algebra::modular::finite_field::PrimeField;

use crate::ext_field::{MAX_EXTENSION_DEGREE, MAX_EXTENSION_EXPONENT_BITS};

use super::{EccError, ExtFieldElem, FiniteExtField};

const _: () =
    assert!(MAX_EXTENSION_DEGREE as u64 * u64::BITS as u64 <= MAX_EXTENSION_EXPONENT_BITS);

pub(super) trait Arithmetic {
    type Elem: Clone + Eq;

    fn characteristic(&self) -> u64;
    fn cardinality(&self) -> BigUint;
    fn constant(&self, n: u64) -> Self::Elem;
    fn is_zero(&self, a: &Self::Elem) -> bool;
    fn add(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
    fn sub(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
    fn mul(&self, a: &Self::Elem, b: &Self::Elem) -> Self::Elem;
    fn neg(&self, a: &Self::Elem) -> Self::Elem;
    fn inverse_nonzero(&self, a: &Self::Elem) -> Self::Elem;

    fn square(&self, a: &Self::Elem) -> Self::Elem {
        self.mul(a, a)
    }

    fn scale(&self, a: &Self::Elem, n: u64) -> Self::Elem {
        self.mul(a, &self.constant(n))
    }

    fn pow_reduced_exponent(&self, base: &Self::Elem, exponent: &BigUint) -> Self::Elem;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Curve<F, E> {
    field: F,
    a: E,
    b: E,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Affine<E> {
    x: E,
    y: E,
}

struct Sum<E> {
    point: Option<Affine<E>>,
    line: Chord<E>,
}

enum Chord<E> {
    Constant,
    Vertical,
    Sloped(E),
}

impl<F: Arithmetic> Curve<F, F::Elem> {
    fn new(field: F, a: F::Elem, b: F::Elem) -> Result<Self, EccError> {
        let characteristic = field.characteristic();
        if characteristic <= 3 {
            return Err(EccError::UnsupportedCharacteristic { characteristic });
        }
        let four_a_cubed = field.scale(&field.mul(&field.square(&a), &a), 4);
        let twenty_seven_b_squared = field.scale(&field.square(&b), 27);
        if field.is_zero(&field.add(&four_a_cubed, &twenty_seven_b_squared)) {
            return Err(EccError::SingularCurve);
        }
        Ok(Self { field, a, b })
    }

    pub(super) fn field(&self) -> &F {
        &self.field
    }

    pub(super) fn coefficients(&self) -> (&F::Elem, &F::Elem) {
        (&self.a, &self.b)
    }

    fn affine(&self, x: F::Elem, y: F::Elem) -> Result<Affine<F::Elem>, EccError> {
        let f = &self.field;
        let rhs = f.add(&f.mul(&x, &f.add(&f.square(&x), &self.a)), &self.b);
        if f.square(&y) != rhs {
            return Err(EccError::PointNotOnCurve);
        }
        Ok(Affine::new(x, y))
    }

    pub(super) fn add(
        &self,
        p: Option<&Affine<F::Elem>>,
        q: Option<&Affine<F::Elem>>,
    ) -> Option<Affine<F::Elem>> {
        self.sum_step(p, q).point
    }

    pub(super) fn negate(&self, point: Option<&Affine<F::Elem>>) -> Option<Affine<F::Elem>> {
        point.map(|p| Affine::new(p.x.clone(), self.field.neg(&p.y)))
    }

    pub(super) fn scalar_mul(
        &self,
        point: Option<&Affine<F::Elem>>,
        scalar: &BigUint,
    ) -> Option<Affine<F::Elem>> {
        let mut result = None;
        for bit in (0..scalar.bits()).rev() {
            result = self.add(result.as_ref(), result.as_ref());
            if scalar.bit(bit) {
                result = self.add(result.as_ref(), point);
            }
        }
        result
    }

    pub(super) fn point_order(
        &self,
        point: Option<&Affine<F::Elem>>,
        bound: NonZeroU64,
    ) -> Result<u64, EccError> {
        let mut multiple = None;
        for order in 1..=bound.get() {
            multiple = self.add(multiple.as_ref(), point);
            if multiple.is_none() {
                return Ok(order);
            }
        }
        Err(EccError::PointOrderLimit { bound })
    }

    fn sum_step(&self, p: Option<&Affine<F::Elem>>, q: Option<&Affine<F::Elem>>) -> Sum<F::Elem> {
        let (Some(p), Some(q)) = (p, q) else {
            return Sum {
                point: p.or(q).cloned(),
                line: Chord::Constant,
            };
        };
        let f = &self.field;
        let slope = if p.x == q.x {
            if p.y != q.y || f.is_zero(&p.y) {
                return Sum {
                    point: None,
                    line: Chord::Vertical,
                };
            }
            self.tangent_slope(p)
        } else {
            f.mul(&f.sub(&q.y, &p.y), &f.inverse_nonzero(&f.sub(&q.x, &p.x)))
        };
        let x = f.sub(&f.sub(&f.square(&slope), &p.x), &q.x);
        let y = f.sub(&f.mul(&slope, &f.sub(&p.x, &x)), &p.y);
        Sum {
            point: Some(Affine::new(x, y)),
            line: Chord::Sloped(slope),
        }
    }

    fn rhs_derivative(&self, x: &F::Elem) -> F::Elem {
        self.field
            .add(&self.field.scale(&self.field.square(x), 3), &self.a)
    }

    fn tangent_slope(&self, at: &Affine<F::Elem>) -> F::Elem {
        let f = &self.field;
        f.mul(
            &self.rhs_derivative(&at.x),
            &f.inverse_nonzero(&f.scale(&at.y, 2)),
        )
    }
}

impl Curve<PrimeField, u64> {
    pub(super) fn new_prime(field: PrimeField, a: u64, b: u64) -> Result<Self, EccError> {
        Self::new(field, field.normalize(a), field.normalize(b))
    }

    pub(super) fn prime_affine(&self, x: u64, y: u64) -> Result<Affine<u64>, EccError> {
        self.affine(self.field.normalize(x), self.field.normalize(y))
    }

    pub(super) fn base_change(
        &self,
        field: FiniteExtField,
    ) -> Result<Curve<FiniteExtField, ExtFieldElem>, EccError> {
        if field.characteristic() != self.field.characteristic() {
            return Err(EccError::DifferentFields);
        }
        let (a, b) = (field.constant(self.a), field.constant(self.b));
        Ok(Curve::new(field, a, b).expect("base change preserves nonsingularity"))
    }
}

impl Curve<FiniteExtField, ExtFieldElem> {
    pub(super) fn new_extension(
        field: FiniteExtField,
        a: ExtFieldElem,
        b: ExtFieldElem,
    ) -> Result<Self, EccError> {
        if !field.contains(&a) || !field.contains(&b) {
            return Err(EccError::DifferentFields);
        }
        Self::new(field, a, b)
    }

    pub(super) fn extension_affine(
        &self,
        x: ExtFieldElem,
        y: ExtFieldElem,
    ) -> Result<Affine<ExtFieldElem>, EccError> {
        if !self.field.contains(&x) || !self.field.contains(&y) {
            return Err(EccError::DifferentFields);
        }
        self.affine(x, y)
    }

    pub(super) fn embed_prime(
        &self,
        source: &Curve<PrimeField, u64>,
        point: Option<&Affine<u64>>,
    ) -> Result<Option<Affine<ExtFieldElem>>, EccError> {
        let f = &self.field;
        if source.field.characteristic() != f.characteristic() {
            return Err(EccError::DifferentFields);
        }
        if self.a != f.constant(source.a) || self.b != f.constant(source.b) {
            return Err(EccError::DifferentCurves);
        }
        Ok(point.map(|p| Affine::new(f.constant(p.x), f.constant(p.y))))
    }
}

impl<E> Affine<E> {
    pub(super) fn new(x: E, y: E) -> Self {
        Self { x, y }
    }

    pub(super) fn x(&self) -> &E {
        &self.x
    }

    pub(super) fn y(&self) -> &E {
        &self.y
    }
}

impl Arithmetic for PrimeField {
    type Elem = u64;

    fn characteristic(&self) -> u64 {
        PrimeField::characteristic(*self)
    }

    fn cardinality(&self) -> BigUint {
        self.characteristic().into()
    }

    fn constant(&self, n: u64) -> u64 {
        self.normalize(n)
    }

    fn is_zero(&self, a: &u64) -> bool {
        *a == 0
    }

    fn add(&self, a: &u64, b: &u64) -> u64 {
        PrimeField::add(*self, *a, *b)
    }

    fn sub(&self, a: &u64, b: &u64) -> u64 {
        self.subtract(*a, *b)
    }

    fn mul(&self, a: &u64, b: &u64) -> u64 {
        self.multiply(*a, *b)
    }

    fn neg(&self, a: &u64) -> u64 {
        self.negate(*a)
    }

    fn pow_reduced_exponent(&self, base: &u64, exponent: &BigUint) -> u64 {
        let exponent = u64::try_from(exponent).expect("reduced Tate exponent is below the prime");
        self.pow(*base, exponent)
    }

    fn inverse_nonzero(&self, a: &u64) -> u64 {
        self.inverse(*a)
            .expect("elliptic-curve denominator is nonzero")
    }
}

impl Arithmetic for FiniteExtField {
    type Elem = ExtFieldElem;

    fn characteristic(&self) -> u64 {
        self.characteristic()
    }

    fn cardinality(&self) -> BigUint {
        self.cardinality()
    }

    fn constant(&self, n: u64) -> ExtFieldElem {
        self.constant(n)
    }

    fn is_zero(&self, a: &ExtFieldElem) -> bool {
        a.is_zero()
    }

    fn add(&self, a: &ExtFieldElem, b: &ExtFieldElem) -> ExtFieldElem {
        a.add(b)
            .expect("validated points use the same extension field")
    }

    fn sub(&self, a: &ExtFieldElem, b: &ExtFieldElem) -> ExtFieldElem {
        a.sub(b)
            .expect("validated points use the same extension field")
    }

    fn mul(&self, a: &ExtFieldElem, b: &ExtFieldElem) -> ExtFieldElem {
        a.mul(b)
            .expect("validated points use the same extension field")
    }

    fn neg(&self, a: &ExtFieldElem) -> ExtFieldElem {
        a.neg()
    }

    fn pow_reduced_exponent(&self, base: &ExtFieldElem, exponent: &BigUint) -> ExtFieldElem {
        base.pow(exponent)
            .expect("reduced Tate exponent fits the extension bit bound")
    }

    fn inverse_nonzero(&self, a: &ExtFieldElem) -> ExtFieldElem {
        a.inverse().expect("elliptic-curve denominator is nonzero")
    }
}

impl<F: Arithmetic> Curve<F, F::Elem> {
    pub(super) fn weil_pairing(
        &self,
        p: Option<&Affine<F::Elem>>,
        q: Option<&Affine<F::Elem>>,
        order: u64,
    ) -> Result<F::Elem, EccError> {
        let f = &self.field;
        self.require_pairing_order(order)?;
        match (p, q) {
            (Some(p), Some(q)) if p != q => {
                let numerator = self.miller(p, q, order)?;
                let denominator = self.miller(q, p, order)?;
                let ratio = f.mul(&numerator, &f.inverse_nonzero(&denominator));
                Ok(if order.is_multiple_of(2) {
                    ratio
                } else {
                    f.neg(&ratio)
                })
            }
            _ => {
                self.require_torsion(p.or(q), order)?;
                Ok(f.constant(1))
            }
        }
    }

    pub(super) fn tate_pairing(
        &self,
        p: Option<&Affine<F::Elem>>,
        q: Option<&Affine<F::Elem>>,
        order: u64,
    ) -> Result<F::Elem, EccError> {
        let f = &self.field;
        self.require_pairing_order(order)?;
        let cardinality_minus_one = f.cardinality() - 1u32;
        if !(&cardinality_minus_one % order).is_zero() {
            return Err(EccError::MissingRootsOfUnity { order });
        }
        match (p, q) {
            (Some(p), Some(q)) => Ok(f.pow_reduced_exponent(
                &self.miller(p, q, order)?,
                &(cardinality_minus_one / order),
            )),
            _ => {
                self.require_torsion(p, order)?;
                Ok(f.constant(1))
            }
        }
    }

    fn require_pairing_order(&self, order: u64) -> Result<(), EccError> {
        let characteristic = self.field.characteristic();
        if order < 2 || order.is_multiple_of(characteristic) {
            return Err(EccError::InvalidPairingOrder {
                order,
                characteristic,
            });
        }
        Ok(())
    }

    fn require_torsion(&self, point: Option<&Affine<F::Elem>>, order: u64) -> Result<(), EccError> {
        if point.is_some() && self.scalar_mul(point, &order.into()).is_some() {
            return Err(EccError::PointNotInTorsion { order });
        }
        Ok(())
    }

    // Leading coefficients multiply even when a line is zero or has a pole at the
    // evaluation point. For Tate, changing local parameters or moving the divisor
    // changes the result only by an order-th power, killed by the final exponent.
    fn miller(
        &self,
        base: &Affine<F::Elem>,
        at: &Affine<F::Elem>,
        order: u64,
    ) -> Result<F::Elem, EccError> {
        let f = &self.field;
        let mut value = f.constant(1);
        let mut point = Some(base.clone());
        for bit in (0..order.ilog2()).rev() {
            let (next, line) = self.miller_step(point.as_ref(), point.as_ref(), at);
            value = f.mul(&f.square(&value), &line);
            point = next;
            if (order >> bit) & 1 == 1 {
                let (next, line) = self.miller_step(point.as_ref(), Some(base), at);
                value = f.mul(&value, &line);
                point = next;
            }
        }
        if point.is_some() {
            return Err(EccError::PointNotInTorsion { order });
        }
        Ok(value)
    }

    fn miller_step(
        &self,
        p: Option<&Affine<F::Elem>>,
        q: Option<&Affine<F::Elem>>,
        at: &Affine<F::Elem>,
    ) -> (Option<Affine<F::Elem>>, F::Elem) {
        let Sum { point: sum, line } = self.sum_step(p, q);
        let f = &self.field;
        let coefficient = match line {
            Chord::Constant => f.constant(1),
            Chord::Vertical => {
                self.vertical_coefficient(at, p.expect("vertical chord has an affine anchor").x())
            }
            Chord::Sloped(slope) => {
                let sloped = self.sloped_coefficient(
                    at,
                    p.expect("sloped chord has an affine anchor"),
                    &slope,
                );
                let vertical = self.vertical_coefficient(
                    at,
                    sum.as_ref().expect("sloped chord has an affine sum").x(),
                );
                f.mul(&sloped, &f.inverse_nonzero(&vertical))
            }
        };
        (sum, coefficient)
    }

    fn vertical_coefficient(&self, at: &Affine<F::Elem>, x: &F::Elem) -> F::Elem {
        let f = &self.field;
        if x != at.x() {
            f.sub(at.x(), x)
        } else if f.is_zero(at.y()) {
            // At a two-torsion point y is the local parameter: x − x₀ ~ y² / g'(x₀).
            f.inverse_nonzero(&self.rhs_derivative(x))
        } else {
            f.constant(1)
        }
    }

    fn sloped_coefficient(
        &self,
        at: &Affine<F::Elem>,
        anchor: &Affine<F::Elem>,
        slope: &F::Elem,
    ) -> F::Elem {
        let f = &self.field;
        // Use slope·(x − x_anchor) − (y − y_anchor) so the line is monic at infinity.
        let value = f.sub(
            &f.mul(slope, &f.sub(at.x(), anchor.x())),
            &f.sub(at.y(), anchor.y()),
        );
        if !f.is_zero(&value) {
            return value;
        }
        if f.is_zero(at.y()) {
            return f.neg(&f.constant(1));
        }
        // Expand y in the local parameter x − x₀ through the first nonzero term.
        let inv_twice_y = f.inverse_nonzero(&f.scale(at.y(), 2));
        let derivative = f.mul(&self.rhs_derivative(at.x()), &inv_twice_y);
        let linear = f.sub(slope, &derivative);
        if !f.is_zero(&linear) {
            return linear;
        }
        let quadratic = f.mul(
            &f.sub(&f.square(&derivative), &f.scale(at.x(), 3)),
            &inv_twice_y,
        );
        if f.is_zero(&quadratic) {
            f.neg(&inv_twice_y)
        } else {
            quadratic
        }
    }
}
