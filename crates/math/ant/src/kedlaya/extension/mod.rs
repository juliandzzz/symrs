//! Power-basis arithmetic modulo `p^N` in the unramified coefficient ring.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Zero};

use symrs_algebra::modular::finite_field::FiniteFieldPolynomial;
use symrs_algebra::ntheory::mod_inverse;

use crate::galois::FiniteFieldExtension;
use crate::{AntError, Result};

pub(super) type Element = Vec<BigInt>;

pub(super) struct UnramifiedRing<'a> {
    field: &'a FiniteFieldExtension,
    defining: Element,
    modulus: BigInt,
    digits: u32,
}

impl<'a> UnramifiedRing<'a> {
    pub(super) fn new(field: &'a FiniteFieldExtension, digits: u32) -> Self {
        let prime = BigInt::from(field.characteristic());
        Self {
            field,
            defining: field
                .modulus()
                .coefficients()
                .iter()
                .copied()
                .map(BigInt::from)
                .collect(),
            modulus: prime.pow(digits),
            digits,
        }
    }

    pub(super) fn scalar_product(&self, a: &BigInt, b: &BigInt) -> BigInt {
        (a * b).mod_floor(&self.modulus)
    }

    pub(super) fn unscale_integer(&self, value: Element, scale: &BigInt) -> Result<BigInt> {
        if value.len() > 1 {
            return Err(AntError::Arithmetic(
                "Kedlaya coefficient does not descend to the base ring",
            ));
        }
        let constant = value.into_iter().next().unwrap_or_default();
        let (mut value, remainder) = constant.div_rem(scale);
        if !remainder.is_zero() {
            return Err(AntError::Arithmetic(
                "Kedlaya coefficient has excess denominator",
            ));
        }
        let reduced_modulus = &self.modulus / scale;
        if (&value << 1usize) > reduced_modulus {
            value -= &reduced_modulus;
        }
        Ok(value)
    }

    pub(super) fn element(&self, coeffs: impl IntoIterator<Item = BigInt>) -> Element {
        let mut coeffs: Element = coeffs
            .into_iter()
            .map(|x| x.mod_floor(&self.modulus))
            .collect();
        trim(&mut coeffs);
        coeffs
    }

    pub(super) fn add_assign(&self, lhs: &mut Element, rhs: &Element) {
        lhs.resize_with(lhs.len().max(rhs.len()), BigInt::zero);
        for (lhs, rhs) in lhs.iter_mut().zip(rhs) {
            *lhs += rhs;
            if *lhs >= self.modulus {
                *lhs -= &self.modulus;
            }
        }
        trim(lhs);
    }

    pub(super) fn sub_assign(&self, lhs: &mut Element, rhs: &Element) {
        lhs.resize_with(lhs.len().max(rhs.len()), BigInt::zero);
        for (lhs, rhs) in lhs.iter_mut().zip(rhs) {
            if &*lhs < rhs {
                *lhs += &self.modulus;
            }
            *lhs -= rhs;
        }
        trim(lhs);
    }

    pub(super) fn scale(&self, value: &Element, scalar: &BigInt) -> Element {
        self.element(value.iter().map(|x| x * scalar))
    }

    pub(super) fn mul(&self, lhs: &Element, rhs: &Element) -> Element {
        if lhs.is_empty() || rhs.is_empty() {
            return Vec::new();
        }
        let mut product = vec![BigInt::zero(); lhs.len() + rhs.len() - 1];
        for (i, a) in lhs.iter().enumerate().filter(|(_, x)| !x.is_zero()) {
            for (dest, b) in product[i..].iter_mut().zip(rhs) {
                *dest += a * b;
            }
        }
        let n = self.field.degree();
        while product.len() > n {
            let offset = product.len() - n - 1;
            let leading = product.pop().expect("product has a leading coefficient");
            for (dest, coefficient) in product[offset..].iter_mut().zip(&self.defining) {
                *dest -= &leading * coefficient;
            }
        }
        self.element(product)
    }

    pub(super) fn inverse(&self, value: &Element) -> Option<Element> {
        if value.len() <= 1 {
            return mod_inverse(value.first()?, &self.modulus).map(|inverse| vec![inverse]);
        }
        let modulus = self.field.modulus();
        let residue = FiniteFieldPolynomial::from_integer_coefficients(modulus.field(), value)
            .expect("element degree lies within the finite-field kernel bound");
        let inverse = residue
            .inverse_mod(modulus)
            .expect("same-field inversion lies within the finite-field kernel bound")?;
        let mut inverse: Element = inverse
            .coefficients()
            .iter()
            .copied()
            .map(BigInt::from)
            .collect();
        let mut known = 1u32;
        while known < self.digits {
            let mut correction = vec![BigInt::from(2)];
            self.sub_assign(&mut correction, &self.mul(value, &inverse));
            inverse = self.mul(&inverse, &correction);
            known = known.saturating_mul(2);
        }
        Some(inverse)
    }

    pub(super) fn scalar_inverse(&self, value: &BigInt) -> BigInt {
        mod_inverse(value, &self.modulus).expect("reduction denominator is a p-adic unit")
    }

    pub(super) fn frobenius_root(&self) -> Element {
        let generator = if self.field.degree() == 1 {
            self.element([-&self.defining[0]])
        } else {
            vec![BigInt::zero(), BigInt::one()]
        };
        let mut root = self.pow(generator, self.field.characteristic());
        let derivative: Vec<_> = self
            .defining
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, a)| a * i)
            .collect();
        let mut known = 1u32;
        while known < self.digits {
            let inverse = self
                .inverse(&self.evaluate(&derivative, &root))
                .expect("irreducible residue-field modulus is separable");
            let correction = self.mul(&inverse, &self.evaluate(&self.defining, &root));
            self.sub_assign(&mut root, &correction);
            known = known.saturating_mul(2);
        }
        debug_assert!(self.evaluate(&self.defining, &root).is_empty());
        root
    }

    pub(super) fn evaluate(&self, coefficients: &[BigInt], at: &Element) -> Element {
        coefficients.iter().rev().fold(Vec::new(), |value, c| {
            let mut next = self.mul(&value, at);
            self.add_assign(&mut next, &self.element([c.clone()]));
            next
        })
    }

    fn pow(&self, mut base: Element, mut exponent: u64) -> Element {
        let mut result = vec![BigInt::one()];
        while exponent != 0 {
            if exponent & 1 == 1 {
                result = self.mul(&result, &base);
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.mul(&base, &base);
            }
        }
        result
    }
}

fn trim(value: &mut Element) {
    value.truncate(
        value
            .iter()
            .rposition(|x| !x.is_zero())
            .map_or(0, |i| i + 1),
    );
}
