//! Dense curve polynomials over the unramified ring.

use num_bigint::BigInt;
use num_traits::One;

use super::extension::{Element, UnramifiedRing};

pub(super) type Polynomial = Vec<Element>;

pub(super) fn inverse_derivative_mod_p(
    ring: &UnramifiedRing<'_>,
    modulus: &Polynomial,
) -> Option<Polynomial> {
    let mut left = modulus.clone();
    let mut right = derivative(ring, modulus);
    let mut bezout = Vec::new();
    let mut next_bezout = vec![vec![BigInt::one()]];
    while !right.is_empty() {
        let divider = UnitDivisor::new(ring, &right);
        let (quotient, remainder) = divider.div_rem(left);
        left = right;
        right = remainder;
        let combination = mul(ring, &quotient, &next_bezout);
        sub_assign(ring, &mut bezout, &combination);
        std::mem::swap(&mut bezout, &mut next_bezout);
    }
    if left.len() != 1 {
        return None;
    }
    let normalizer = ring
        .inverse(&left[0])
        .expect("nonzero constant of the residue field");
    Some(
        bezout
            .iter()
            .map(|coefficient| ring.mul(coefficient, &normalizer))
            .collect(),
    )
}

pub(super) struct UnitDivisor<'a, 'f> {
    ring: &'a UnramifiedRing<'f>,
    divisor: &'a Polynomial,
    inverse_leading: Element,
}

impl<'a, 'f> UnitDivisor<'a, 'f> {
    pub(super) fn new(ring: &'a UnramifiedRing<'f>, divisor: &'a Polynomial) -> Self {
        let leading = divisor.last().expect("polynomial divisor is nonzero");
        let inverse_leading = ring
            .inverse(leading)
            .expect("polynomial divisor has unit leading term");
        Self {
            ring,
            divisor,
            inverse_leading,
        }
    }

    pub(super) fn div_rem(&self, mut numerator: Polynomial) -> (Polynomial, Polynomial) {
        let degree = self.divisor.len() - 1;
        let mut quotient = vec![Vec::new(); numerator.len().saturating_sub(degree)];
        while numerator.len() > degree {
            let leading = numerator.pop().expect("dividend has leading term");
            let i = numerator.len() - degree;
            let coefficient = self.ring.mul(&leading, &self.inverse_leading);
            for (dest, divisor) in numerator[i..].iter_mut().zip(self.divisor) {
                self.ring
                    .sub_assign(dest, &self.ring.mul(&coefficient, divisor));
            }
            quotient[i] = coefficient;
            trim(&mut numerator);
        }
        (quotient, numerator)
    }

    pub(super) fn lift_inverse(
        &self,
        value: &Polynomial,
        mut inverse: Polynomial,
        digits: u32,
    ) -> Polynomial {
        let mut known = 1u32;
        while known < digits {
            let mut correction = vec![vec![BigInt::from(2)]];
            sub_assign(self.ring, &mut correction, &mul(self.ring, value, &inverse));
            (_, inverse) = self.div_rem(mul(self.ring, &inverse, &correction));
            known = known.saturating_mul(2);
        }
        inverse
    }
}

pub(super) fn derivative(ring: &UnramifiedRing<'_>, poly: &Polynomial) -> Polynomial {
    let mut result = poly
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, a)| ring.scale(a, &BigInt::from(i)))
        .collect();
    trim(&mut result);
    result
}

pub(super) fn pow(
    ring: &UnramifiedRing<'_>,
    mut base: Polynomial,
    mut exponent: usize,
) -> Polynomial {
    let mut result = vec![vec![BigInt::one()]];
    while exponent != 0 {
        if exponent & 1 == 1 {
            result = mul(ring, &result, &base);
        }
        exponent >>= 1;
        if exponent != 0 {
            base = mul(ring, &base, &base);
        }
    }
    result
}

pub(super) fn mul(ring: &UnramifiedRing<'_>, lhs: &Polynomial, rhs: &Polynomial) -> Polynomial {
    if lhs.is_empty() || rhs.is_empty() {
        return Vec::new();
    }
    let mut product = vec![Vec::new(); lhs.len() + rhs.len() - 1];
    for (i, a) in lhs.iter().enumerate().filter(|(_, x)| !x.is_empty()) {
        for (dest, b) in product[i..]
            .iter_mut()
            .zip(rhs)
            .filter(|(_, b)| !b.is_empty())
        {
            ring.add_assign(dest, &ring.mul(a, b));
        }
    }
    trim(&mut product);
    product
}

pub(super) fn scale(ring: &UnramifiedRing<'_>, poly: &Polynomial, scalar: &BigInt) -> Polynomial {
    let mut result = poly.iter().map(|a| ring.scale(a, scalar)).collect();
    trim(&mut result);
    result
}

pub(super) fn add_assign(ring: &UnramifiedRing<'_>, lhs: &mut Polynomial, rhs: &Polynomial) {
    lhs.resize_with(lhs.len().max(rhs.len()), Vec::new);
    for (dest, src) in lhs.iter_mut().zip(rhs) {
        ring.add_assign(dest, src);
    }
    trim(lhs);
}

pub(super) fn sub_assign(ring: &UnramifiedRing<'_>, lhs: &mut Polynomial, rhs: &Polynomial) {
    lhs.resize_with(lhs.len().max(rhs.len()), Vec::new);
    for (dest, src) in lhs.iter_mut().zip(rhs) {
        ring.sub_assign(dest, src);
    }
    trim(lhs);
}

pub(super) fn trim(poly: &mut Polynomial) {
    poly.truncate(
        poly.iter()
            .rposition(|coefficient| !coefficient.is_empty())
            .map_or(0, |i| i + 1),
    );
}
