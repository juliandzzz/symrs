//! Exact integer polynomials with contiguous terms and inline common-case storage.

mod exact_gcd;
mod gcd_image;
mod heap_ops;
mod monomial;
mod packed_heap;
mod small_int;
mod zippel_gcd;

use std::{borrow::Cow, cmp::Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use crate::{
    Symbol, Zp64, integer_lcm,
    polynomial::{Monomial, Polynomial, PolynomialError},
};

pub use monomial::PackedMonomial;
pub use small_int::SmallInt;

#[derive(Clone, Debug, Eq, PartialEq)]
struct Term {
    monomial: PackedMonomial,
    coefficient: SmallInt,
}

/// An exact element of `Z[variables]`, in descending lexicographic term order.
/// Equality includes the ambient ring, even for zero and constants.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompactPoly {
    variables: Vec<Symbol>,
    terms: Vec<Term>,
}

impl CompactPoly {
    /// Returns `(denominator * polynomial, denominator)`, using the positive
    /// least common multiple of the input coefficients' denominators.
    pub fn from_polynomial(polynomial: &Polynomial) -> (Self, BigInt) {
        let mut denominator = BigInt::one();
        for (_, coefficient) in polynomial.terms() {
            if !coefficient.denom().is_one() {
                denominator = integer_lcm(&denominator, coefficient.denom());
            }
        }
        let terms = polynomial
            .terms
            .iter()
            .rev()
            .filter(|(_, coefficient)| !coefficient.is_zero())
            .map(|(monomial, coefficient)| Term {
                monomial: PackedMonomial::new(&monomial.0),
                coefficient: if &denominator == coefficient.denom() {
                    coefficient.numer().to_i64().map_or_else(
                        || SmallInt::from(coefficient.numer().clone()),
                        SmallInt::from,
                    )
                } else {
                    SmallInt::from(coefficient.numer() * (&denominator / coefficient.denom()))
                },
            })
            .collect();
        (
            Self {
                variables: polynomial.variables().to_vec(),
                terms,
            },
            denominator,
        )
    }

    /// Embeds this integer polynomial in the rational polynomial ring.
    pub fn to_polynomial(&self) -> Polynomial {
        Polynomial {
            variables: self.variables.clone(),
            terms: self
                .terms
                .iter()
                .rev()
                .map(|term| {
                    (
                        Monomial(term.monomial.exponents().collect()),
                        BigRational::from_integer(term.coefficient.to_bigint()),
                    )
                })
                .collect(),
        }
    }

    /// Returns the ambient ring's variables in coefficient evaluation order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn add(&self, other: &Self) -> Self {
        self.merge_sum(other, false)
    }

    pub fn sub(&self, other: &Self) -> Self {
        self.merge_sum(other, true)
    }

    pub fn neg(&self) -> Self {
        self.map_coefficients(&SmallInt::neg)
    }

    pub fn scale(&self, factor: &SmallInt) -> Self {
        if factor.is_zero() {
            return Self {
                variables: self.variables.clone(),
                terms: Vec::new(),
            };
        }
        self.map_coefficients(&|coefficient| coefficient.mul(factor))
    }

    /// Exponentiation in the same ambient ring, with `0^0 = 1`.
    /// Returns `ExponentOverflow` if a monomial exponent exceeds `u32`.
    pub fn pow(&self, mut exponent: u32) -> Result<Self, PolynomialError> {
        let mut result = Self::constant(self.variables.clone(), SmallInt::from(1));
        if exponent == 0 {
            return Ok(result);
        }
        let mut base = self.clone();
        loop {
            if exponent & 1 != 0 {
                result = result.mul(&base)?;
            }
            exponent >>= 1;
            if exponent == 0 {
                return Ok(result);
            }
            base = base.mul(&base)?;
        }
    }

    /// Returns the nonnegative GCD of all coefficients (`0` for zero).
    pub fn content(&self) -> SmallInt {
        let mut content = SmallInt::from(0);
        for term in &self.terms {
            content = content.gcd(&term.coefficient);
            if content.is_one() {
                break;
            }
        }
        content
    }

    /// Removes the nonnegative integer content without changing the sign.
    pub fn primitive_part(&self) -> Self {
        self.remove_content(&self.content())
    }

    /// Evaluates at one value per ambient variable, in ring order.
    /// Values outside the canonical residue range are reduced automatically.
    pub fn eval_zp64(&self, field: Zp64, values: &[u64]) -> Option<u64> {
        if self.variables.len() != values.len() {
            return None;
        }
        let values = values
            .iter()
            .map(|&x| field.normalize(x))
            .collect::<Vec<_>>();
        Some(self.terms.iter().fold(0, |sum, term| {
            let mut value = term.coefficient.reduce_zp64(field);
            for (exponent, &point) in term.monomial.exponents().zip(&values) {
                if exponent != 0 {
                    value = field.mul(value, field.pow(point, u64::from(exponent)));
                }
            }
            field.add(sum, value)
        }))
    }

    fn merge_sum(&self, other: &Self, subtract: bool) -> Self {
        let variables = union_variables(self.variables(), other.variables());
        let left = self.in_ring(&variables);
        let right = other.in_ring(&variables);
        let mut terms = Vec::with_capacity(left.terms.len() + right.terms.len());
        let mut a = left.terms.iter().peekable();
        let mut b = right.terms.iter().peekable();
        while let (Some(x), Some(y)) = (a.peek(), b.peek()) {
            match x.monomial.cmp(&y.monomial) {
                Ordering::Greater => terms.push(a.next().unwrap().clone()),
                Ordering::Less => terms.push(b.next().unwrap().with_sign(subtract)),
                Ordering::Equal => {
                    let coefficient = if subtract {
                        x.coefficient.sub(&y.coefficient)
                    } else {
                        x.coefficient.add(&y.coefficient)
                    };
                    if !coefficient.is_zero() {
                        terms.push(Term {
                            monomial: x.monomial.clone(),
                            coefficient,
                        });
                    }
                    a.next();
                    b.next();
                }
            }
        }
        terms.extend(a.cloned());
        terms.extend(b.map(|term| term.with_sign(subtract)));
        Self { variables, terms }
    }

    fn in_ring<'a>(&'a self, variables: &[Symbol]) -> Cow<'a, Self> {
        if self.variables == variables {
            return Cow::Borrowed(self);
        }
        let indices = self
            .variables
            .iter()
            .map(|symbol| {
                variables
                    .binary_search(symbol)
                    .expect("target ring includes the input ring")
            })
            .collect::<Vec<_>>();
        let mut exponents = vec![0; variables.len()];
        let terms = self
            .terms
            .iter()
            .map(|term| {
                for (&index, exponent) in indices.iter().zip(term.monomial.exponents()) {
                    exponents[index] = exponent;
                }
                Term {
                    monomial: PackedMonomial::new(&exponents),
                    coefficient: term.coefficient.clone(),
                }
            })
            .collect();
        Cow::Owned(Self {
            variables: variables.to_vec(),
            terms,
        })
    }

    fn constant(variables: Vec<Symbol>, coefficient: SmallInt) -> Self {
        let terms = if coefficient.is_zero() {
            Vec::new()
        } else {
            vec![Term {
                monomial: PackedMonomial::zero(variables.len()),
                coefficient,
            }]
        };
        Self { variables, terms }
    }

    fn map_coefficients(&self, map: &impl Fn(&SmallInt) -> SmallInt) -> Self {
        let terms = self
            .terms
            .iter()
            .map(|term| Term {
                monomial: term.monomial.clone(),
                coefficient: map(&term.coefficient),
            })
            .collect();
        Self {
            variables: self.variables.clone(),
            terms,
        }
    }

    fn remove_content(&self, content: &SmallInt) -> Self {
        if content.is_zero() || content.is_one() {
            return self.clone();
        }
        self.map_coefficients(&|coefficient| {
            coefficient
                .div_exact(content)
                .expect("coefficient content divides every term")
        })
    }
}

impl Term {
    fn with_sign(&self, negate: bool) -> Self {
        if negate {
            Self {
                monomial: self.monomial.clone(),
                coefficient: self.coefficient.neg(),
            }
        } else {
            self.clone()
        }
    }
}

fn union_variables(left: &[Symbol], right: &[Symbol]) -> Vec<Symbol> {
    if left == right {
        return left.to_vec();
    }
    let mut left = left.iter().peekable();
    let mut right = right.iter().peekable();
    let mut union = Vec::with_capacity(left.len() + right.len());
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        match a.cmp(b) {
            Ordering::Less => union.push(left.next().unwrap().clone()),
            Ordering::Greater => union.push(right.next().unwrap().clone()),
            Ordering::Equal => {
                union.push(left.next().unwrap().clone());
                right.next();
            }
        }
    }
    union.extend(left.cloned());
    union.extend(right.cloned());
    union
}

impl std::ops::Neg for &CompactPoly {
    type Output = CompactPoly;

    fn neg(self) -> CompactPoly {
        CompactPoly::neg(self)
    }
}

impl std::ops::Neg for CompactPoly {
    type Output = CompactPoly;

    fn neg(self) -> CompactPoly {
        CompactPoly::neg(&self)
    }
}

impl std::ops::Add<&CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::add(self, rhs)
    }
}

impl std::ops::Add<CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::add(&self, &rhs)
    }
}

impl std::ops::Add<&CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::add(&self, rhs)
    }
}

impl std::ops::Add<CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn add(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::add(self, &rhs)
    }
}

impl std::ops::Sub<&CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::sub(self, rhs)
    }
}

impl std::ops::Sub<CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::sub(&self, &rhs)
    }
}

impl std::ops::Sub<&CompactPoly> for CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: &CompactPoly) -> CompactPoly {
        CompactPoly::sub(&self, rhs)
    }
}

impl std::ops::Sub<CompactPoly> for &CompactPoly {
    type Output = CompactPoly;

    fn sub(self, rhs: CompactPoly) -> CompactPoly {
        CompactPoly::sub(self, &rhs)
    }
}

impl std::ops::AddAssign<&CompactPoly> for CompactPoly {
    fn add_assign(&mut self, rhs: &CompactPoly) {
        *self = CompactPoly::add(self, rhs);
    }
}

impl std::ops::AddAssign<CompactPoly> for CompactPoly {
    fn add_assign(&mut self, rhs: CompactPoly) {
        *self = CompactPoly::add(self, &rhs);
    }
}

impl std::ops::SubAssign<&CompactPoly> for CompactPoly {
    fn sub_assign(&mut self, rhs: &CompactPoly) {
        *self = CompactPoly::sub(self, rhs);
    }
}

impl std::ops::SubAssign<CompactPoly> for CompactPoly {
    fn sub_assign(&mut self, rhs: CompactPoly) {
        *self = CompactPoly::sub(self, &rhs);
    }
}
