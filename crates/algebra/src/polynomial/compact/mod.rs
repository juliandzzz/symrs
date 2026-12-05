//! Exact integer polynomials with contiguous terms and inline common-case storage.

mod exact_gcd;
mod gcd_image;
mod monomial;
mod packed_heap;
mod small_int;
mod zippel_gcd;

use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{BinaryHeap, binary_heap::PeekMut},
};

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

    /// Multiplies in the union of the input rings using ordered product streams.
    /// Returns `ExponentOverflow` if a monomial exponent exceeds `u32`.
    pub fn mul(&self, other: &Self) -> Result<Self, PolynomialError> {
        let variables = union_variables(self.variables(), other.variables());
        let a = self.in_ring(&variables);
        let b = other.in_ring(&variables);
        let (left, right) = if a.terms.len() <= b.terms.len() {
            (&a.terms, &b.terms)
        } else {
            (&b.terms, &a.terms)
        };
        let terms = match left.as_slice() {
            [] => Vec::new(),
            [term] => right
                .iter()
                .map(|other| {
                    Ok(Term {
                        monomial: term
                            .monomial
                            .mul(&other.monomial)
                            .ok_or(PolynomialError::ExponentOverflow)?,
                        coefficient: term.coefficient.mul(&other.coefficient),
                    })
                })
                .collect::<Result<_, _>>()?,
            _ => match packed_heap::multiply(left, right, variables.len()) {
                Some(product) => product,
                None => heap_multiply(left, right)?,
            },
        };
        Ok(Self { variables, terms })
    }

    /// Returns the quotient in the union ring exactly when division succeeds
    /// over the integers. `None` includes a zero divisor or a nonzero remainder.
    pub fn div_exact(&self, divisor: &Self) -> Result<Option<Self>, PolynomialError> {
        let variables = union_variables(self.variables(), divisor.variables());
        let dividend = self.in_ring(&variables);
        let divisor = divisor.in_ring(&variables);
        let Some(leading) = divisor.terms.first() else {
            return Ok(None);
        };
        let terms = if divisor.terms.len() == 1 {
            dividend
                .terms
                .iter()
                .map(|t| t.div_exact(leading))
                .collect::<Option<Vec<_>>>()
        } else {
            heap_divide(&dividend.terms, &divisor.terms)
        };
        Ok(terms.map(|terms| Self { variables, terms }))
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

    fn div_exact(&self, divisor: &Self) -> Option<Self> {
        Some(Self {
            monomial: self.monomial.div_exact(&divisor.monomial)?,
            coefficient: self.coefficient.div_exact(&divisor.coefficient)?,
        })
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

fn heap_multiply(left: &[Term], right: &[Term]) -> Result<Vec<Term>, PolynomialError> {
    // Johnson's ordered rows: only one product per left term enters the heap.
    let mut frontier = ProductFrontier(BinaryHeap::with_capacity(left.len()));
    for row in 0..left.len() {
        frontier
            .seed(left, right, row, 0)
            .ok_or(PolynomialError::ExponentOverflow)?;
    }
    let mut terms = Vec::with_capacity(left.len().max(right.len()));
    while let Some(monomial) = frontier.leading().cloned() {
        let coefficient = frontier
            .take_coefficient(left, right, &monomial)
            .ok_or(PolynomialError::ExponentOverflow)?;
        if !coefficient.is_zero() {
            terms.push(Term {
                monomial,
                coefficient,
            });
        }
    }
    Ok(terms)
}

fn heap_divide(dividend: &[Term], divisor: &[Term]) -> Option<Vec<Term>> {
    // Each accepted quotient term starts a stream over the divisor's tail.
    // Merge those streams with the dividend, canceling its leading terms in order.
    let mut frontier = ProductFrontier(BinaryHeap::new());
    let mut quotient = Vec::new();
    let mut pending = dividend.iter().peekable();
    while let Some(monomial) = pending
        .peek()
        .map(|term| &term.monomial)
        .max(frontier.leading())
        .cloned()
    {
        let generated = frontier.take_coefficient(&quotient, divisor, &monomial)?;
        let coefficient = if pending.peek().is_some_and(|term| term.monomial == monomial) {
            pending.next().unwrap().coefficient.sub(&generated)
        } else {
            generated.neg()
        };
        if !coefficient.is_zero() {
            let term = Term {
                monomial,
                coefficient,
            }
            .div_exact(&divisor[0])?;
            let row = quotient.len();
            quotient.push(term);
            // A tail product overflowing u32 rejects the quotient: in an exact
            // product each variable degree is the sum of the two input degrees.
            frontier.seed(&quotient, divisor, row, 1)?;
        }
    }
    Some(quotient)
}

struct ProductFrontier(BinaryHeap<Product>);

impl ProductFrontier {
    fn leading(&self) -> Option<&PackedMonomial> {
        self.0.peek().map(|product| &product.monomial)
    }

    fn seed(&mut self, left: &[Term], right: &[Term], row: usize, column: usize) -> Option<()> {
        let monomial = left[row].monomial.mul(&right[column].monomial)?;
        self.0.push(Product {
            monomial,
            row,
            column,
        });
        Some(())
    }

    fn take_coefficient(
        &mut self,
        left: &[Term],
        right: &[Term],
        key: &PackedMonomial,
    ) -> Option<SmallInt> {
        let mut coefficient = SmallInt::from(0);
        while self.leading() == Some(key) {
            let mut product = self.0.peek_mut().unwrap();
            let a = &left[product.row];
            let b = &right[product.column];
            coefficient = coefficient.add(&a.coefficient.mul(&b.coefficient));
            let next_column = product.column + 1;
            if let Some(next) = right.get(next_column) {
                product.monomial = a.monomial.mul(&next.monomial)?;
                product.column = next_column;
            } else {
                PeekMut::pop(product);
            }
        }
        Some(coefficient)
    }
}

struct Product {
    monomial: PackedMonomial,
    row: usize,
    column: usize,
}

impl PartialEq for Product {
    fn eq(&self, other: &Self) -> bool {
        self.monomial == other.monomial
    }
}

impl Eq for Product {}

impl PartialOrd for Product {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Product {
    fn cmp(&self, other: &Self) -> Ordering {
        self.monomial.cmp(&other.monomial)
    }
}
