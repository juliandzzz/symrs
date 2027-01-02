use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap, btree_map},
    iter::{FusedIterator, Sum},
    mem::size_of,
    ops::{Add, AddAssign, Neg, Sub, SubAssign},
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use rayon::prelude::*;
use symrs_core::PolyTermCoeff;
use thiserror::Error;

use crate::{Expr, ExprView, Symbol, free_symbols};

#[path = "compact/accumulator.rs"]
mod accumulator;
#[path = "compact/dense.rs"]
mod dense;
#[path = "compact/integer.rs"]
mod integer;
#[path = "compact/monomial.rs"]
mod monomial;
#[path = "compact/ntt_mul.rs"]
pub(crate) mod ntt_mul;
#[path = "compact/packed_heap.rs"]
mod packed_heap;
#[path = "compact/small_int.rs"]
mod small_int;

pub mod laurent;
mod lowering;
pub use lowering::ExprLowerer;
pub mod newton_polygon;
pub(crate) mod ordered;

pub use laurent::{
    CancelOnly, ExponentGroup, LaurentError, LaurentMeter, LaurentPoly, SparseLaurent,
    UniLaurentPoly,
};
pub use monomial::PackedMonomial;
pub use newton_polygon::{NewtonPoint, NewtonPolygon, NewtonSegment};
pub use small_int::SmallInt;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Monomial(pub Box<[u32]>);

/// Sparse exact polynomial over the rationals and a sorted finite set of symbols.
///
/// The variable order is lexicographic by symbol name. Monomials store one
/// nonnegative exponent per variable; zero coefficients are never retained.
/// The sorted variable vector is also the ambient-ring tag: a value denotes an
/// element of Q[variables], not merely the polynomial supported by its nonzero
/// terms. `from_expr` infers the tag from free symbols, `zero` and `one` use the
/// empty ring Q, and addition and multiplication use the sorted union of their
/// input tags.
///
/// Derived `PartialEq` and `Hash` are structural: both the ambient-ring tag and
/// the exact coefficient map participate. Consequently, adding a polynomial
/// and its additive inverse is zero according to [`is_zero`](Self::is_zero),
/// but in a nonempty ring it is not structurally equal to [`zero`](Self::zero),
/// which belongs to Q. Algebraic values from different tags can be compared
/// after embedding them in a common ring; `PartialEq` does not perform that
/// embedding implicitly. Equal values hash coherently, but hashing is not
/// injective: unequal values may collide, and `HashSet`/`HashMap` correctness also uses Eq.
/// That matches current consumers: `GroebnerBasis::compute` collects each
/// generator's `variables()` to establish its ring, and `PolynomialIdeal`
/// retains declared variables for zero ideals and rejects ring mismatches.
/// Therefore this contract requires no caller migration.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Polynomial {
    pub variables: Vec<Symbol>,
    pub terms: BTreeMap<Monomial, BigRational>,
}

/// Reasons an expression cannot be represented as a polynomial in this kernel.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum PolynomialError {
    /// The caller interrupted the computation or its deadline elapsed.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// Domain restrictions cannot be discarded when converting to a plain ring element.
    #[error("domain-restricted expressions are not plain polynomials")]
    DomainRestricted,
    /// The expression contains an operation outside the polynomial fragment.
    #[error("unsupported polynomial expression: {0}")]
    UnsupportedExpression(String),
    /// A monomial exponent exceeded the supported u32 range.
    #[error("polynomial monomial exponent overflow")]
    ExponentOverflow,
    /// A required polynomial workspace cannot be materialized within budget.
    #[error("polynomial resource limit: {0}")]
    ResourceLimit(String),
    /// Evaluation did not receive a value for a polynomial variable.
    #[error("no value supplied for symbol {0}")]
    MissingValue(String),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Term {
    pub(crate) monomial: PackedMonomial,
    pub(crate) coefficient: SmallInt,
}

/// An exact element of `Z[variables]`, in descending lexicographic term order.
/// Equality includes the ambient ring, even for zero and constants.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct CompactPoly {
    pub(crate) variables: Vec<Symbol>,
    pub(crate) terms: Vec<Term>,
}

impl CompactPoly {
    /// Returns `(denominator * polynomial, denominator)`, using the positive
    /// least common multiple of the input coefficients' denominators.
    pub fn from_polynomial(polynomial: &Polynomial) -> (Self, BigInt) {
        Self::from_terms(&polynomial.variables, &polynomial.terms)
    }

    fn from_terms(variables: &[Symbol], terms: &BTreeMap<Monomial, BigRational>) -> (Self, BigInt) {
        let mut denominator = BigInt::one();
        for coefficient in terms.values() {
            if !coefficient.denom().is_one() && coefficient.denom() != &denominator {
                let next = coefficient.denom();
                let common = SmallInt::from(denominator.clone())
                    .gcd(&SmallInt::from(next.clone()))
                    .into_bigint();
                denominator = denominator / common * next;
            }
        }
        let terms = terms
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
                variables: variables.to_vec(),
                terms,
            },
            denominator,
        )
    }

    /// Consume the product so wide integer coefficients move into their ratios.
    fn into_scaled_polynomial(self, denominator: BigInt) -> Polynomial {
        let integral = denominator.is_one();
        let decode = |term: Term| {
            let numerator = term.coefficient.into_bigint();
            let coefficient = if integral {
                BigRational::from_integer(numerator)
            } else {
                BigRational::new(numerator, denominator.clone())
            };
            (Monomial(term.monomial.exponents().collect()), coefficient)
        };
        let terms = if self.terms.len() >= 16_384 {
            self.terms
                .into_par_iter()
                .rev()
                .map(decode)
                .collect::<Vec<_>>()
                .into_iter()
                .collect()
        } else {
            self.terms.into_iter().rev().map(decode).collect()
        };
        Polynomial {
            variables: self.variables,
            terms,
        }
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
}

impl Polynomial {
    /// Converts an exact expression in the supported polynomial fragment.
    ///
    /// Supported nodes are rationals, symbols, sums, products, and nonnegative
    /// integer powers. Any domain condition is rejected rather than discarded.
    pub fn from_expr(expression: &Expr) -> Result<Self, PolynomialError> {
        Self::lower_checked(expression, |_, _, _| Ok(()))
    }

    /// Dense consumers can reject an oversized power before materializing its
    /// support. Monomials stay sparse and are checked at the dense boundary.
    pub(crate) fn lower_checked<E, F>(expression: &Expr, check_power: F) -> Result<Self, E>
    where
        E: From<PolynomialError> + From<symrs_core::Cancelled>,
        F: Fn(&[Symbol], &BTreeMap<Monomial, BigRational>, u32) -> Result<(), E>,
    {
        if !expression.domain_conditions().is_empty() {
            return Err(PolynomialError::DomainRestricted.into());
        }
        let variables = free_symbols(expression).into_iter().collect::<Vec<_>>();
        let terms = PolynomialRing {
            variables: &variables,
            check_power,
            indices: variable_indices(&variables),
        }
        .lower(expression)?;
        Ok(Self { variables, terms })
    }

    /// Returns the canonical zero in Q, the ring with no variables.
    pub fn zero() -> Self {
        Self {
            variables: Vec::new(),
            terms: BTreeMap::new(),
        }
    }

    /// Returns the polynomial one with no variables.
    pub fn one() -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(Monomial(Vec::new().into_boxed_slice()), BigRational::one());
        Self {
            variables: Vec::new(),
            terms,
        }
    }

    /// Returns the sorted variables of this polynomial.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Returns the number of nonzero monomials.
    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Iterates over monomials in lexicographic exponent-vector order.
    pub fn terms(&self) -> PolynomialTerms<'_> {
        PolynomialTerms(self.terms.iter())
    }

    /// Returns whether every coefficient is zero, independently of the ring tag.
    ///
    /// A value can therefore satisfy `is_zero()` while not being structurally
    /// equal to [`zero`](Self::zero), if it retains a nonempty ambient ring.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Adds two polynomials in the sorted union of their ambient rings.
    ///
    /// The result retains that union even when cancellation removes every term.
    pub fn add(&self, other: &Self) -> Self {
        let variables = union_variables(&self.variables, &other.variables);
        let indices = variable_indices(&variables);
        let mut terms = remap_terms(self, &indices);
        for (monomial, coefficient) in remap_terms(other, &indices) {
            add_coefficient(&mut terms, monomial, coefficient);
        }
        Self { variables, terms }
    }

    /// Multiplies two polynomials in the sorted union of their ambient rings.
    ///
    /// # Errors
    /// Returns ExponentOverflow if adding exponents exceeds u32.
    pub fn mul(&self, other: &Self) -> Result<Self, PolynomialError> {
        symrs_core::check_cancelled()?;
        if self.term_count().saturating_mul(other.term_count()) >= COMPACT_PRODUCT_WORK {
            let (left, denominator) = CompactPoly::from_polynomial(self);
            if std::ptr::eq(self, other) {
                return Ok(left
                    .mul(&left)?
                    .into_scaled_polynomial(&denominator * &denominator));
            }
            let (right, other_denominator) = CompactPoly::from_polynomial(other);
            let product = left.mul(&right)?;
            return Ok(product.into_scaled_polynomial(denominator * other_denominator));
        }
        let variables = union_variables(&self.variables, &other.variables);
        if self.is_zero() || other.is_zero() {
            return Ok(Self {
                variables,
                terms: BTreeMap::new(),
            });
        }
        let indices = variable_indices(&variables);
        let left = remap_terms(self, &indices);
        let right = remap_terms(other, &indices);
        let terms = multiply_term_maps_naive(&left, &right)?;
        Ok(Self { variables, terms })
    }

    /// Differentiates in the original ambient ring, even if the result is zero.
    #[must_use]
    pub fn partial_derivative(&self, variable: &Symbol) -> Self {
        let mut derivative = Self {
            variables: self.variables.clone(),
            terms: BTreeMap::new(),
        };
        let Ok(index) = self.variables.binary_search(variable) else {
            return derivative;
        };
        for (monomial, coefficient) in &self.terms {
            let exponent = monomial.0[index];
            if exponent != 0 {
                let mut reduced = monomial.clone();
                reduced.0[index] -= 1;
                derivative
                    .terms
                    .insert(reduced, coefficient * BigInt::from(exponent));
            }
        }
        derivative
    }

    /// Raises this polynomial to a nonnegative power in its ambient ring.
    ///
    /// # Errors
    /// Returns an error on cancellation or monomial exponent overflow.
    pub fn try_pow(&self, exponent: usize) -> Result<Self, PolynomialError> {
        symrs_core::check_cancelled()?;
        if exponent == 0 {
            let unit = Monomial(vec![0; self.variables.len()].into_boxed_slice());
            return Ok(Self {
                variables: self.variables.clone(),
                terms: BTreeMap::from([(unit, BigRational::one())]),
            });
        }
        if exponent == 1 {
            return Ok(self.clone());
        }
        // Each partial degree scales exactly, so reject impossible powers before expansion.
        let limit = u32::MAX as usize / exponent;
        if self
            .terms
            .keys()
            .any(|m| m.0.iter().any(|&e| e as usize > limit))
        {
            return Err(PolynomialError::ExponentOverflow);
        }
        pow_by(Self::one(), self.clone(), exponent, Self::mul)
    }

    /// Raises this polynomial to a nonnegative power in its ambient ring.
    ///
    /// # Panics
    /// Panics on cancellation or exponent overflow. Use [`Self::try_pow`] for fallible work.
    #[must_use]
    pub fn pow(&self, exponent: usize) -> Self {
        self.try_pow(exponent).expect("polynomial power failed")
    }

    /// Evaluates the polynomial at exact integer values.
    ///
    /// # Errors
    /// Returns MissingValue if any variable has no supplied integer value.
    pub fn evaluate(
        &self,
        values: &HashMap<Symbol, BigInt>,
    ) -> Result<BigRational, PolynomialError> {
        self.evaluate_with(values, |value, exponent| {
            BigRational::from_integer(value.pow(exponent))
        })
    }

    /// Evaluates at an exact rational point.
    ///
    /// # Errors
    /// Returns `MissingValue` if a nonzero polynomial lacks an ambient variable assignment.
    pub fn evaluate_rational(
        &self,
        values: &HashMap<Symbol, BigRational>,
    ) -> Result<BigRational, PolynomialError> {
        self.evaluate_with(values, |value, exponent| {
            num_traits::Pow::pow(value, exponent)
        })
    }

    fn evaluate_with<T>(
        &self,
        values: &HashMap<Symbol, T>,
        power: impl Fn(&T, u32) -> BigRational,
    ) -> Result<BigRational, PolynomialError> {
        let mut result = BigRational::zero();
        for (monomial, coefficient) in &self.terms {
            let mut term = coefficient.clone();
            for (symbol, exponent) in self.variables.iter().zip(monomial.0.iter()) {
                let value = values
                    .get(symbol)
                    .ok_or_else(|| PolynomialError::MissingValue(symbol.name().to_owned()))?;
                term *= power(value, *exponent);
            }
            result += term;
        }
        Ok(result)
    }

    /// Converts this sparse polynomial back to a canonical expression.
    pub fn to_expr(&self) -> Expr {
        Expr::from_polynomial_coeff_terms(
            &self.variables,
            self.terms().map(|(exponents, coefficient)| {
                let value = if coefficient.denom().is_one()
                    && let Some(n) = coefficient.numer().to_i64()
                {
                    PolyTermCoeff::Int(n)
                } else {
                    PolyTermCoeff::Rational(coefficient)
                };
                (exponents, value)
            }),
        )
    }

    /// Estimates storage bytes owned by monomials and coefficient limbs.
    /// Map allocator metadata and tree-node overhead are omitted.
    pub fn estimated_size_bytes(&self) -> usize {
        let mut bytes = self
            .variables
            .iter()
            .map(|s| s.name().len() + 2 * size_of::<usize>())
            .sum::<usize>();
        for (monomial, coefficient) in &self.terms {
            bytes =
                bytes.saturating_add(size_of::<Monomial>() + monomial.0.len() * size_of::<u32>());
            bytes = bytes.saturating_add(size_of::<BigRational>());
            bytes =
                bytes.saturating_add((coefficient.numer().bits().saturating_add(7) / 8) as usize);
            bytes =
                bytes.saturating_add((coefficient.denom().bits().saturating_add(7) / 8) as usize);
        }
        bytes
    }
}

/// Binary powering for supports with domain-specific precision or grading.
/// The multiply callback enforces the caller’s work and cancellation policy.
pub fn pow_by<T, E>(
    mut identity: T,
    mut factor: T,
    mut exponent: usize,
    mut multiply: impl FnMut(&T, &T) -> Result<T, E>,
) -> Result<T, E> {
    while exponent != 0 {
        if exponent & 1 != 0 {
            identity = multiply(&identity, &factor)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            factor = multiply(&factor, &factor)?;
        }
    }
    Ok(identity)
}

/// Bound diagnostic rendering at the writer so formatting stops before a
/// shared DAG is expanded into a potentially exponential display string.
pub(crate) fn format_expr_bounded(expr: &Expr, max_bytes: usize) -> String {
    use std::fmt::{self, Write};

    struct Preview {
        text: String,
        limit: usize,
    }

    impl Write for Preview {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            let remaining = self.limit - self.text.len();
            if s.len() <= remaining {
                self.text.push_str(s);
                return Ok(());
            }
            self.text.push_str(&s[..s.floor_char_boundary(remaining)]);
            Err(fmt::Error)
        }
    }

    let mut preview = Preview {
        text: String::new(),
        limit: max_bytes,
    };
    if write!(preview, "{expr}").is_err() {
        let marker = &"..."[..max_bytes.min(3)];
        let end = preview.text.floor_char_boundary(max_bytes - marker.len());
        preview.text.truncate(end);
        preview.text.push_str(marker);
    }
    preview.text
}

struct PolynomialRing<'a, F> {
    check_power: F,
    variables: &'a [Symbol],
    indices: HashMap<Symbol, usize>,
}

impl<E, F> ExprLowerer for PolynomialRing<'_, F>
where
    E: From<PolynomialError> + From<symrs_core::Cancelled>,
    F: Fn(&[Symbol], &BTreeMap<Monomial, BigRational>, u32) -> Result<(), E>,
{
    type Value = BTreeMap<Monomial, BigRational>;
    type Error = E;
    type Power = u32;

    fn atom(&mut self, node: &Expr) -> Result<Option<Self::Value>, Self::Error> {
        if matches!(node.view(), ExprView::Add(_)) {
            return Ok(None);
        }
        let mut exponents = vec![0; self.variables.len()];
        let Some(coefficient) = try_extract_monomial(node, &self.indices, &mut exponents)? else {
            return Ok(None);
        };
        let mut result = BTreeMap::new();
        add_coefficient(
            &mut result,
            Monomial(exponents.into_boxed_slice()),
            coefficient,
        );
        Ok(Some(result))
    }

    fn unsupported(&self, node: &Expr) -> Self::Error {
        PolynomialError::UnsupportedExpression(format_expr_bounded(node, 512)).into()
    }

    fn overflow(&self, _: &Expr) -> Self::Error {
        PolynomialError::ExponentOverflow.into()
    }

    fn sum(&mut self, terms: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        let mut sum = BTreeMap::new();
        for (monomial, coefficient) in terms.into_iter().flatten() {
            symrs_core::check_cancelled()?;
            add_coefficient(&mut sum, monomial, coefficient);
        }
        Ok(sum)
    }

    fn product(&mut self, factors: Vec<Self::Value>) -> Result<Self::Value, Self::Error> {
        multiply_maps(self.variables, factors.into_iter()).map_err(Into::into)
    }

    fn power(
        &mut self,
        terms: Self::Value,
        exponent: u32,
        _: bool,
    ) -> Result<Self::Value, Self::Error> {
        (self.check_power)(self.variables, &terms, exponent)?;
        let (base, denominator) = CompactPoly::from_terms(self.variables, &terms);
        let power = base.pow(exponent)?;
        let denominator = if denominator.is_one() {
            denominator
        } else {
            denominator.pow(exponent)
        };
        Ok(power.into_scaled_polynomial(denominator).terms)
    }
}

/// Drop axes absent from all monomials when an ambient ring is not required.
#[must_use]
pub fn canonical_support(polynomial: Polynomial) -> Polynomial {
    if polynomial.terms.is_empty() {
        return Polynomial::zero();
    }
    let used = (0..polynomial.variables.len())
        .filter(|index| {
            polynomial
                .terms
                .keys()
                .any(|monomial| monomial.0[*index] != 0)
        })
        .collect::<Vec<_>>();
    if used.len() == polynomial.variables.len() {
        return polynomial;
    }
    let variables = used
        .iter()
        .map(|index| polynomial.variables[*index].clone())
        .collect::<Vec<_>>();
    // Removing only identically zero axes preserves order and distinctness.
    let terms = polynomial
        .terms
        .into_iter()
        .map(|(monomial, coefficient)| {
            let exponents = used.iter().map(|index| monomial.0[*index]).collect();
            (Monomial(exponents), coefficient)
        })
        .collect();
    Polynomial { variables, terms }
}

fn try_extract_monomial(
    expression: &Expr,
    indices: &HashMap<Symbol, usize>,
    exponents: &mut [u32],
) -> Result<Option<BigRational>, PolynomialError> {
    let factors = match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    };
    exponents.fill(0);
    let mut coefficient = None;
    for factor in factors {
        symrs_core::check_cancelled()?;
        let (symbol, power) = match factor.view() {
            ExprView::Rational(value) => {
                // Canonical products have at most one numeric factor.
                coefficient = Some(value);
                continue;
            }
            ExprView::Symbol(symbol) => (symbol, 1),
            ExprView::Pow { base, exponent } => {
                let Some(symbol) = base.as_symbol() else {
                    return Ok(None);
                };
                (symbol, polynomial_exponent(factor, exponent)?)
            }
            _ => return Ok(None),
        };
        let slot = &mut exponents[indices[symbol]];
        *slot = slot
            .checked_add(power)
            .ok_or(PolynomialError::ExponentOverflow)?;
    }
    Ok(Some(coefficient.cloned().unwrap_or_else(BigRational::one)))
}

fn polynomial_exponent(expression: &Expr, exponent: &BigInt) -> Result<u32, PolynomialError> {
    exponent.to_u32().ok_or_else(|| {
        if exponent.sign() == num_bigint::Sign::Minus {
            PolynomialError::UnsupportedExpression(format_expr_bounded(expression, 512))
        } else {
            PolynomialError::ExponentOverflow
        }
    })
}

const COMPACT_PRODUCT_WORK: usize = 16;

fn multiply_maps(
    variables: &[Symbol],
    mut factors: impl Iterator<Item = BTreeMap<Monomial, BigRational>>,
) -> Result<BTreeMap<Monomial, BigRational>, PolynomialError> {
    let Some(first) = factors.next() else {
        return Ok(BTreeMap::from([(
            Monomial(vec![0; variables.len()].into_boxed_slice()),
            BigRational::one(),
        )]));
    };
    let mut result = first;
    while let Some(next) = factors.next() {
        symrs_core::check_cancelled()?;
        if result.len().saturating_mul(next.len()) < COMPACT_PRODUCT_WORK {
            result = multiply_term_maps_naive(&result, &next)?;
            continue;
        }
        // Once the support grows, retain the cleared product through every
        // remaining factor rather than rebuilding rational maps in between.
        let (mut product, mut denominator) = CompactPoly::from_terms(variables, &result);
        for terms in std::iter::once(next).chain(factors) {
            let (factor, divisor) = CompactPoly::from_terms(variables, &terms);
            product = product.mul(&factor)?;
            if !divisor.is_one() {
                denominator *= divisor;
            }
        }
        return Ok(product.into_scaled_polynomial(denominator).terms);
    }
    Ok(result)
}

fn multiply_term_maps_naive(
    left: &BTreeMap<Monomial, BigRational>,
    right: &BTreeMap<Monomial, BigRational>,
) -> Result<BTreeMap<Monomial, BigRational>, PolynomialError> {
    let mut terms = BTreeMap::new();
    for (left_monomial, left_coefficient) in left {
        for (right_monomial, right_coefficient) in right {
            let exponents = left_monomial
                .0
                .iter()
                .zip(right_monomial.0.iter())
                .map(|(a, b)| a.checked_add(*b).ok_or(PolynomialError::ExponentOverflow))
                .collect::<Result<Vec<_>, _>>()?;
            add_coefficient(
                &mut terms,
                Monomial(exponents.into_boxed_slice()),
                left_coefficient * right_coefficient,
            );
        }
    }
    Ok(terms)
}

pub(crate) fn union_variables(left: &[Symbol], right: &[Symbol]) -> Vec<Symbol> {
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

fn variable_indices(variables: &[Symbol]) -> HashMap<Symbol, usize> {
    variables
        .iter()
        .cloned()
        .enumerate()
        .map(|(index, symbol)| (symbol, index))
        .collect()
}

fn remap_terms(
    polynomial: &Polynomial,
    indices: &HashMap<Symbol, usize>,
) -> BTreeMap<Monomial, BigRational> {
    polynomial
        .terms
        .iter()
        .map(|(monomial, coefficient)| {
            let mut exponents = vec![0; indices.len()];
            for (symbol, exponent) in polynomial.variables.iter().zip(monomial.0.iter()) {
                exponents[indices[symbol]] = *exponent;
            }
            (Monomial(exponents.into_boxed_slice()), coefficient.clone())
        })
        .collect()
}

fn add_coefficient(
    terms: &mut BTreeMap<Monomial, BigRational>,
    monomial: Monomial,
    coefficient: BigRational,
) {
    if coefficient.is_zero() {
        return;
    }
    match terms.entry(monomial) {
        btree_map::Entry::Vacant(entry) => {
            entry.insert(coefficient);
        }
        btree_map::Entry::Occupied(mut entry) => {
            *entry.get_mut() += coefficient;
            if entry.get().is_zero() {
                entry.remove();
            }
        }
    }
}

/// Exact-size double-ended iterator over `(exponents, coefficient)` pairs of a [`Polynomial`].
#[derive(Clone, Debug)]
pub struct PolynomialTerms<'a>(btree_map::Iter<'a, Monomial, BigRational>);

impl<'a> Iterator for PolynomialTerms<'a> {
    type Item = (&'a [u32], &'a BigRational);

    fn next(&mut self) -> Option<Self::Item> {
        self.0
            .next()
            .map(|(monomial, coefficient)| (monomial.0.as_ref(), coefficient))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl DoubleEndedIterator for PolynomialTerms<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        self.0
            .next_back()
            .map(|(monomial, coefficient)| (monomial.0.as_ref(), coefficient))
    }
}

impl ExactSizeIterator for PolynomialTerms<'_> {}
impl FusedIterator for PolynomialTerms<'_> {}

impl<'a> IntoIterator for &'a Polynomial {
    type Item = (&'a [u32], &'a BigRational);
    type IntoIter = PolynomialTerms<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.terms()
    }
}

impl IntoIterator for Polynomial {
    type Item = (Box<[u32]>, BigRational);
    type IntoIter = std::iter::Map<
        btree_map::IntoIter<Monomial, BigRational>,
        fn((Monomial, BigRational)) -> (Box<[u32]>, BigRational),
    >;

    fn into_iter(self) -> Self::IntoIter {
        self.terms
            .into_iter()
            .map(|(monomial, coefficient)| (monomial.0, coefficient))
    }
}

impl Neg for &Polynomial {
    type Output = Polynomial;

    fn neg(self) -> Polynomial {
        Polynomial {
            variables: self.variables.clone(),
            terms: self
                .terms
                .iter()
                .map(|(monomial, coefficient)| (monomial.clone(), -coefficient))
                .collect(),
        }
    }
}

impl Neg for Polynomial {
    type Output = Polynomial;

    fn neg(mut self) -> Polynomial {
        for coefficient in self.terms.values_mut() {
            *coefficient = -std::mem::take(coefficient);
        }
        self
    }
}

impl Add<&Polynomial> for &Polynomial {
    type Output = Polynomial;

    fn add(self, rhs: &Polynomial) -> Polynomial {
        Polynomial::add(self, rhs)
    }
}

impl Add<Polynomial> for Polynomial {
    type Output = Polynomial;

    fn add(self, rhs: Polynomial) -> Polynomial {
        Polynomial::add(&self, &rhs)
    }
}

impl Add<&Polynomial> for Polynomial {
    type Output = Polynomial;

    fn add(self, rhs: &Polynomial) -> Polynomial {
        Polynomial::add(&self, rhs)
    }
}

impl Add<Polynomial> for &Polynomial {
    type Output = Polynomial;

    fn add(self, rhs: Polynomial) -> Polynomial {
        Polynomial::add(self, &rhs)
    }
}

impl Sub<&Polynomial> for &Polynomial {
    type Output = Polynomial;

    fn sub(self, rhs: &Polynomial) -> Polynomial {
        Polynomial::add(self, &-rhs)
    }
}

impl Sub<Polynomial> for Polynomial {
    type Output = Polynomial;

    fn sub(self, rhs: Polynomial) -> Polynomial {
        Polynomial::add(&self, &-rhs)
    }
}

impl Sub<&Polynomial> for Polynomial {
    type Output = Polynomial;

    fn sub(self, rhs: &Polynomial) -> Polynomial {
        Polynomial::add(&self, &-rhs)
    }
}

impl Sub<Polynomial> for &Polynomial {
    type Output = Polynomial;

    fn sub(self, rhs: Polynomial) -> Polynomial {
        Polynomial::add(self, &-rhs)
    }
}

impl AddAssign<&Polynomial> for Polynomial {
    fn add_assign(&mut self, rhs: &Polynomial) {
        *self = Polynomial::add(self, rhs);
    }
}

impl AddAssign<Polynomial> for Polynomial {
    fn add_assign(&mut self, rhs: Polynomial) {
        *self = Polynomial::add(self, &rhs);
    }
}

impl SubAssign<&Polynomial> for Polynomial {
    fn sub_assign(&mut self, rhs: &Polynomial) {
        *self = Polynomial::add(self, &-rhs);
    }
}

impl SubAssign<Polynomial> for Polynomial {
    fn sub_assign(&mut self, rhs: Polynomial) {
        *self = Polynomial::add(self, &-rhs);
    }
}

impl Sum<Polynomial> for Polynomial {
    fn sum<I: Iterator<Item = Polynomial>>(iter: I) -> Self {
        let polys: Vec<Polynomial> = iter.collect();
        if polys.is_empty() {
            return Polynomial::zero();
        }
        if polys.len() == 1 {
            return polys.into_iter().next().expect("single element");
        }
        sum_polynomials(polys.iter())
    }
}

impl<'a> Sum<&'a Polynomial> for Polynomial {
    fn sum<I: Iterator<Item = &'a Polynomial>>(iter: I) -> Self {
        let polys: Vec<&'a Polynomial> = iter.collect();
        if polys.is_empty() {
            return Polynomial::zero();
        }
        sum_polynomials(polys.into_iter())
    }
}

fn sum_polynomials<'a>(polys: impl Iterator<Item = &'a Polynomial> + Clone) -> Polynomial {
    let mut variables: Vec<Symbol> = Vec::new();
    for poly in polys.clone() {
        variables = union_variables(&variables, &poly.variables);
    }
    let indices = variable_indices(&variables);
    let mut terms = BTreeMap::new();
    for poly in polys {
        for (monomial, coefficient) in remap_terms(poly, &indices) {
            add_coefficient(&mut terms, monomial, coefficient);
        }
    }
    Polynomial { variables, terms }
}

impl Default for Polynomial {
    fn default() -> Self {
        Self::zero()
    }
}

impl std::fmt::Display for Polynomial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_expr())
    }
}

impl From<Polynomial> for Expr {
    fn from(polynomial: Polynomial) -> Self {
        polynomial.to_expr()
    }
}

impl From<&Polynomial> for Expr {
    fn from(polynomial: &Polynomial) -> Self {
        polynomial.to_expr()
    }
}

impl TryFrom<&Expr> for Polynomial {
    type Error = PolynomialError;

    fn try_from(expression: &Expr) -> Result<Self, Self::Error> {
        Self::from_expr(expression)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod expr_bridge_tests {
    use super::*;

    #[test]
    fn expanded_monomials_match_products_and_powers_of_sums() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sum = Expr::add([x.clone(), y.clone()]);
        let coefficient = Expr::rational(-5, 7).unwrap();
        let factored = Expr::add([
            Expr::pow(sum.clone(), 3).unwrap(),
            Expr::mul([coefficient.clone(), x.clone(), sum]),
            y.clone(),
            Expr::integer(9),
        ]);
        let x2 = Expr::pow(x.clone(), 2).unwrap();
        let y2 = Expr::pow(y.clone(), 2).unwrap();
        let xy = Expr::mul([coefficient.clone(), x.clone(), y.clone()]);
        let expanded = Expr::add([
            Expr::pow(x.clone(), 3).unwrap(),
            Expr::mul([Expr::integer(3), x2.clone(), y.clone()]),
            Expr::mul([Expr::integer(3), x, y2]),
            Expr::pow(y.clone(), 3).unwrap(),
            Expr::mul([coefficient, x2]),
            xy.clone(),
            y,
            Expr::integer(9),
        ]);
        let polynomial = Polynomial::from_expr(&expanded).unwrap();
        assert_eq!(polynomial.to_expr(), expanded);
        assert_eq!(Polynomial::from_expr(&factored).unwrap(), polynomial);
        assert_eq!(Polynomial::from_expr(&xy).unwrap().to_expr(), xy);
    }

    #[test]
    fn monomial_and_composite_powers_report_the_same_exponent_errors() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let max = Expr::pow(x.clone(), u32::MAX).unwrap();
        assert_eq!(Polynomial::from_expr(&max).unwrap().to_expr(), max);
        for base in [x.clone(), Expr::add([x, y.clone()])] {
            let power = Expr::pow(base.clone(), u64::from(u32::MAX) + 1).unwrap();
            let product = Expr::mul([power, y.clone()]);
            for expr in [product.clone(), Expr::add([product, Expr::integer(1)])] {
                assert_eq!(
                    Polynomial::from_expr(&expr),
                    Err(PolynomialError::ExponentOverflow)
                );
            }
            let inverse = Expr::pow(base, -1).unwrap();
            assert_eq!(
                Polynomial::from_expr(&inverse),
                Err(PolynomialError::DomainRestricted)
            );
            let unrestricted = inverse.without_conditions();
            assert_eq!(
                Polynomial::from_expr(&unrestricted),
                Err(PolynomialError::UnsupportedExpression(
                    unrestricted.to_string()
                ))
            );
        }
    }
}
