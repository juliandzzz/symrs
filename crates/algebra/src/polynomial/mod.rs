use std::{
    collections::{BTreeMap, HashMap, btree_map},
    iter::{FusedIterator, Sum},
    mem::size_of,
    ops::{Add, AddAssign, Neg, Sub, SubAssign},
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use thiserror::Error;

use crate::{Expr, ExprView, Symbol, free_symbols};

pub use crate::compact::{CompactPoly, PackedMonomial, SmallInt};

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
    /// Domain restrictions cannot be discarded when converting to a plain ring element.
    #[error("domain-restricted expressions are not plain polynomials")]
    DomainRestricted,
    /// The expression contains an operation outside the polynomial fragment.
    #[error("unsupported polynomial expression: {0}")]
    UnsupportedExpression(String),
    /// A monomial exponent exceeded the supported u32 range.
    #[error("polynomial monomial exponent overflow")]
    ExponentOverflow,
    /// Evaluation did not receive a value for a polynomial variable.
    #[error("no value supplied for symbol {0}")]
    MissingValue(String),
}

impl Polynomial {
    /// Converts an exact expression in the supported polynomial fragment.
    ///
    /// Supported nodes are rationals, symbols, sums, products, and nonnegative
    /// integer powers. Any domain condition is rejected rather than discarded.
    pub fn from_expr(expression: &Expr) -> Result<Self, PolynomialError> {
        if !expression.domain_conditions().is_empty() {
            return Err(PolynomialError::DomainRestricted);
        }
        let variables = free_symbols(expression).into_iter().collect::<Vec<_>>();
        let indices = variables
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect::<HashMap<_, _>>();
        let terms = Self::convert_node(expression, &variables, &indices)?;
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
        let variables = union_variables(&self.variables, &other.variables);
        let indices = variable_indices(&variables);
        let left = remap_terms(self, &indices);
        let right = remap_terms(other, &indices);
        if let Some(terms) = multiply_packed_integer_maps_fast(&left, &right) {
            return Ok(Self { variables, terms });
        }
        let terms = multiply_term_maps_naive(&left, &right)?;
        Ok(Self { variables, terms })
    }

    /// Evaluates the polynomial at exact integer values.
    ///
    /// # Errors
    /// Returns MissingValue if any variable has no supplied integer value.
    pub fn evaluate(
        &self,
        values: &HashMap<Symbol, BigInt>,
    ) -> Result<BigRational, PolynomialError> {
        let mut result = BigRational::zero();
        for (monomial, coefficient) in &self.terms {
            let mut term = coefficient.clone();
            for (symbol, exponent) in self.variables.iter().zip(monomial.0.iter()) {
                let value = values
                    .get(symbol)
                    .ok_or_else(|| PolynomialError::MissingValue(symbol.name().to_owned()))?;
                term *= BigRational::from_integer(value.pow(*exponent));
            }
            result += term;
        }
        Ok(result)
    }

    /// Converts this sparse polynomial back to a canonical expression.
    pub fn to_expr(&self) -> Expr {
        self.into_iter()
            .map(|(exponents, coefficient)| {
                let powers = self
                    .variables
                    .iter()
                    .zip(exponents)
                    .filter(|&(_, &exponent)| exponent > 0)
                    .map(|(symbol, &exponent)| {
                        Expr::pow(Expr::symbol(symbol.name()), BigInt::from(exponent))
                            .expect("nonnegative symbol power is defined")
                    });
                std::iter::once(Expr::from_normalized_rational(coefficient.clone()))
                    .chain(powers)
                    .product::<Expr>()
            })
            .sum()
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

    fn convert_node(
        expression: &Expr,
        variables: &[Symbol],
        indices: &HashMap<Symbol, usize>,
    ) -> Result<BTreeMap<Monomial, BigRational>, PolynomialError> {
        match expression.view() {
            ExprView::Rational(value) => {
                let mut result = BTreeMap::new();
                if !value.is_zero() {
                    result.insert(
                        Monomial(vec![0; variables.len()].into_boxed_slice()),
                        value.clone(),
                    );
                }
                Ok(result)
            }
            ExprView::Symbol(symbol) => {
                let mut exponents = vec![0; variables.len()];
                exponents[indices[symbol]] = 1;
                Ok(BTreeMap::from([(
                    Monomial(exponents.into_boxed_slice()),
                    BigRational::one(),
                )]))
            }
            ExprView::Add(terms) => {
                let mut result = BTreeMap::new();
                for term in terms {
                    for (monomial, coefficient) in Self::convert_node(term, variables, indices)? {
                        add_coefficient(&mut result, monomial, coefficient);
                    }
                }
                Ok(result)
            }
            ExprView::Mul(factors) => {
                let mut result = BTreeMap::from([(
                    Monomial(vec![0; variables.len()].into_boxed_slice()),
                    BigRational::one(),
                )]);
                for factor in factors {
                    let next = Self::convert_node(factor, variables, indices)?;
                    result = multiply_maps(result, next)?;
                }
                Ok(result)
            }
            ExprView::Pow { base, exponent } => {
                let exponent = exponent.to_u32().ok_or_else(|| {
                    if exponent.sign() == num_bigint::Sign::Minus {
                        PolynomialError::UnsupportedExpression(expression.to_string())
                    } else {
                        PolynomialError::ExponentOverflow
                    }
                })?;
                let mut result = BTreeMap::from([(
                    Monomial(vec![0; variables.len()].into_boxed_slice()),
                    BigRational::one(),
                )]);
                let mut power = Self::convert_node(base, variables, indices)?;
                let mut remaining = exponent;
                while remaining > 0 {
                    if remaining & 1 == 1 {
                        result = multiply_maps(result, power.clone())?;
                    }
                    remaining >>= 1;
                    if remaining > 0 {
                        power = multiply_maps(power.clone(), power)?;
                    }
                }
                Ok(result)
            }
            ExprView::Function { .. } => Err(PolynomialError::UnsupportedExpression(
                expression.to_string(),
            )),
            ExprView::RationalPow { .. } => Err(PolynomialError::UnsupportedExpression(
                expression.to_string(),
            )),
        }
    }
}

// Bound denominator clearing; larger or otherwise unsafe inputs use the exact generic path.
const MAX_PACKED_DENOMINATOR_BITS: u64 = 64;

fn multiply_packed_integer_maps_fast(
    left: &BTreeMap<Monomial, BigRational>,
    right: &BTreeMap<Monomial, BigRational>,
) -> Option<BTreeMap<Monomial, BigRational>> {
    if left.is_empty() || right.is_empty() {
        return Some(BTreeMap::new());
    }
    let common_denominator = |terms: &BTreeMap<Monomial, BigRational>| -> Option<BigInt> {
        let mut common = BigInt::one();
        for coefficient in terms.values() {
            let denominator = coefficient.denom();
            if denominator.bits() > MAX_PACKED_DENOMINATOR_BITS {
                return None;
            }
            let divisor = positive_gcd(&common, denominator);
            common = (common / divisor) * denominator;
            if common.bits() > MAX_PACKED_DENOMINATOR_BITS {
                return None;
            }
        }
        Some(common)
    };
    let left_denominator = common_denominator(left)?;
    let right_denominator = common_denominator(right)?;

    let variable_count = left.first_key_value()?.0.0.len();
    let mut left_max = vec![0u32; variable_count];
    let mut right_max = vec![0u32; variable_count];
    for monomial in left.keys() {
        for (maximum, exponent) in left_max.iter_mut().zip(monomial.0.iter()) {
            *maximum = (*maximum).max(*exponent);
        }
    }
    for monomial in right.keys() {
        for (maximum, exponent) in right_max.iter_mut().zip(monomial.0.iter()) {
            *maximum = (*maximum).max(*exponent);
        }
    }

    let mut shifts = Vec::with_capacity(variable_count);
    let mut widths = Vec::with_capacity(variable_count);
    let mut next_shift = 0u32;
    for (left_degree, right_degree) in left_max.iter().zip(&right_max) {
        let maximum = left_degree.checked_add(*right_degree)?;
        let width = (u32::BITS - maximum.leading_zeros()).max(1);
        next_shift = next_shift.checked_add(width)?;
        if next_shift > u128::BITS {
            return None;
        }
        shifts.push(next_shift - width);
        widths.push(width);
    }

    let pack_terms = |terms: &BTreeMap<Monomial, BigRational>, denominator: &BigInt| {
        let mut coefficient_bits = 0u64;
        let mut packed_terms = Vec::with_capacity(terms.len());
        for (monomial, coefficient) in terms {
            let integer = coefficient.numer() * (denominator / coefficient.denom());
            coefficient_bits = coefficient_bits.max(integer.bits());
            let value = integer.to_i128()?;
            let packed = monomial
                .0
                .iter()
                .zip(&shifts)
                .fold(0u128, |key, (exponent, shift)| {
                    key | (u128::from(*exponent) << shift)
                });
            packed_terms.push((packed, value));
        }
        Some((packed_terms, coefficient_bits))
    };
    let (left_terms, left_bits) = pack_terms(left, &left_denominator)?;
    let (right_terms, right_bits) = pack_terms(right, &right_denominator)?;
    // At most min(|left|, |right|) products contribute to one coefficient.
    // This conservative bound makes every i128 multiply and accumulation exact.
    let multiplicity = left.len().min(right.len());
    let multiplicity_bits = usize::BITS - multiplicity.saturating_sub(1).leading_zeros();
    if left_bits + right_bits + u64::from(multiplicity_bits) > 126 {
        return None;
    }

    let pair_count = left_terms.len().checked_mul(right_terms.len())?;
    let initial_capacity = pair_count.min(
        left_terms
            .len()
            .saturating_add(right_terms.len())
            .saturating_mul(8),
    );
    let mut coefficients = HashMap::<u128, i128>::with_capacity(initial_capacity);
    for (left_key, left_coefficient) in &left_terms {
        for (right_key, right_coefficient) in &right_terms {
            let product = left_coefficient.checked_mul(*right_coefficient)?;
            let entry = coefficients.entry(*left_key + *right_key).or_default();
            *entry = entry.checked_add(product)?;
        }
    }

    let output_denominator = &left_denominator * &right_denominator;
    let mut result = BTreeMap::new();
    for (packed, coefficient) in coefficients {
        if coefficient == 0 {
            continue;
        }
        let exponents = shifts
            .iter()
            .zip(&widths)
            .map(|(shift, width)| ((packed >> shift) & ((1u128 << width) - 1)) as u32)
            .collect::<Vec<_>>();
        result.insert(
            Monomial(exponents.into_boxed_slice()),
            BigRational::new(BigInt::from(coefficient), output_denominator.clone()),
        );
    }
    Some(result)
}

fn positive_gcd(left: &BigInt, right: &BigInt) -> BigInt {
    let mut left = left.clone();
    let mut right = right.clone();
    while !right.is_zero() {
        let remainder = &left % &right;
        left = right;
        right = remainder;
    }
    left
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

fn union_variables(left: &[Symbol], right: &[Symbol]) -> Vec<Symbol> {
    let mut variables = left.iter().chain(right).cloned().collect::<Vec<_>>();
    variables.sort_unstable();
    variables.dedup();
    variables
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
    let entry = terms
        .entry(monomial.clone())
        .or_insert_with(BigRational::zero);
    *entry += coefficient;
    if entry.is_zero() {
        terms.remove(&monomial);
    }
}

fn multiply_maps(
    left: BTreeMap<Monomial, BigRational>,
    right: BTreeMap<Monomial, BigRational>,
) -> Result<BTreeMap<Monomial, BigRational>, PolynomialError> {
    if let Some(result) = multiply_packed_integer_maps_fast(&left, &right) {
        return Ok(result);
    }
    let mut result = BTreeMap::new();
    for (a, ca) in &left {
        for (b, cb) in &right {
            let exponents =
                a.0.iter()
                    .zip(b.0.iter())
                    .map(|(x, y)| x.checked_add(*y).ok_or(PolynomialError::ExponentOverflow))
                    .collect::<Result<Vec<_>, _>>()?;
            add_coefficient(&mut result, Monomial(exponents.into_boxed_slice()), ca * cb);
        }
    }
    Ok(result)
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
            *coefficient = -std::mem::replace(coefficient, BigRational::zero());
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
