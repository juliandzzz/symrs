use super::conditions::condition_arguments;
use super::{IntegrationReductionLimits, IntegrationReductionResource, ReductionCheckError};
use crate::math::RationalFunctionError;
use crate::polynomial::Monomial;
use crate::{Expr, ExprView, Polynomial, RationalFunction, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use std::collections::{BTreeMap, BTreeSet, HashSet};

pub(super) struct WorkBudget {
    remaining: usize,
}

impl WorkBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self { remaining: limit }
    }
    pub(super) fn work_used(&self, initial_limit: usize) -> usize {
        initial_limit.saturating_sub(self.remaining)
    }
    pub(super) fn consume(&mut self, amount: usize) -> Result<(), ReductionCheckError> {
        if amount > self.remaining {
            return Err(ReductionCheckError::ResourceExhausted(
                IntegrationReductionResource::Work,
            ));
        }
        self.remaining -= amount;
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct LogAtom {
    function: String,
    argument: Expr,
}

pub(super) const MAX_RADICAL_GENERATORS: usize = 8;

/// Exact placeholder variables for positive rational square roots in one check.
///
/// Every generator represents the positive square root of a prime integer. The
/// quotient relation r_p^2 = p is applied only when comparing polynomial
/// numerators and denominators, so unsupported radicals never become free
/// symbolic coefficients in an accepted identity.
pub(super) struct RadicalContext {
    used_names: BTreeSet<String>,
    prime_symbols: BTreeMap<u64, Symbol>,
    prime_by_symbol: BTreeMap<Symbol, u64>,
    square_roots: BTreeMap<BigRational, (BigRational, Vec<u64>)>,
}

impl RadicalContext {
    pub(super) fn from_expressions(expressions: &[Expr], additional: &Expr) -> Self {
        let mut pending = expressions.to_vec();
        pending.push(additional.clone());
        let mut visited = HashSet::new();
        let mut used_names = BTreeSet::new();
        while let Some(node) = pending.pop() {
            if !visited.insert(node.clone()) {
                continue;
            }
            if let ExprView::Symbol(symbol) = node.view() {
                used_names.insert(symbol.name().to_owned());
            }
            pending.extend(node.children().iter().cloned());
            for condition in node.domain_conditions() {
                pending.extend(condition_arguments(std::slice::from_ref(condition)));
            }
        }
        Self {
            used_names,
            prime_symbols: BTreeMap::new(),
            prime_by_symbol: BTreeMap::new(),
            square_roots: BTreeMap::new(),
        }
    }

    fn square_root_components(
        &mut self,
        value: &BigRational,
        budget: &mut WorkBudget,
    ) -> Result<(BigRational, Vec<u64>), ReductionCheckError> {
        if let Some(components) = self.square_roots.get(value) {
            return Ok(components.clone());
        }
        if !value.is_positive() {
            return Err(ReductionCheckError::UnsupportedVerification);
        }

        // sqrt(n/d) = sqrt(n*d) / d. Factorization is exact and bounded by
        // the checker work budget; larger radicands fail closed.
        let scaled = value.numer() * value.denom();
        let Some(mut remaining) = scaled.to_u64() else {
            return Err(ReductionCheckError::UnsupportedVerification);
        };
        let mut square_factor = BigInt::one();
        let mut primes = Vec::new();
        let mut factor = 2_u64;
        while factor <= remaining / factor {
            budget.consume(1)?;
            let mut multiplicity = 0_u32;
            while remaining % factor == 0 {
                budget.consume(1)?;
                remaining /= factor;
                multiplicity += 1;
            }
            if multiplicity / 2 > 0 {
                square_factor *= BigInt::from(factor).pow(multiplicity / 2);
            }
            if multiplicity % 2 == 1 {
                primes.push(factor);
            }
            factor = if factor == 2 { 3 } else { factor + 2 };
        }
        if remaining > 1 {
            primes.push(remaining);
        }
        if primes.len() > MAX_RADICAL_GENERATORS {
            return Err(ReductionCheckError::UnsupportedVerification);
        }

        let components = (
            BigRational::new(square_factor, value.denom().clone()),
            primes,
        );
        self.square_roots.insert(value.clone(), components.clone());
        Ok(components)
    }

    fn symbol_for_prime(&mut self, prime: u64) -> Result<Symbol, ReductionCheckError> {
        if let Some(symbol) = self.prime_symbols.get(&prime) {
            return Ok(symbol.clone());
        }
        if self.prime_symbols.len() >= MAX_RADICAL_GENERATORS {
            return Err(ReductionCheckError::UnsupportedVerification);
        }

        let stem = format!("__symrs_native_sqrt_{prime}");
        let mut name = stem.clone();
        let mut suffix = 0_u32;
        while self.used_names.contains(&name) {
            suffix += 1;
            name = format!("{stem}_{suffix}");
        }
        self.used_names.insert(name.clone());
        let symbol = Symbol::new(name);
        self.prime_symbols.insert(prime, symbol.clone());
        self.prime_by_symbol.insert(symbol.clone(), prime);
        Ok(symbol)
    }

    fn reduce_polynomial(
        &self,
        polynomial: &Polynomial,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<Polynomial, ReductionCheckError> {
        if self.prime_by_symbol.is_empty() {
            return Ok(polynomial.clone());
        }

        let mut terms = BTreeMap::<Monomial, BigRational>::new();
        for (exponents, coefficient) in polynomial.terms() {
            budget.consume(1)?;
            let mut reduced_exponents = exponents.to_vec();
            let mut reduced_coefficient = coefficient.clone();
            for (index, variable) in polynomial.variables().iter().enumerate() {
                let Some(prime) = self.prime_by_symbol.get(variable) else {
                    continue;
                };
                let exponent = exponents[index];
                if exponent > limits.max_integer_power.saturating_mul(2) {
                    return Err(ReductionCheckError::ResourceExhausted(
                        IntegrationReductionResource::IntegerPower,
                    ));
                }
                if exponent / 2 > 0 {
                    reduced_coefficient *=
                        BigRational::from_integer(BigInt::from(*prime).pow(exponent / 2));
                }
                reduced_exponents[index] = exponent % 2;
            }
            let monomial = Monomial(reduced_exponents.into_boxed_slice());
            let updated =
                terms.remove(&monomial).unwrap_or_else(BigRational::zero) + reduced_coefficient;
            if !updated.is_zero() {
                terms.insert(monomial, updated);
            }
        }
        Ok(Polynomial {
            variables: polynomial.variables().to_vec(),
            terms,
        })
    }
}

pub(super) fn is_supported_constant_rational_power(base: &Expr, exponent: &BigRational) -> bool {
    exponent.denom() == &BigInt::from(2)
        && matches!(base.view(), ExprView::Rational(value) if value.is_positive())
}

pub(super) fn normalize_constant_rational_power(
    base: &Expr,
    exponent: &BigRational,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
    radical_context: &mut RadicalContext,
) -> Result<RationalFunction, ReductionCheckError> {
    let ExprView::Rational(value) = base.view() else {
        return Err(ReductionCheckError::UnsupportedVerification);
    };
    if !is_supported_constant_rational_power(base, exponent) {
        return Err(ReductionCheckError::UnsupportedVerification);
    }

    let two = BigInt::from(2);
    let integer_part = exponent.numer() / &two;
    let remainder = exponent.numer() % &two;
    let rational_part = rational_power(
        &RationalFunction::from_rational(value.clone()),
        &integer_part,
        limits,
        budget,
    )?;
    if remainder.is_zero() {
        return Ok(rational_part);
    }

    let (scale, primes) = radical_context.square_root_components(value, budget)?;
    let mut root = RationalFunction::from_rational(scale);
    for prime in primes {
        let symbol = radical_context.symbol_for_prime(prime)?;
        root = rational_multiply(&root, &RationalFunction::variable(symbol), limits, budget)?;
    }
    if remainder.is_negative() {
        root = rational_divide(&RationalFunction::one(), &root, limits, budget)?;
    }
    rational_multiply(&rational_part, &root, limits, budget)
}

pub(super) fn rational_function_is_zero_over_radicals(
    value: &RationalFunction,
    radical_context: &RadicalContext,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
) -> Result<bool, ReductionCheckError> {
    let denominator = radical_context.reduce_polynomial(value.denominator(), limits, budget)?;
    if denominator.is_zero() {
        return Err(ReductionCheckError::UnsupportedVerification);
    }
    Ok(radical_context
        .reduce_polynomial(value.numerator(), limits, budget)?
        .is_zero())
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(super) struct LogPolynomial {
    terms: BTreeMap<Vec<LogAtom>, RationalFunction>,
}

impl LogPolynomial {
    fn zero() -> Self {
        Self::default()
    }
    fn one() -> Self {
        Self::from_rational_function(RationalFunction::one())
    }
    fn from_rational_function(value: RationalFunction) -> Self {
        if value.is_zero() {
            return Self::zero();
        }
        Self {
            terms: BTreeMap::from([(Vec::new(), value)]),
        }
    }
    pub(super) fn rational_part(&self) -> Option<&RationalFunction> {
        if self.terms.len() != 1 {
            return None;
        }
        self.terms.get(&Vec::new())
    }
    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub(super) fn is_zero_over_radicals(
        &self,
        radical_context: &RadicalContext,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<bool, ReductionCheckError> {
        for coefficient in self.terms.values() {
            if !rational_function_is_zero_over_radicals(
                coefficient,
                radical_context,
                limits,
                budget,
            )? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn add(
        &self,
        other: &Self,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<Self, ReductionCheckError> {
        let mut terms = self.terms.clone();
        for (monomial, coefficient) in &other.terms {
            budget.consume(1)?;
            let updated = if let Some(current) = terms.get(monomial) {
                rational_add(current, coefficient, limits, budget)?
            } else {
                coefficient.clone()
            };
            if updated.is_zero() {
                terms.remove(monomial);
            } else {
                terms.insert(monomial.clone(), updated);
            }
            check_log_term_count(terms.len(), limits)?;
        }
        Ok(Self { terms })
    }
    pub(super) fn subtract(
        &self,
        other: &Self,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<Self, ReductionCheckError> {
        self.add(&other.negate(), limits, budget)
    }
    fn negate(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(m, c)| (m.clone(), c.neg()))
                .collect(),
        }
    }
    pub(super) fn scale(
        &self,
        scale: &RationalFunction,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<Self, ReductionCheckError> {
        if scale.is_zero() || self.is_zero() {
            return Ok(Self::zero());
        }
        let mut terms = BTreeMap::new();
        for (monomial, coefficient) in &self.terms {
            let value = rational_multiply(coefficient, scale, limits, budget)?;
            if !value.is_zero() {
                terms.insert(monomial.clone(), value);
            }
        }
        check_log_term_count(terms.len(), limits)?;
        Ok(Self { terms })
    }
    fn multiply(
        &self,
        other: &Self,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<Self, ReductionCheckError> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero());
        }
        let mut terms = BTreeMap::<Vec<LogAtom>, RationalFunction>::new();
        for (left_monomial, left_coefficient) in &self.terms {
            for (right_monomial, right_coefficient) in &other.terms {
                budget.consume(1)?;
                let monomial = merge_monomials(left_monomial, right_monomial);
                let coefficient =
                    rational_multiply(left_coefficient, right_coefficient, limits, budget)?;
                let updated = if let Some(existing) = terms.get(&monomial) {
                    rational_add(existing, &coefficient, limits, budget)?
                } else {
                    coefficient
                };
                if updated.is_zero() {
                    terms.remove(&monomial);
                } else {
                    terms.insert(monomial, updated);
                }
                check_log_term_count(terms.len(), limits)?;
            }
        }
        Ok(Self { terms })
    }
    fn power(
        &self,
        exponent: u32,
        limits: IntegrationReductionLimits,
        budget: &mut WorkBudget,
    ) -> Result<Self, ReductionCheckError> {
        let mut exponent = exponent;
        let mut result = Self::one();
        let mut base = self.clone();
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = result.multiply(&base, limits, budget)?;
            }
            exponent >>= 1;
            if exponent > 0 {
                base = base.multiply(&base, limits, budget)?;
            }
        }
        Ok(result)
    }
}

pub(super) fn normalize_expression(
    expression: &Expr,
    depth: usize,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
    radical_context: &mut RadicalContext,
) -> Result<LogPolynomial, ReductionCheckError> {
    if depth > limits.max_expression_depth {
        return Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::ExpressionDepth,
        ));
    }
    budget.consume(1)?;
    let normalized = match expression.view() {
        ExprView::Rational(value) => {
            LogPolynomial::from_rational_function(RationalFunction::from_rational(value.clone()))
        }
        ExprView::Symbol(symbol) => {
            LogPolynomial::from_rational_function(RationalFunction::variable(symbol.clone()))
        }
        ExprView::Add(terms) => {
            let mut result = LogPolynomial::zero();
            for term in terms {
                result = result.add(
                    &normalize_expression(term, depth + 1, limits, budget, radical_context)?,
                    limits,
                    budget,
                )?;
            }
            result
        }
        ExprView::Mul(factors) => {
            let mut result = LogPolynomial::one();
            for factor in factors {
                result = result.multiply(
                    &normalize_expression(factor, depth + 1, limits, budget, radical_context)?,
                    limits,
                    budget,
                )?;
            }
            result
        }
        ExprView::Pow { base, exponent } => {
            let magnitude =
                exponent
                    .abs()
                    .to_u32()
                    .ok_or(ReductionCheckError::ResourceExhausted(
                        IntegrationReductionResource::IntegerPower,
                    ))?;
            if magnitude > limits.max_integer_power {
                return Err(ReductionCheckError::ResourceExhausted(
                    IntegrationReductionResource::IntegerPower,
                ));
            }
            let normalized_base =
                normalize_expression(base, depth + 1, limits, budget, radical_context)?;
            if let Some(coefficient) = normalized_base.rational_part() {
                if exponent.is_negative()
                    && rational_function_is_zero_over_radicals(
                        coefficient,
                        radical_context,
                        limits,
                        budget,
                    )?
                {
                    return Err(ReductionCheckError::UnsupportedVerification);
                }
                LogPolynomial::from_rational_function(rational_power(
                    coefficient,
                    exponent,
                    limits,
                    budget,
                )?)
            } else {
                if exponent.is_negative() {
                    return Err(ReductionCheckError::UnsupportedVerification);
                }
                normalized_base.power(magnitude, limits, budget)?
            }
        }
        ExprView::RationalPow { base, exponent } => LogPolynomial::from_rational_function(
            normalize_constant_rational_power(base, exponent, limits, budget, radical_context)?,
        ),
        ExprView::Function { function, args } => {
            if !matches!(function.name(), "log" | "log_abs") || args.len() != 1 {
                return Err(ReductionCheckError::UnsupportedVerification);
            }
            let argument =
                normalize_expression(&args[0], depth + 1, limits, budget, radical_context)?;
            if argument.rational_part().is_none() {
                return Err(ReductionCheckError::UnsupportedVerification);
            }
            let atom = LogAtom {
                function: function.name().to_owned(),
                argument: args[0].clone(),
            };
            LogPolynomial {
                terms: BTreeMap::from([(vec![atom], RationalFunction::one())]),
            }
        }
    };
    check_log_term_count(normalized.terms.len(), limits)?;
    for coefficient in normalized.terms.values() {
        check_rational_function_size(coefficient, limits)?;
    }
    Ok(normalized)
}

pub(super) fn merge_monomials(left: &[LogAtom], right: &[LogAtom]) -> Vec<LogAtom> {
    let mut result = Vec::with_capacity(left.len() + right.len());
    let (mut left_index, mut right_index) = (0, 0);
    while left_index < left.len() && right_index < right.len() {
        if left[left_index] <= right[right_index] {
            result.push(left[left_index].clone());
            left_index += 1;
        } else {
            result.push(right[right_index].clone());
            right_index += 1;
        }
    }
    result.extend_from_slice(&left[left_index..]);
    result.extend_from_slice(&right[right_index..]);
    result
}

pub(super) fn rational_power(
    value: &RationalFunction,
    exponent: &BigInt,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
) -> Result<RationalFunction, ReductionCheckError> {
    let magnitude = exponent
        .abs()
        .to_u32()
        .ok_or(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::IntegerPower,
        ))?;
    if magnitude > limits.max_integer_power {
        return Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::IntegerPower,
        ));
    }
    let mut power = magnitude;
    let mut result = RationalFunction::one();
    let mut base = value.clone();
    while power > 0 {
        if power & 1 == 1 {
            result = rational_multiply(&result, &base, limits, budget)?;
        }
        power >>= 1;
        if power > 0 {
            base = rational_multiply(&base, &base, limits, budget)?;
        }
    }
    if exponent.is_negative() {
        result.reciprocal().map_err(map_rational_function_error)
    } else {
        Ok(result)
    }
}

pub(super) fn rational_add(
    left: &RationalFunction,
    right: &RationalFunction,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
) -> Result<RationalFunction, ReductionCheckError> {
    let products = polynomial_product_cost(
        left.numerator().term_count(),
        right.denominator().term_count(),
    )
    .saturating_add(polynomial_product_cost(
        right.numerator().term_count(),
        left.denominator().term_count(),
    ))
    .saturating_add(polynomial_product_cost(
        left.denominator().term_count(),
        right.denominator().term_count(),
    ));
    budget.consume(products.max(1))?;
    let result = left.add(right).map_err(map_rational_function_error)?;
    check_rational_function_size(&result, limits)?;
    Ok(result)
}

pub(super) fn rational_multiply(
    left: &RationalFunction,
    right: &RationalFunction,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
) -> Result<RationalFunction, ReductionCheckError> {
    let products = polynomial_product_cost(
        left.numerator().term_count(),
        right.numerator().term_count(),
    )
    .saturating_add(polynomial_product_cost(
        left.denominator().term_count(),
        right.denominator().term_count(),
    ));
    budget.consume(products.max(1))?;
    let result = left.mul(right).map_err(map_rational_function_error)?;
    check_rational_function_size(&result, limits)?;
    Ok(result)
}

pub(super) fn rational_divide(
    left: &RationalFunction,
    right: &RationalFunction,
    limits: IntegrationReductionLimits,
    budget: &mut WorkBudget,
) -> Result<RationalFunction, ReductionCheckError> {
    if right.is_zero() {
        return Err(ReductionCheckError::UnsupportedVerification);
    }
    let products = polynomial_product_cost(
        left.numerator().term_count(),
        right.denominator().term_count(),
    )
    .saturating_add(polynomial_product_cost(
        left.denominator().term_count(),
        right.numerator().term_count(),
    ));
    budget.consume(products.max(1))?;
    let result = left.div(right).map_err(map_rational_function_error)?;
    check_rational_function_size(&result, limits)?;
    Ok(result)
}

pub(super) fn polynomial_product_cost(left: usize, right: usize) -> usize {
    left.saturating_mul(right)
}

pub(super) fn check_rational_function_size(
    value: &RationalFunction,
    limits: IntegrationReductionLimits,
) -> Result<(), ReductionCheckError> {
    if value.numerator().term_count() > limits.max_rational_function_terms
        || value.denominator().term_count() > limits.max_rational_function_terms
    {
        return Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::RationalFunctionTerms,
        ));
    }
    Ok(())
}

pub(super) fn check_log_term_count(
    count: usize,
    limits: IntegrationReductionLimits,
) -> Result<(), ReductionCheckError> {
    if count > limits.max_logarithm_polynomial_terms {
        Err(ReductionCheckError::ResourceExhausted(
            IntegrationReductionResource::LogarithmPolynomialTerms,
        ))
    } else {
        Ok(())
    }
}

fn map_rational_function_error(error: RationalFunctionError) -> ReductionCheckError {
    match error {
        RationalFunctionError::ExponentOverflow => {
            ReductionCheckError::ResourceExhausted(IntegrationReductionResource::IntegerPower)
        }
        _ => ReductionCheckError::UnsupportedVerification,
    }
}
