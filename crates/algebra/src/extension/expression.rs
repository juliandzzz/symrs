use std::collections::{BTreeMap, btree_map::Entry};

use num_traits::ToPrimitive;

use super::{
    AlgExtElem, AlgebraicExtension, ExtPoly, ExtensionError, factor_over_extension_with_limits,
    merge_extensions_with_limits,
};
use crate::factorization::FactorizationLimits;
use crate::{Expr, ExprView, Symbol};

// Mixed-radix encoding consumes at least one bit per active variable.
const MAX_VARIABLES: usize = usize::BITS as usize;
const MAX_EXPRESSION_DEPTH: usize = 128;
const MAX_WORK: usize = 16_777_216;

/// Factors a polynomial expression over the compositum of the supplied fields.
///
/// Generator expressions are recognized by exact structural equality; other
/// symbols are indeterminates. With no extensions, coefficients are rational.
/// The result may use the compositum generator to write its coefficients.
///
/// # Errors
///
/// Rejects guarded or nonpolynomial inputs. Returns a resource error when
/// bounded expansion, image factorization, or exact recombination cannot finish.
pub fn factor_expr_over_extension(
    expr: &Expr,
    extensions: &[AlgebraicExtension],
) -> Result<Expr, ExtensionError> {
    factor_expr_over_extension_with_limits(expr, extensions, FactorizationLimits::default())
}

/// As [`factor_expr_over_extension`], using the supplied limits for the
/// compositum, encoded polynomial and its Trager factorizations.
pub fn factor_expr_over_extension_with_limits(
    expr: &Expr,
    extensions: &[AlgebraicExtension],
    limits: FactorizationLimits,
) -> Result<Expr, ExtensionError> {
    let (field, _) = merge_extensions_with_limits(extensions, limits)?;
    let mut work = Work::new(limits);
    let mut parser = PolynomialParser {
        field: &field,
        variables: Vec::new(),
    };
    let input = parser.parse(expr, 0, &mut work)?;
    if let Some(constant) = input.constant_value(&field) {
        return Ok(constant.to_expr());
    }

    let chart = Chart::new([&input]);
    let image = chart.encode(&input, &field, &work)?;
    let factored = factor_over_extension_with_limits(&image, limits)?;
    let unit = factored.unit();
    let mut remaining = input.scale(&unit.inverse()?, &work)?;
    let mut available: Vec<_> = factored.factors().iter().map(|(_, m)| *m).collect();
    let mut factors = Vec::new();

    while let Some(Split {
        factor,
        quotient,
        selected,
    }) = chart.find_divisor(
        &remaining,
        factored.factors(),
        &available,
        &field,
        &mut work,
    )? {
        factors.push(factor);
        remaining = quotient;
        for (capacity, count) in available.iter_mut().zip(selected) {
            *capacity -= count;
        }
    }
    factors.push(remaining);

    let reconstructed = factors
        .iter()
        .try_fold(Sparse::constant(unit.clone(), &work)?, |product, factor| {
            product.mul(factor, &mut work)
        })?;
    if reconstructed != input {
        return Err(ExtensionError::CertificationFailed);
    }
    Ok(Expr::mul(
        std::iter::once(unit.to_expr()).chain(
            factors
                .iter()
                .map(|factor| factor.to_expr(&parser.variables)),
        ),
    ))
}

/// Computes the monic GCD of two univariate expressions over the supplied extension fields.
///
/// Returns an error for multivariate or nonpolynomial inputs and when the
/// bounded algebraic polynomial parser or coefficient arithmetic is exhausted.
pub fn gcd_expr_over_extension(
    left: &Expr,
    right: &Expr,
    extensions: &[AlgebraicExtension],
) -> Result<Expr, ExtensionError> {
    gcd_expr_over_extension_with_limits(left, right, extensions, FactorizationLimits::default())
}

/// As [`gcd_expr_over_extension`], with explicit compositum and image bounds.
pub fn gcd_expr_over_extension_with_limits(
    left: &Expr,
    right: &Expr,
    extensions: &[AlgebraicExtension],
    limits: FactorizationLimits,
) -> Result<Expr, ExtensionError> {
    let (field, _) = merge_extensions_with_limits(extensions, limits)?;
    let mut work = Work::new(limits);
    let mut parser = PolynomialParser {
        field: &field,
        variables: Vec::new(),
    };
    let left = parser.parse(left, 0, &mut work)?;
    let right = parser.parse(right, 0, &mut work)?;
    let chart = Chart::new([&left, &right]);
    if chart.0.len() > 1 {
        return Err(ExtensionError::MultivariateGcd);
    }
    let left = chart.encode(&left, &field, &work)?;
    let right = chart.encode(&right, &field, &work)?;
    let gcd = left.gcd(&right)?;
    Ok(chart.decode(&gcd, &work)?.to_expr(&parser.variables))
}

/// Converts a condition-free expression to a reduced numerator and monic
/// denominator in `field(variable)`. Only `variable` may occur as an
/// indeterminate: other symbols must be part of a recognized field label.
///
/// # Errors
/// Rejects unsupported nodes, division by a zero field element or polynomial,
/// and expansions that exceed the deterministic degree or arithmetic bounds.
pub fn rational_expr_over_extension(
    expression: &Expr,
    variable: &Symbol,
    field: &AlgebraicExtension,
) -> Result<(ExtPoly, ExtPoly), ExtensionError> {
    rational_expr_over_extension_with_limits(
        expression,
        variable,
        field,
        FactorizationLimits::default(),
    )
}

/// As [`rational_expr_over_extension`], checking numerator and denominator
/// degrees and coefficient heights against the supplied bounds.
pub fn rational_expr_over_extension_with_limits(
    expression: &Expr,
    variable: &Symbol,
    field: &AlgebraicExtension,
    limits: FactorizationLimits,
) -> Result<(ExtPoly, ExtPoly), ExtensionError> {
    if field
        .named_element(&Expr::symbol(variable.name()))
        .is_some()
    {
        return Err(ExtensionError::AmbiguousEmbedding);
    }
    let mut parser = RationalParser { field, variable };
    let mut work = Work::new(limits);
    let value = parser.parse(expression, 0, &mut work)?;
    work.check_fraction(&value)?;
    Ok((value.numerator, value.denominator))
}

struct Work {
    remaining: usize,
    limits: FactorizationLimits,
}

impl Work {
    fn new(limits: FactorizationLimits) -> Self {
        Self {
            remaining: MAX_WORK,
            limits,
        }
    }

    fn check_coefficient(&self, value: &AlgExtElem) -> Result<(), ExtensionError> {
        if value.coefficient_bits() > self.limits.max_coefficient_bits {
            return Err(ExtensionError::ResourceLimit);
        }
        Ok(())
    }

    fn check_fraction(&self, value: &ExtensionFraction) -> Result<(), ExtensionError> {
        for polynomial in [&value.numerator, &value.denominator] {
            if polynomial.degree() > Some(self.limits.max_degree)
                || polynomial.coefficient_bits() > self.limits.max_coefficient_bits
            {
                return Err(ExtensionError::ResourceLimit);
            }
        }
        Ok(())
    }

    fn spend(&mut self, amount: usize) -> Result<(), ExtensionError> {
        symrs_core::check_cancelled()?;
        self.remaining = self
            .remaining
            .checked_sub(amount)
            .ok_or(ExtensionError::ResourceLimit)?;
        Ok(())
    }
}

trait ExpressionDomain {
    type Value;

    fn field(&self) -> &AlgebraicExtension;
    fn constant(&self, value: AlgExtElem, work: &Work) -> Result<Self::Value, ExtensionError>;
    fn indeterminate(&mut self, symbol: &Symbol) -> Result<Self::Value, ExtensionError>;
    fn add(
        &self,
        left: Self::Value,
        right: Self::Value,
        work: &mut Work,
    ) -> Result<Self::Value, ExtensionError>;
    fn mul(
        &self,
        left: Self::Value,
        right: Self::Value,
        work: &mut Work,
    ) -> Result<Self::Value, ExtensionError>;
    fn pow(
        &self,
        value: Self::Value,
        exponent: i64,
        work: &mut Work,
    ) -> Result<Self::Value, ExtensionError>;

    fn parse(
        &mut self,
        expr: &Expr,
        depth: usize,
        work: &mut Work,
    ) -> Result<Self::Value, ExtensionError> {
        if !expr.domain_conditions().is_empty() {
            return Err(ExtensionError::NotPolynomial);
        }
        if depth == MAX_EXPRESSION_DEPTH {
            return Err(ExtensionError::ResourceLimit);
        }
        work.spend(1)?;
        if let Some(value) = self.field().named_element(expr) {
            return self.constant(value, work);
        }

        match expr.view() {
            ExprView::Rational(value) => {
                self.constant(self.field().from_rational(value.clone()), work)
            }
            ExprView::Symbol(symbol) => self.indeterminate(symbol),
            ExprView::Add(terms) => {
                let mut sum = self.constant(self.field().zero(), work)?;
                for term in terms {
                    let term = self.parse(term, depth + 1, work)?;
                    sum = self.add(sum, term, work)?;
                }
                Ok(sum)
            }
            ExprView::Mul(factors) => {
                let mut product = self.constant(self.field().one(), work)?;
                for factor in factors {
                    let factor = self.parse(factor, depth + 1, work)?;
                    product = self.mul(product, factor, work)?;
                }
                Ok(product)
            }
            ExprView::Pow { base, exponent } => {
                let exponent = exponent.to_i64().ok_or(ExtensionError::ResourceLimit)?;
                let base = self.parse(base, depth + 1, work)?;
                self.pow(base, exponent, work)
            }
            _ => Err(ExtensionError::NotPolynomial),
        }
    }
}

struct PolynomialParser<'a> {
    field: &'a AlgebraicExtension,
    variables: Vec<Symbol>,
}

impl ExpressionDomain for PolynomialParser<'_> {
    type Value = Sparse;

    fn field(&self) -> &AlgebraicExtension {
        self.field
    }

    fn constant(&self, value: AlgExtElem, work: &Work) -> Result<Sparse, ExtensionError> {
        Sparse::constant(value, work)
    }

    fn indeterminate(&mut self, symbol: &Symbol) -> Result<Sparse, ExtensionError> {
        let index = if let Some(index) = self.variables.iter().position(|v| v == symbol) {
            index
        } else {
            let index = self.variables.len();
            if index == MAX_VARIABLES {
                return Err(ExtensionError::ResourceLimit);
            }
            self.variables.push(symbol.clone());
            index
        };
        let mut powers = CONSTANT;
        powers[index] = 1;
        Ok(Sparse(BTreeMap::from([(powers, self.field.one())])))
    }

    fn add(
        &self,
        mut left: Sparse,
        right: Sparse,
        work: &mut Work,
    ) -> Result<Sparse, ExtensionError> {
        work.spend(right.0.len())?;
        for (powers, coefficient) in right.0 {
            left.accumulate(powers, coefficient, work)?;
        }
        Ok(left)
    }

    fn mul(&self, left: Sparse, right: Sparse, work: &mut Work) -> Result<Sparse, ExtensionError> {
        left.mul(&right, work)
    }

    fn pow(
        &self,
        mut value: Sparse,
        exponent: i64,
        work: &mut Work,
    ) -> Result<Sparse, ExtensionError> {
        if exponent < 0 {
            let constant = value
                .constant_value(self.field)
                .ok_or(ExtensionError::NotPolynomial)?;
            value = Sparse::constant(constant.inverse()?, work)?;
        }
        value.pow(exponent.unsigned_abs(), self.field, work)
    }
}

struct RationalParser<'a> {
    field: &'a AlgebraicExtension,
    variable: &'a Symbol,
}

impl ExpressionDomain for RationalParser<'_> {
    type Value = ExtensionFraction;

    fn field(&self) -> &AlgebraicExtension {
        self.field
    }

    fn constant(
        &self,
        value: AlgExtElem,
        work: &Work,
    ) -> Result<ExtensionFraction, ExtensionError> {
        work.check_coefficient(&value)?;
        Ok(ExtensionFraction::polynomial(ExtPoly::constant(value)))
    }

    fn indeterminate(&mut self, symbol: &Symbol) -> Result<ExtensionFraction, ExtensionError> {
        if symbol != self.variable {
            return Err(ExtensionError::NotPolynomial);
        }
        let x = ExtPoly::new(self.field, vec![self.field.zero(), self.field.one()])?;
        Ok(ExtensionFraction::polynomial(x))
    }

    fn add(
        &self,
        left: ExtensionFraction,
        right: ExtensionFraction,
        work: &mut Work,
    ) -> Result<ExtensionFraction, ExtensionError> {
        left.add(right, work)
    }

    fn mul(
        &self,
        left: ExtensionFraction,
        right: ExtensionFraction,
        work: &mut Work,
    ) -> Result<ExtensionFraction, ExtensionError> {
        left.mul(&right, work)
    }

    fn pow(
        &self,
        value: ExtensionFraction,
        exponent: i64,
        work: &mut Work,
    ) -> Result<ExtensionFraction, ExtensionError> {
        value.pow(exponent, work)
    }
}

struct ExtensionFraction {
    numerator: ExtPoly,
    denominator: ExtPoly,
}

impl ExtensionFraction {
    fn polynomial(numerator: ExtPoly) -> Self {
        let denominator = numerator.one_like();
        Self {
            numerator,
            denominator,
        }
    }

    fn reduced(
        mut numerator: ExtPoly,
        mut denominator: ExtPoly,
        work: &mut Work,
    ) -> Result<Self, ExtensionError> {
        let leading = denominator
            .leading_coefficient()
            .ok_or(ExtensionError::DivisionByZero)?;
        if !denominator.is_one() {
            work.spend(
                coefficient_count(&numerator).saturating_mul(coefficient_count(&denominator)),
            )?;
            let unit = leading.inverse()?;
            let common = numerator.gcd(&denominator)?;
            numerator = numerator.exact_div(&common)?.scale(&unit)?;
            denominator = denominator.exact_div(&common)?.scale(&unit)?;
        }
        let result = Self {
            numerator,
            denominator,
        };
        work.check_fraction(&result)?;
        Ok(result)
    }

    fn add(self, other: Self, work: &mut Work) -> Result<Self, ExtensionError> {
        if self.denominator == other.denominator {
            return Self::reduced(
                self.numerator.add(&other.numerator)?,
                self.denominator,
                work,
            );
        }
        let common = self.denominator.gcd(&other.denominator)?;
        let left_cofactor = self.denominator.exact_div(&common)?;
        let right_cofactor = other.denominator.exact_div(&common)?;
        let left = mul_bounded(&self.numerator, &right_cofactor, work)?;
        let right = mul_bounded(&other.numerator, &left_cofactor, work)?;
        let denominator = mul_bounded(&self.denominator, &right_cofactor, work)?;
        Self::reduced(left.add(&right)?, denominator, work)
    }

    fn mul(&self, other: &Self, work: &mut Work) -> Result<Self, ExtensionError> {
        let numerator = mul_bounded(&self.numerator, &other.numerator, work)?;
        let denominator = mul_bounded(&self.denominator, &other.denominator, work)?;
        Self::reduced(numerator, denominator, work)
    }

    fn pow(self, exponent: i64, work: &mut Work) -> Result<Self, ExtensionError> {
        let mut result = Self::polynomial(self.numerator.one_like());
        let mut base = if exponent < 0 {
            Self::reduced(self.denominator, self.numerator, work)?
        } else {
            self
        };
        let mut magnitude = exponent.unsigned_abs();
        while magnitude != 0 {
            if magnitude & 1 == 1 {
                result = result.mul(&base, work)?;
            }
            magnitude >>= 1;
            if magnitude != 0 {
                base = base.mul(&base, work)?;
            }
        }
        Ok(result)
    }
}

fn mul_bounded(
    left: &ExtPoly,
    right: &ExtPoly,
    work: &mut Work,
) -> Result<ExtPoly, ExtensionError> {
    work.spend(coefficient_count(left).saturating_mul(coefficient_count(right)))?;
    left.mul(right)
}

fn coefficient_count(polynomial: &ExtPoly) -> usize {
    polynomial.degree().map_or(0, |degree| degree + 1)
}

type Powers = [usize; MAX_VARIABLES];
const CONSTANT: Powers = [0; MAX_VARIABLES];

#[derive(Clone, Default, PartialEq, Eq)]
struct Sparse(BTreeMap<Powers, AlgExtElem>);

impl Sparse {
    fn constant(value: AlgExtElem, work: &Work) -> Result<Self, ExtensionError> {
        let mut polynomial = Self::default();
        polynomial.accumulate(CONSTANT, value, work)?;
        Ok(polynomial)
    }

    fn constant_value(&self, field: &AlgebraicExtension) -> Option<AlgExtElem> {
        match self.0.last_key_value() {
            None => Some(field.zero()),
            Some((&CONSTANT, value)) => Some(value.clone()),
            _ => None,
        }
    }

    fn accumulate(
        &mut self,
        powers: Powers,
        value: AlgExtElem,
        work: &Work,
    ) -> Result<(), ExtensionError> {
        if value.is_zero() {
            return Ok(());
        }
        let full = self.0.len() > work.limits.max_degree;
        match self.0.entry(powers) {
            Entry::Vacant(slot) => {
                if full {
                    return Err(ExtensionError::ResourceLimit);
                }
                work.check_coefficient(&value)?;
                slot.insert(value);
            }
            Entry::Occupied(mut slot) => {
                let sum = slot.get().add(&value)?;
                if sum.is_zero() {
                    slot.remove();
                } else {
                    work.check_coefficient(&sum)?;
                    slot.insert(sum);
                }
            }
        }
        Ok(())
    }

    fn scale(&self, scalar: &AlgExtElem, work: &Work) -> Result<Self, ExtensionError> {
        let mut result = Self::default();
        for (powers, coefficient) in &self.0 {
            result.accumulate(*powers, coefficient.mul(scalar)?, work)?;
        }
        Ok(result)
    }

    fn mul(&self, other: &Self, work: &mut Work) -> Result<Self, ExtensionError> {
        work.spend(self.0.len().saturating_mul(other.0.len()))?;
        let mut product = Self::default();
        for (left, a) in &self.0 {
            for (right, b) in &other.0 {
                symrs_core::check_cancelled()?;
                product.accumulate(add_powers(left, right)?, a.mul(b)?, work)?;
            }
        }
        Ok(product)
    }

    fn pow(
        mut self,
        mut power: u64,
        field: &AlgebraicExtension,
        work: &mut Work,
    ) -> Result<Self, ExtensionError> {
        let mut result = Self::constant(field.one(), work)?;
        while power != 0 {
            if power & 1 == 1 {
                result = result.mul(&self, work)?;
            }
            power >>= 1;
            if power != 0 {
                self = self.mul(&self, work)?;
            }
        }
        Ok(result)
    }

    fn exact_quotient(
        &self,
        divisor: &Self,
        work: &mut Work,
    ) -> Result<Option<Self>, ExtensionError> {
        let (divisor_powers, leading) = divisor.0.last_key_value().expect("nonzero candidate");
        let inverse = leading.inverse()?;
        let mut remainder = self.clone();
        let mut quotient = Self::default();
        while let Some((powers, coefficient)) = remainder.0.pop_last() {
            let mut shift = CONSTANT;
            for ((output, power), divisor_power) in shift.iter_mut().zip(powers).zip(divisor_powers)
            {
                let Some(difference) = power.checked_sub(*divisor_power) else {
                    return Ok(None);
                };
                *output = difference;
            }
            work.spend(divisor.0.len())?;
            let scalar = coefficient.mul(&inverse)?;
            quotient.accumulate(shift, scalar.clone(), work)?;
            for (powers, coefficient) in divisor.0.iter().rev().skip(1) {
                remainder.accumulate(
                    add_powers(&shift, powers)?,
                    scalar.mul(coefficient)?.neg(),
                    work,
                )?;
            }
        }
        Ok(Some(quotient))
    }

    fn to_expr(&self, variables: &[Symbol]) -> Expr {
        Expr::add(self.0.iter().map(|(powers, coefficient)| {
            let variables = variables
                .iter()
                .zip(powers)
                .filter(|&(_, &power)| power != 0)
                .map(|(variable, &power)| {
                    Expr::pow(Expr::symbol(variable.name()), power).expect("positive power")
                });
            Expr::mul(std::iter::once(coefficient.to_expr()).chain(variables))
        }))
    }
}

fn add_powers(left: &Powers, right: &Powers) -> Result<Powers, ExtensionError> {
    let mut sum = CONSTANT;
    for ((slot, a), b) in sum.iter_mut().zip(left).zip(right) {
        *slot = a.checked_add(*b).ok_or(ExtensionError::ResourceLimit)?;
    }
    Ok(sum)
}

// The image is injective inside the input degree box. Every exact divisor
// lies in that box because degrees add separately in each variable.
struct Chart(Vec<(usize, usize)>);

struct Split {
    factor: Sparse,
    quotient: Sparse,
    selected: Vec<u32>,
}

impl Chart {
    fn new<'a>(polynomials: impl IntoIterator<Item = &'a Sparse>) -> Self {
        let mut degrees = CONSTANT;
        for powers in polynomials
            .into_iter()
            .flat_map(|polynomial| polynomial.0.keys())
        {
            for (degree, &power) in degrees.iter_mut().zip(powers) {
                *degree = (*degree).max(power);
            }
        }
        let mut order: Vec<_> = degrees
            .into_iter()
            .enumerate()
            .filter(|&(_, degree)| degree != 0)
            .collect();
        order.sort_by_key(|&(_, degree)| degree);
        Self(order)
    }

    fn encode(
        &self,
        polynomial: &Sparse,
        field: &AlgebraicExtension,
        work: &Work,
    ) -> Result<ExtPoly, ExtensionError> {
        const MAX_DENSE_LEN: usize = crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<AlgExtElem>();
        let mut coefficients = Vec::new();
        for (powers, value) in &polynomial.0 {
            symrs_core::check_cancelled()?;
            let mut power = 0usize;
            for &(index, degree) in self.0.iter().rev() {
                let radix = degree.checked_add(1).ok_or(ExtensionError::ResourceLimit)?;
                power = power
                    .checked_mul(radix)
                    .and_then(|p| p.checked_add(powers[index]))
                    .filter(|&p| p <= work.limits.max_degree && p < MAX_DENSE_LEN)
                    .ok_or(ExtensionError::ResourceLimit)?;
            }
            if power >= coefficients.len() {
                coefficients.resize_with(power + 1, || field.zero());
            }
            coefficients[power] = value.clone();
        }
        ExtPoly::new(field, coefficients)
    }

    fn decode(&self, image: &ExtPoly, work: &Work) -> Result<Sparse, ExtensionError> {
        let coefficient_count = image.degree().map_or(0, |degree| degree + 1);
        let mut polynomial = Sparse::default();
        for power in 0..coefficient_count {
            let coefficient = image.coefficient(power);
            if coefficient.is_zero() {
                continue;
            }
            let mut powers = CONSTANT;
            let mut remaining = power;
            for &(index, degree) in &self.0 {
                let radix = degree + 1;
                powers[index] = remaining % radix;
                remaining /= radix;
            }
            if remaining != 0 {
                return Err(ExtensionError::CertificationFailed);
            }
            polynomial.accumulate(powers, coefficient, work)?;
        }
        Ok(polynomial)
    }

    fn find_divisor(
        &self,
        remaining: &Sparse,
        atoms: &[(ExtPoly, u32)],
        available: &[u32],
        field: &AlgebraicExtension,
        work: &mut Work,
    ) -> Result<Option<Split>, ExtensionError> {
        let count: u32 = available.iter().sum();
        let mut selected = vec![0; atoms.len()];
        // One side of every proper split uses at most half the atoms;
        // testing smallest multisets first makes any accepted divisor irreducible.
        for size in 1..=count / 2 {
            fill_first(&mut selected, available, size);
            loop {
                work.spend(1)?;
                let mut image = ExtPoly::one(field);
                for ((atom, _), &count) in atoms.iter().zip(&selected) {
                    for _ in 0..count {
                        image = mul_bounded(&image, atom, work)?;
                    }
                }
                let candidate = self.decode(&image, work)?;
                // Carries can make an image divisor decode to a false divisor.
                if let Some(quotient) = remaining.exact_quotient(&candidate, work)? {
                    return Ok(Some(Split {
                        factor: candidate,
                        quotient,
                        selected,
                    }));
                }
                if !advance(&mut selected, available) {
                    break;
                }
            }
        }
        Ok(None)
    }
}

fn fill_first(selected: &mut [u32], available: &[u32], mut size: u32) {
    for (count, &capacity) in selected.iter_mut().zip(available) {
        *count = size.min(capacity);
        size -= *count;
    }
    debug_assert_eq!(size, 0);
}

fn advance(selected: &mut [u32], available: &[u32]) -> bool {
    let mut used = 0;
    let mut free = 0;
    for index in (0..selected.len()).rev() {
        if selected[index] != 0 && free != 0 {
            selected[index] -= 1;
            fill_first(
                &mut selected[index + 1..],
                &available[index + 1..],
                used + 1,
            );
            return true;
        }
        used += selected[index];
        free += available[index] - selected[index];
    }
    false
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;

    use super::*;
    use crate::DomainCondition;
    use crate::extension::{factor_over_extension, merge_extensions};

    fn square_root(radicand: i64) -> AlgebraicExtension {
        AlgebraicExtension::new(
            [-radicand, 0, 1].map(|n| BigRational::from_integer(n.into())),
            Expr::apply("sqrt", [Expr::integer(radicand)]),
        )
        .expect("quadratic extension")
    }

    fn polynomial(field: &AlgebraicExtension, expr: &Expr) -> Sparse {
        let mut parser = PolynomialParser {
            field,
            variables: vec![Symbol::new("x"), Symbol::new("y")],
        };
        parser
            .parse(expr, 0, &mut Work::new(FactorizationLimits::unbounded()))
            .expect("polynomial")
    }

    fn monic(poly: &Sparse) -> Sparse {
        let (_, leading) = poly.0.last_key_value().expect("nonzero polynomial");
        poly.scale(
            &leading.inverse().expect("nonzero coefficient"),
            &Work::new(FactorizationLimits::unbounded()),
        )
        .expect("scale")
    }

    fn linear_factors(field: &AlgebraicExtension) -> [Expr; 2] {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        [1, -1].map(|sign| {
            Expr::add([
                x.clone(),
                Expr::mul([
                    Expr::integer(sign),
                    field.generator_expr().clone(),
                    y.clone(),
                ]),
            ])
        })
    }

    #[test]
    fn bivariate_recombination_recovers_radical_factors_after_spurious_splits() {
        let field = square_root(2);
        let input = Expr::add([
            Expr::pow(Expr::symbol("x"), 2).unwrap(),
            Expr::mul([Expr::integer(-2), Expr::pow(Expr::symbol("y"), 2).unwrap()]),
        ]);
        let factored = factor_expr_over_extension(&input, std::slice::from_ref(&field)).unwrap();
        let ExprView::Mul(factors) = factored.view() else {
            panic!("expected a product: {factored}")
        };
        let actual: Vec<_> = factors
            .iter()
            .filter(|term| matches!(term.view(), ExprView::Add(_)))
            .map(|term| monic(&polynomial(&field, term)))
            .collect();
        assert_eq!(actual.len(), 2);
        for expected in linear_factors(&field) {
            assert!(actual.contains(&monic(&polynomial(&field, &expected))));
        }
        assert!(polynomial(&field, &factored) == polynomial(&field, &input));
    }

    #[test]
    fn repeated_atoms_recombine_with_exact_multiplicity() {
        let field = square_root(2);
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let input = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::mul([
                Expr::integer(2),
                field.generator_expr().clone(),
                x,
                y.clone(),
            ]),
            Expr::mul([Expr::integer(2), Expr::pow(y, 2).unwrap()]),
        ]);
        let factored = factor_expr_over_extension(&input, std::slice::from_ref(&field)).unwrap();
        let terms = match factored.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(&factored),
        };
        assert!(terms.iter().any(|term| match term.view() {
            ExprView::Pow { base, exponent } if exponent.to_u32() == Some(2) => {
                monic(&polynomial(&field, base))
                    == monic(&polynomial(&field, &linear_factors(&field)[0]))
            }
            _ => false,
        }));
        assert!(polynomial(&field, &factored) == polynomial(&field, &input));
    }

    #[test]
    fn irreducible_polynomial_survives_reducible_image() {
        let input = Expr::add([Expr::symbol("x"), Expr::symbol("y")]);
        assert_eq!(factor_expr_over_extension(&input, &[]).unwrap(), input);
    }

    #[test]
    fn accepts_original_labels_of_an_already_merged_extension() {
        let fields = [square_root(2), square_root(3)];
        let (merged, images) = merge_extensions(&fields).unwrap();
        let input = Expr::add([
            Expr::pow(fields[0].generator_expr().clone(), 2).unwrap(),
            fields[1].generator_expr().clone(),
        ]);
        let expected = images[0].pow(2).unwrap().add(&images[1]).unwrap().to_expr();
        assert_eq!(
            factor_expr_over_extension(&input, &[merged]).unwrap(),
            expected
        );
    }

    #[test]
    fn extension_parser_accepts_wide_coefficients_and_support() {
        let field = square_root(2);
        let integer = num_bigint::BigInt::from(1) << 5000usize;
        let input = Expr::add(
            (0..17)
                .map(|i| Expr::symbol(format!("x{i}")))
                .chain([Expr::integer(integer)]),
        );
        let parsed = polynomial(&field, &input);
        assert_eq!(parsed.0.len(), 18);
    }

    #[test]
    fn extension_factorization_preserves_timeout_errors() {
        let field = square_root(2);
        let input = ExtPoly::from_rationals(
            &field,
            [-2, 0, 1].map(|n| BigRational::from_integer(n.into())),
        );
        assert_eq!(
            symrs_core::with_timeout(std::time::Duration::ZERO, || factor_over_extension(&input)),
            Err(ExtensionError::Cancelled(symrs_core::Cancelled::timeout()))
        );
    }

    #[test]
    fn rejects_nonpolynomials_domains_and_oversized_images() {
        let x = Expr::symbol("x");
        let guarded = Expr::integer(2).with_domain_condition(DomainCondition::NonZero(x.clone()));
        for input in [
            guarded,
            Expr::apply("sin", [x.clone()]),
            Expr::pow(x.clone(), -1).unwrap(),
        ] {
            assert_eq!(
                factor_expr_over_extension(&input, &[]),
                Err(ExtensionError::NotPolynomial)
            );
        }
        let limits = FactorizationLimits::default().with_max_degree(64);
        assert_eq!(
            factor_expr_over_extension_with_limits(
                &Expr::pow(x, limits.max_degree + 1).unwrap(),
                &[],
                limits,
            ),
            Err(ExtensionError::ResourceLimit),
        );
    }

    #[test]
    fn expression_budgets_reach_the_compositum_and_do_not_clamp_image_degree() {
        let x = Expr::symbol("x");
        let zero = Expr::integer(0);
        let limits = FactorizationLimits::unbounded();
        for degree in [8, 1024, 65_537] {
            let input = Expr::pow(x.clone(), degree).unwrap();
            assert_eq!(
                gcd_expr_over_extension_with_limits(
                    &input,
                    &zero,
                    &[],
                    limits.with_max_degree(degree - 1)
                ),
                Err(ExtensionError::ResourceLimit)
            );
            assert_eq!(
                gcd_expr_over_extension_with_limits(
                    &input,
                    &zero,
                    &[],
                    limits.with_max_degree(degree)
                )
                .unwrap(),
                input
            );
        }
        let fields = [square_root(2), square_root(3)];
        assert_eq!(
            factor_expr_over_extension_with_limits(&x, &fields, limits.with_max_degree(3)),
            Err(ExtensionError::ResourceLimit)
        );
        assert_eq!(
            rational_expr_over_extension_with_limits(
                &x,
                x.as_symbol().unwrap(),
                &fields[0],
                limits.with_max_degree(0)
            ),
            Err(ExtensionError::ResourceLimit)
        );
        assert_eq!(
            rational_expr_over_extension_with_limits(
                &Expr::integer(8),
                x.as_symbol().unwrap(),
                &fields[0],
                limits.with_max_coefficient_bits(3)
            ),
            Err(ExtensionError::ResourceLimit)
        );
    }

    #[test]
    fn reduces_zero_and_constants_in_the_coefficient_field() {
        let field = square_root(2);
        let square = Expr::pow(field.generator_expr().clone(), 2).unwrap();
        assert_eq!(
            factor_expr_over_extension(&square, std::slice::from_ref(&field)).unwrap(),
            Expr::integer(2),
        );
        let input = Expr::add([square, Expr::integer(-2)]);
        assert_eq!(
            factor_expr_over_extension(&input, &[field]).unwrap(),
            Expr::integer(0)
        );
    }

    #[test]
    fn converts_nested_reciprocals_using_compositum_labels() {
        let fields = [square_root(2), square_root(3)];
        let (field, images) = merge_extensions(&fields).unwrap();
        let x = Expr::symbol("x");
        let variable = x.as_symbol().unwrap();
        let denominator = Expr::add([
            fields[0].generator_expr().clone(),
            fields[1].generator_expr().clone(),
            Expr::pow(x.clone(), -1).unwrap(),
        ]);
        let reciprocal = Expr::pow(denominator, -1).unwrap().without_conditions();
        let inverse = images[0].add(&images[1]).unwrap().inverse().unwrap();
        let (numerator, denominator) =
            rational_expr_over_extension(&reciprocal, variable, &field).unwrap();
        assert_eq!(
            numerator,
            ExtPoly::new(&field, vec![field.zero(), inverse.clone()]).unwrap()
        );
        assert_eq!(
            denominator,
            ExtPoly::new(&field, vec![inverse, field.one()]).unwrap()
        );
    }

    #[test]
    fn rejects_other_indeterminates_and_denominators_zero_in_the_field() {
        let field = square_root(2);
        let variable = Symbol::new("x");
        assert_eq!(
            rational_expr_over_extension(&Expr::symbol("y"), &variable, &field),
            Err(ExtensionError::NotPolynomial),
        );
        let zero = Expr::add([
            Expr::pow(field.generator_expr().clone(), 2).unwrap(),
            Expr::integer(-2),
        ]);
        let reciprocal = Expr::pow(zero, -1).unwrap();
        assert_eq!(
            rational_expr_over_extension(&reciprocal.without_conditions(), &variable, &field),
            Err(ExtensionError::DivisionByZero),
        );
    }
}
