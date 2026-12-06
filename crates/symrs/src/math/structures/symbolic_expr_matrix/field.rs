use std::collections::BTreeMap;

use num_traits::{One, Signed, ToPrimitive};

use super::{
    SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource, check_expression,
    resource_limit,
};
use crate::{DomainCondition, Expr, ExprView, Polynomial, RationalFunction, RationalFunctionError};

pub(super) type FieldRow = BTreeMap<usize, RationalFunction>;

pub(super) struct FieldWork {
    limits: SymbolicMatrixLimits,
    operations: usize,
}

impl FieldWork {
    pub(super) fn new(limits: SymbolicMatrixLimits) -> Self {
        Self {
            limits,
            operations: 0,
        }
    }

    pub(super) fn operations(&self) -> usize {
        self.operations
    }

    pub(super) fn remaining(&self) -> usize {
        self.limits
            .max_scalar_operations
            .min(self.limits.max_polynomial_operations)
            - self.operations
    }

    pub(super) fn charge(&mut self, count: usize) -> Result<(), SymbolicMatrixError> {
        for (resource, limit) in [
            (
                SymbolicMatrixResource::ScalarOperations,
                self.limits.max_scalar_operations,
            ),
            (
                SymbolicMatrixResource::PolynomialOperations,
                self.limits.max_polynomial_operations,
            ),
        ] {
            if count > limit - self.operations {
                return Err(resource_limit(resource, limit));
            }
        }
        self.operations += count;
        Ok(())
    }

    pub(super) fn parse(&mut self, expr: &Expr) -> Result<RationalFunction, SymbolicMatrixError> {
        let value = match expr.view() {
            ExprView::Rational(rational) => RationalFunction::from_rational(rational.clone()),
            ExprView::Symbol(symbol) => RationalFunction::variable(symbol.clone()),
            ExprView::Add(terms) => {
                let mut terms = terms.iter();
                let mut sum = self.parse(terms.next().expect("Expr sums have operands"))?;
                for term in terms {
                    let term = self.parse(term)?;
                    sum = self.add(&sum, &term)?;
                }
                sum
            }
            ExprView::Mul(factors) => {
                let mut factors = factors.iter();
                let mut product =
                    self.parse(factors.next().expect("Expr products have operands"))?;
                for factor in factors {
                    let factor = self.parse(factor)?;
                    product = self.mul(&product, &factor)?;
                }
                product
            }
            ExprView::Pow { base, exponent } => {
                let mut base = self.parse(base)?;
                let mut remaining = exponent
                    .abs()
                    .to_u32()
                    .ok_or(RationalFunctionError::ExponentOverflow)?;
                if exponent.is_negative() {
                    base = base.reciprocal()?;
                }
                let mut power = RationalFunction::one();
                while remaining > 0 {
                    if remaining & 1 == 1 {
                        power = self.mul(&power, &base)?;
                    }
                    remaining >>= 1;
                    if remaining > 0 {
                        base = self.mul(&base, &base)?;
                    }
                }
                power
            }
            ExprView::Function { .. } | ExprView::RationalPow { .. } => {
                return Err(RationalFunctionError::UnsupportedExpression(expr.to_string()).into());
            }
        };
        self.check_terms(&value)?;
        Ok(value)
    }

    pub(super) fn add(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        self.charge(1)?;
        let (ln, ld) = term_counts(left);
        let (rn, rd) = term_counts(right);
        self.check_term_bound(ln.saturating_mul(rd).max(rn.saturating_mul(ld)))?;
        self.check_term_bound(ld.saturating_mul(rd))?;
        let result = left.add(right)?;
        self.check_terms(&result)?;
        Ok(result)
    }

    pub(super) fn mul(
        &mut self,
        left: &RationalFunction,
        right: &RationalFunction,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        self.charge(1)?;
        let (ln, ld) = term_counts(left);
        let (rn, rd) = term_counts(right);
        self.check_term_bound(ln.saturating_mul(rn))?;
        self.check_term_bound(ld.saturating_mul(rd))?;
        let result = left.mul(right)?;
        self.check_terms(&result)?;
        Ok(result)
    }

    pub(super) fn polynomial_add(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        self.charge(1)?;
        let sum = left + right;
        self.check_term_bound(sum.term_count())?;
        Ok(sum)
    }

    pub(super) fn polynomial_mul(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        if polynomial_is_one(left) {
            return Ok(right.clone());
        }
        if polynomial_is_one(right) {
            return Ok(left.clone());
        }
        self.charge(1)?;
        self.check_term_bound(left.term_count().saturating_mul(right.term_count()))?;
        Ok(left.mul(right)?)
    }

    pub(super) fn quotient(
        &mut self,
        numerator: Polynomial,
        denominator: Polynomial,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        self.charge(1)?;
        let ratio = if polynomial_is_one(&denominator) {
            RationalFunction::from_polynomial(numerator)
        } else {
            RationalFunction::new(numerator, denominator)?
        };
        self.check_terms(&ratio)?;
        Ok(ratio)
    }

    pub(super) fn check_terms(&self, value: &RationalFunction) -> Result<(), SymbolicMatrixError> {
        self.check_term_bound(value.numerator().term_count())?;
        if !is_constant(value.denominator()) {
            self.check_term_bound(value.denominator().term_count())?;
        }
        Ok(())
    }

    fn check_term_bound(&self, count: usize) -> Result<(), SymbolicMatrixError> {
        if count > self.limits.max_polynomial_terms {
            Err(resource_limit(
                SymbolicMatrixResource::PolynomialTerms,
                self.limits.max_polynomial_terms,
            ))
        } else {
            Ok(())
        }
    }

    pub(super) fn read_row(
        &mut self,
        entries: &BTreeMap<usize, Expr>,
        offset: usize,
    ) -> Result<FieldRow, SymbolicMatrixError> {
        let mut row = BTreeMap::new();
        for (&column, expression) in entries {
            let value = self.parse(expression)?;
            if !value.is_zero() {
                row.insert(offset + column, value);
            }
        }
        Ok(row)
    }
}

#[derive(Default)]
pub(super) struct FieldExprs {
    reciprocal: Option<(Polynomial, Expr)>,
}

impl FieldExprs {
    pub(super) fn convert(
        &mut self,
        value: &RationalFunction,
    ) -> Result<Expr, RationalFunctionError> {
        let numerator = value.numerator().to_expr();
        let denominator = value.denominator();
        if denominator.variables().is_empty() {
            return Ok(numerator);
        }
        // Adjacent entries often share the canonical denominator.
        let inverse = match &self.reciprocal {
            Some((previous, inverse)) if previous == denominator => inverse.clone(),
            _ => {
                let inverse = Expr::pow(denominator.to_expr(), -1)?;
                self.reciprocal = Some((denominator.clone(), inverse.clone()));
                inverse
            }
        };
        Ok(Expr::mul([numerator, inverse]))
    }
}

fn term_counts(value: &RationalFunction) -> (usize, usize) {
    (
        value.numerator().term_count(),
        value.denominator().term_count(),
    )
}

pub(super) fn is_constant(polynomial: &Polynomial) -> bool {
    polynomial
        .terms()
        .all(|(exponents, _)| exponents.iter().all(|&exponent| exponent == 0))
}

pub(super) fn nonzero_condition(
    polynomial: &Polynomial,
    limits: SymbolicMatrixLimits,
) -> Result<Option<DomainCondition>, SymbolicMatrixError> {
    if is_constant(polynomial) {
        return Ok(None);
    }
    let guard = polynomial.to_expr();
    check_expression(&guard, limits)?;
    Ok(Some(DomainCondition::NonZero(guard)))
}

fn polynomial_is_one(polynomial: &Polynomial) -> bool {
    polynomial.term_count() == 1
        && polynomial.terms().any(|(exponents, coefficient)| {
            coefficient.is_one() && exponents.iter().all(|&exponent| exponent == 0)
        })
}
