//! Definedness and strict positivity on the critical graph.

use std::collections::HashMap;

use symrs::math::RationalFunctionError;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{DomainCondition, Expr, Polynomial, RationalFunction, Symbol};

use crate::error::CrntError;

#[derive(Default)]
pub(super) struct SourceDomain {
    nonzero: Vec<Polynomial>,
    positive: Vec<RationalFunction>,
}

impl SourceDomain {
    pub(super) fn vector_field(
        &mut self,
        equations: &[(Symbol, Expr)],
    ) -> Result<Vec<RationalFunction>, CrntError> {
        equations.iter().map(|(_, rhs)| self.read(rhs)).collect()
    }

    pub(super) fn require_positive(&mut self, expressions: &[Expr]) -> Result<(), CrntError> {
        for expression in expressions {
            let value = self.read(expression)?;
            self.positive.push(value);
        }
        Ok(())
    }

    pub(super) fn on_graph(
        self,
        graph: &HashMap<Symbol, RationalFunction>,
        determinant: Polynomial,
    ) -> Result<RealFormula, CrntError> {
        let mut guards = vec![RealFormula::atom(determinant, RelationOp::Ne)];
        for polynomial in self.nonzero {
            let value = RationalFunction::from_polynomial(polynomial).substitute(graph)?;
            if value.is_zero() {
                return Err(CrntError::InvalidReduction {
                    reason: "the critical graph is entirely outside the source definedness domain",
                });
            }
            guards.push(RealFormula::atom(value.numerator().clone(), RelationOp::Ne));
        }
        for positive in self.positive {
            let value = positive.substitute(graph)?;
            // The product has the sign of the quotient, including when its denominator is negative.
            guards.push(RealFormula::atom(
                value.numerator().mul(value.denominator())?,
                RelationOp::Gt,
            ));
        }
        Ok(RealFormula::and_all(guards))
    }

    fn read(&mut self, expression: &Expr) -> Result<RationalFunction, CrntError> {
        let value = read_rational(expression)?;
        self.insert_nonzero(value.denominator());
        // Capture source guards before algebraic normalization can remove their factors.
        for condition in expression.domain_conditions() {
            let DomainCondition::NonZero(operand) = condition else {
                return Err(CrntError::UnsupportedReduction {
                    reason: "only rational nonzero expression guards are supported",
                });
            };
            let operand = self.read(operand)?;
            self.insert_nonzero(operand.numerator());
        }
        Ok(value)
    }

    fn insert_nonzero(&mut self, polynomial: &Polynomial) {
        if (polynomial.is_zero() || !polynomial.variables().is_empty())
            && !self.nonzero.contains(polynomial)
        {
            self.nonzero.push(polynomial.clone());
        }
    }
}

fn read_rational(expression: &Expr) -> Result<RationalFunction, CrntError> {
    match RationalFunction::from_expr_algebraic(expression) {
        Err(RationalFunctionError::UnsupportedExpression(_)) => {
            Err(CrntError::UnsupportedReduction {
                reason: "the vector field and admissibility expressions must be rational",
            })
        }
        result => Ok(result?),
    }
}

/// Returns a common denominator D and the numerators of D times each input.
pub(super) fn clear_denominators(
    functions: &[RationalFunction],
) -> Result<(Polynomial, Vec<Polynomial>), CrntError> {
    let mut indices = HashMap::new();
    let mut distinct = Vec::new();
    let slots: Vec<_> = functions
        .iter()
        .map(|value| {
            let denominator = value.denominator();
            *indices.entry(denominator).or_insert_with(|| {
                distinct.push(denominator);
                distinct.len() - 1
            })
        })
        .collect();
    let mut product = Polynomial::one();
    let mut factors = Vec::with_capacity(distinct.len());
    for denominator in &distinct {
        factors.push(product.clone());
        product = product.mul(denominator)?;
    }
    let mut suffix = Polynomial::one();
    for (factor, denominator) in factors.iter_mut().zip(distinct).rev() {
        *factor = factor.mul(&suffix)?;
        suffix = suffix.mul(denominator)?;
    }
    let numerators = functions
        .iter()
        .zip(slots)
        .map(|(value, index)| value.numerator().mul(&factors[index]))
        .collect::<Result<_, _>>()?;
    Ok((product, numerators))
}
