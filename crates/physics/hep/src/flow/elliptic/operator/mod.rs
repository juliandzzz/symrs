use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::multivariate_ore::{OreAction, OreAlgebra, OrePolynomial, TermOrder};
use symrs_algebra::RationalFunction;
use symrs_core::Symbol;

use super::{EllipticError, Result};

/// `a₀ + a₁ ∂s + a₂ ∂s²`, with coefficients acting from the left.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PicardFuchsOperator {
    variable: Symbol,
    coefficients: [RationalFunction; 3],
}

impl PicardFuchsOperator {
    pub fn new(variable: Symbol, coefficients: [RationalFunction; 3]) -> Result<Self> {
        if coefficients[2].is_zero() {
            return Err(EllipticError::ZeroLeadingCoefficient);
        }
        Ok(Self {
            variable,
            coefficients,
        })
    }

    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    pub fn coefficients(&self) -> &[RationalFunction; 3] {
        &self.coefficients
    }

    /// Specializes coefficient parameters without specializing the differentiation variable.
    pub fn specialize(&self, values: &HashMap<Symbol, BigRational>) -> Result<Self> {
        if values.contains_key(self.variable()) {
            return Err(EllipticError::AliasedVariables);
        }
        let values = values
            .iter()
            .map(|(key, value)| (key.clone(), RationalFunction::from_rational(value.clone())))
            .collect();
        let [a, b, c] = &self.coefficients;
        Self::new(
            self.variable.clone(),
            [
                a.substitute(&values)?,
                b.substitute(&values)?,
                c.substitute(&values)?,
            ],
        )
    }

    /// Embeds this operator in the common rational-coefficient differential Ore algebra.
    /// Invariant coefficient parameters are inferred from the operator.
    pub fn to_ore(&self) -> Result<(OreAlgebra, OrePolynomial)> {
        let mut variables = vec![self.variable.clone()];
        for coefficient in &self.coefficients {
            for symbol in coefficient
                .numerator()
                .variables()
                .iter()
                .chain(coefficient.denominator().variables())
            {
                if !variables.contains(symbol) {
                    variables.push(symbol.clone());
                }
            }
        }
        let ring = OreAlgebra::new(
            variables,
            vec![OreAction::Differential(self.variable.clone())],
            TermOrder::Top,
        )?;
        let operator = ring.polynomial(
            (0..=2)
                .zip(&self.coefficients)
                .map(|(n, a)| (vec![n], a.clone())),
        )?;
        Ok((ring, operator))
    }
}
