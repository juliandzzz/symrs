use std::collections::HashMap;

use num_rational::BigRational;
use symrs::math::multivariate_ore::{OreAction, OreAlgebra, OrePolynomial, TermOrder};
use symrs::math::structures::algebraic_field::AlgebraicScalar;
use symrs_algebra::RationalFunction;
use symrs_core::{Expr, Symbol};

use super::{EllipticError, Result};

/// `∑ₖ aₖ(s) ∂sᵏ` of positive order, with coefficients acting from the left.
/// Use [`Self::from_exprs`] for coefficients over algebraic constants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PicardFuchsOperator<C = RationalFunction> {
    variable: Symbol,
    coefficients: Vec<C>,
}

impl<C: Clone + Into<AlgebraicScalar>> PicardFuchsOperator<C> {
    pub fn new(variable: Symbol, coefficients: impl Into<Vec<C>>) -> Result<Self> {
        let coefficients = coefficients.into();
        if coefficients.len() < 2 {
            return Err(EllipticError::InvalidOrder);
        }
        if coefficients
            .last()
            .is_none_or(|a| a.clone().into().is_zero())
        {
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

    pub fn order(&self) -> usize {
        self.coefficients.len() - 1
    }

    pub fn coefficients(&self) -> &[C] {
        &self.coefficients
    }

    /// Embed the operator in the differential Ore algebra, inferring invariant
    /// parameters from free coordinates, not symbols bound inside algebraic roots.
    pub fn to_ore(&self) -> Result<(OreAlgebra, OrePolynomial)> {
        let coefficients: Vec<AlgebraicScalar> =
            self.coefficients.iter().cloned().map(Into::into).collect();
        let mut variables = vec![self.variable.clone()];
        for symbol in coefficients.iter().flat_map(AlgebraicScalar::symbols) {
            if !variables.contains(symbol) {
                variables.push(symbol.clone());
            }
        }
        let ring = OreAlgebra::new(
            variables,
            vec![OreAction::Differential(self.variable.clone())],
            TermOrder::Top,
        )?;
        let operator = ring.polynomial(
            (0..=u32::try_from(self.order())
                .map_err(|_| EllipticError::LimitExceeded("Ore order"))?)
                .zip(coefficients)
                .map(|(n, a)| (vec![n], a)),
        )?;
        Ok((ring, operator))
    }
}

impl PicardFuchsOperator {
    /// Specializes coefficient parameters without specializing the differentiation variable.
    pub fn specialize(&self, values: &HashMap<Symbol, BigRational>) -> Result<Self> {
        let values = substitutions(self.variable(), values)?;
        Self::new(
            self.variable.clone(),
            self.coefficients
                .iter()
                .map(|a| a.substitute(&values))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        )
    }
}

impl PicardFuchsOperator<AlgebraicScalar> {
    /// Import left coefficients in ascending derivative order. Radicals are
    /// closed constants, never additional polynomial indeterminates.
    pub fn from_exprs(
        variable: Symbol,
        coefficients: impl IntoIterator<Item = Expr>,
    ) -> Result<Self> {
        let coefficients = coefficients
            .into_iter()
            .map(AlgebraicScalar::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Self::new(variable, coefficients)
    }

    /// Specializes coefficient parameters without specializing the differentiation variable.
    pub fn specialize(&self, values: &HashMap<Symbol, BigRational>) -> Result<Self> {
        let values = substitutions(self.variable(), values)?;
        Self::new(
            self.variable.clone(),
            self.coefficients
                .iter()
                .map(|a| a.substitute(&values))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        )
    }
}

impl From<PicardFuchsOperator> for PicardFuchsOperator<AlgebraicScalar> {
    fn from(operator: PicardFuchsOperator) -> Self {
        Self {
            variable: operator.variable,
            coefficients: operator.coefficients.into_iter().map(Into::into).collect(),
        }
    }
}

fn substitutions(
    variable: &Symbol,
    values: &HashMap<Symbol, BigRational>,
) -> Result<HashMap<Symbol, RationalFunction>> {
    if values.contains_key(variable) {
        return Err(EllipticError::AliasedVariables);
    }
    Ok(values
        .iter()
        .map(|(key, value)| (key.clone(), RationalFunction::from_rational(value.clone())))
        .collect())
}
