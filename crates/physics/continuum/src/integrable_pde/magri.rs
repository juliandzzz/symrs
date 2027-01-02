use num_bigint::{BigInt, Sign};
use symrs_algebra::{Polynomial, PolynomialError};
use symrs_core::{Expr, ExprError, ExprView, Symbol, expand};
use thiserror::Error;

use crate::symbolic::{diff, integer};

use super::{EvolutionJet, IntegrableError, kdv_residual};

/// A density and flux on the KdV flow `uₜ = −6u uₓ − uₓₓₓ`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KdvCurrent {
    field: EvolutionJet,
    density: Expr,
    flux: Expr,
    gradient: Expr,
}

/// Exact local polynomial integration failed during the Lenard construction.
#[derive(Debug, Error)]
pub enum MagriError {
    #[error(transparent)]
    Differential(#[from] IntegrableError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error("expression is not polynomial in {0}")]
    NonPolynomial(String),
    #[error("the differential polynomial is not a total spatial derivative")]
    NoLocalPrimitive,
}

impl KdvCurrent {
    pub fn density(&self) -> &Expr {
        &self.density
    }

    pub fn flux(&self) -> &Expr {
        &self.flux
    }

    pub fn variational_gradient(&self) -> &Expr {
        &self.gradient
    }

    /// Evaluates `∂ₜρ + ∂ₓJ` on the KdV flow.
    pub fn conservation_residual(&self) -> Result<Expr, MagriError> {
        Ok(expand(
            &(self.field.dt(&self.density, &kdv_flow(&self.field))? + self.field.dx(&self.flux)?),
        )?)
    }

    /// Evaluates the Euler variational derivative of the density minus the stored gradient.
    pub fn variational_residual(&self) -> Result<Expr, MagriError> {
        let mut terms = Vec::new();
        for (order, variable) in self.field.variables(&self.density) {
            let mut term = diff(&self.density, &variable).map_err(IntegrableError::from)?;
            for _ in 0..order {
                term = -self.field.dx(&term)?;
            }
            terms.push(term);
        }
        Ok(expand(&(Expr::add(terms) - &self.gradient))?)
    }
}

/// Generates `H₀` through `H₄`, starting at `δH₀/δu = 1`, by the Lenard–Magri recursion.
///
/// The Poisson pair is `P₀ = Dₓ` and `P₁ = Dₓ³ + 4uDₓ + 2uₓ`. Spatial
/// integration constants are set to zero; densities are defined up to total derivatives.
pub fn kdv_hierarchy(field: &EvolutionJet) -> Result<Vec<KdvCurrent>, MagriError> {
    let mut result = Vec::with_capacity(5);
    let mut gradient = integer(1);
    let flow = kdv_flow(field);
    for order in 0..5 {
        let density = density_from_gradient(field, &gradient)?;
        let flux = spatial_primitive(field, &-field.dt(&density, &flow)?)?;
        result.push(KdvCurrent {
            field: field.clone(),
            density,
            flux,
            gradient: gradient.clone(),
        });
        if order < 4 {
            gradient = spatial_primitive(field, &second_poisson(field, &gradient)?)?;
        }
    }
    Ok(result)
}

fn kdv_flow(field: &EvolutionJet) -> Expr {
    -kdv_residual(field, &integer(0))
}

fn density_from_gradient(field: &EvolutionJet, gradient: &Expr) -> Result<Expr, MagriError> {
    let gradient = Polynomial::from_expr(gradient)?;
    // The homotopy integral ∫₀¹ g(su, suₓ, …) ds weights each monomial by 1/(degree+1).
    let terms = gradient
        .terms()
        .map(|(powers, coefficient)| {
            let degree: BigInt = powers.iter().copied().map(BigInt::from).sum();
            let scaled = Expr::from_normalized_rational(coefficient / (degree + 1));
            let factors = gradient
                .variables()
                .iter()
                .zip(powers.iter().copied())
                .filter(|&(_, power)| power != 0)
                .map(|(symbol, power)| Expr::pow(Expr::symbol(symbol.name()), power))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(scaled * Expr::mul(factors))
        })
        .collect::<Result<Vec<_>, ExprError>>()?;
    Ok(expand(&(field.at(0) * Expr::add(terms)))?)
}

fn spatial_primitive(field: &EvolutionJet, expression: &Expr) -> Result<Expr, MagriError> {
    let mut remaining = expand(expression)?;
    let mut primitive = integer(0);
    while !remaining.is_zero() {
        let (order, variable) = field
            .variables(&remaining)
            .pop()
            .ok_or(MagriError::NoLocalPrimitive)?;
        let previous = order.checked_sub(1).ok_or(MagriError::NoLocalPrimitive)?;
        let coefficient = diff(&remaining, &variable).map_err(IntegrableError::from)?;
        if coefficient.contains_symbol(&variable) {
            return Err(MagriError::NoLocalPrimitive);
        }
        let term = univariate_primitive(&coefficient, &field.symbol(previous))?;
        let reduced = expand(&(remaining - field.dx(&term)?))?;
        if field
            .variables(&reduced)
            .iter()
            .any(|(index, _)| *index >= order)
        {
            return Err(MagriError::NoLocalPrimitive);
        }
        remaining = reduced;
        primitive += term;
    }
    Ok(primitive)
}

fn second_poisson(field: &EvolutionJet, gradient: &Expr) -> Result<Expr, IntegrableError> {
    let first = field.dx(gradient)?;
    Ok(field.dx(&field.dx(&first)?)? + 4 * field.at(0) * first + 2 * field.at(1) * gradient)
}

fn univariate_primitive(expression: &Expr, variable: &Symbol) -> Result<Expr, MagriError> {
    let expression = expand(expression)?;
    let terms = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(&expression),
    };
    let integrals = terms
        .iter()
        .map(|term| {
            let factors = match term.view() {
                ExprView::Mul(factors) => factors,
                _ => std::slice::from_ref(term),
            };
            let mut coefficient = Vec::new();
            let mut power = BigInt::from(1);
            for factor in factors {
                match factor.view() {
                    ExprView::Symbol(symbol) if symbol == variable => power += 1,
                    ExprView::Pow { base, exponent }
                        if base.as_symbol() == Some(variable) && exponent.sign() != Sign::Minus =>
                    {
                        power += exponent
                    }
                    _ if factor.contains_symbol(variable) => {
                        return Err(MagriError::NonPolynomial(variable.name().to_owned()));
                    }
                    _ => coefficient.push(factor.clone()),
                }
            }
            coefficient.push(Expr::pow(Expr::symbol(variable.name()), power.clone())?);
            Ok(Expr::mul(coefficient).div(&Expr::integer(power))?)
        })
        .collect::<Result<Vec<_>, MagriError>>()?;
    Ok(Expr::add(integrals).with_conditions(expression.domain_conditions().iter().cloned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructs_and_certifies_five_kdv_currents() -> Result<(), MagriError> {
        let field = EvolutionJet::new("u");
        let currents = kdv_hierarchy(&field)?;
        assert_eq!(currents.len(), 5);
        assert_eq!(currents[0].density(), &field.at(0));
        assert_eq!(
            currents[0].flux(),
            &(field.at(2) + 3 * field.at(0) * field.at(0))
        );
        assert_eq!(currents[1].density(), &field.at(0).pow_i64(2)?);
        for (index, current) in currents.iter().enumerate() {
            assert!(current.conservation_residual()?.is_zero(), "H{index}");
            assert!(current.variational_residual()?.is_zero(), "H{index}");
        }
        for (index, pair) in currents.windows(2).enumerate() {
            let residual = field.dx(pair[1].variational_gradient())?
                - second_poisson(&field, pair[0].variational_gradient())?;
            assert!(expand(&residual)?.is_zero(), "Lenard step {index}");
        }
        let wrong = KdvCurrent {
            flux: integer(0),
            ..currents[0].clone()
        };
        assert!(!wrong.conservation_residual()?.is_zero());
        Ok(())
    }

    #[test]
    fn primitive_rejects_non_divergences() {
        let u = EvolutionJet::new("u");
        assert!(matches!(
            spatial_primitive(&u, &u.at(0)),
            Err(MagriError::NoLocalPrimitive)
        ));
        assert!(matches!(
            spatial_primitive(&u, &(&u.at(1) * &u.at(1))),
            Err(MagriError::NoLocalPrimitive)
        ));
    }
}
