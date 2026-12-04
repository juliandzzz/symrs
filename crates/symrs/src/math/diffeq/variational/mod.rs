//! Formal higher-order variational calculus on symmetric jets.

use std::collections::BTreeSet;

use num_traits::Zero;
use thiserror::Error;

use crate::{DifferentiationError, Expr, Symbol, differentiate, free_symbols, simplify_full};

mod endpoint;
mod jet;
mod noether;
mod second_order;

pub use endpoint::EndpointTerms;
pub use jet::JetSpace;
pub use noether::{NoetherCurrent, NoetherIdentity};

use jet::Coordinate;

/// Failure in a formal variational calculation or certificate.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum VariationalError {
    #[error("a jet layout requires at least one independent axis and one field")]
    EmptyJetLayout,
    #[error("duplicate or reserved symbol in the jet layout: {0}")]
    InvalidLayoutSymbol(Symbol),
    #[error("unknown dependent field: {0}")]
    UnknownField(Symbol),
    #[error("not a variable or a declared constant parameter of this jet space: {0}")]
    UnknownVariable(Symbol),
    #[error("{role} has dimension {actual}; expected {expected}")]
    Dimension {
        role: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("jet order exceeds usize")]
    OrderOverflow,
    #[error("jet {symbol} has order {order}; maximum order here is {maximum}")]
    JetOrder {
        symbol: Symbol,
        order: usize,
        maximum: usize,
    },
    #[error("endpoint calculus requires exactly one independent axis")]
    NotTemporal,
    #[error("cannot allocate natural endpoint coefficients for the declared jet order")]
    EndpointCapacity,
    #[error("isoperimetric multiplier must be a distinct, unused, declared parameter: {0}")]
    InvalidMultiplier(Symbol),
    #[error("could not certify the Noether {identity} identity; residual: {residual}")]
    UncertifiedNoether {
        identity: NoetherIdentity,
        residual: Expr,
        source: Box<crate::TransformError>,
    },
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] crate::ExprError),
    #[error(transparent)]
    Matrix(#[from] crate::SymbolicMatrixError),
}

/// A Lagrangian density of declared finite jet order on a validated jet space.
///
/// The declared order may exceed the density's actual order, in which case
/// absent highest derivatives are treated as degenerate, not inferred.
#[derive(Clone, Debug)]
pub struct VariationalProblem<'a> {
    jet: &'a JetSpace,
    density: Expr,
    order: usize,
}

impl<'a> VariationalProblem<'a> {
    /// Declares the density and its highest allowed formal jet order.
    ///
    /// # Errors
    /// Rejects undeclared variables or jets above the declared order.
    pub fn new(jet: &'a JetSpace, order: usize, density: Expr) -> Result<Self, VariationalError> {
        jet.validate(&density, Some(order))?;
        Ok(Self {
            jet,
            density,
            order,
        })
    }

    /// Returns the Lagrangian density.
    pub fn density(&self) -> &Expr {
        &self.density
    }

    /// Returns one residual `E_a(L) = sum_α (-D)^α ∂L/∂q^a_α` per field.
    /// Mixed partials are represented once, without multinomial factors.
    ///
    /// # Errors
    /// Propagates symbolic differentiation errors or an overflowing jet order.
    pub fn euler_lagrange(&self) -> Result<Vec<Expr>, VariationalError> {
        let mut terms = vec![vec![guarded_zero(&self.density)]; self.jet.field_count()];
        for partial in self.partials(&self.density)? {
            let derivative = self
                .jet
                .apply_derivative(&partial.value, &partial.coordinate.orders)?;
            let signed = if partial.coordinate.order % 2 == 0 {
                derivative
            } else {
                neg(derivative)
            };
            terms[partial.coordinate.field].push(signed);
        }
        Ok(terms.into_iter().map(sum).collect())
    }

    /// Adds `Σ λ_i g_i` for fixed integral constraints `∫g_i = c_i`.
    ///
    /// The pairs are `(multiplier, constraint density)`. The targets remain
    /// separate integral equations; `-Σ λ_i c_i` is an action constant, not
    /// a term to insert into the augmented density.
    ///
    /// # Errors
    /// Each constraint must fit this jet order. Multipliers must be distinct
    /// declared parameters absent from the objective and all constraint densities.
    pub fn isoperimetric_augmentation(
        &self,
        constraints: &[(Symbol, Expr)],
    ) -> Result<Self, VariationalError> {
        let mut multipliers = BTreeSet::new();
        let mut used = free_symbols(&self.density);
        for (_, density) in constraints {
            self.jet.validate(density, Some(self.order))?;
            used.extend(free_symbols(density));
        }
        for (multiplier, _) in constraints {
            if !self.jet.is_parameter(multiplier)
                || used.contains(multiplier)
                || !multipliers.insert(multiplier)
            {
                return Err(VariationalError::InvalidMultiplier(multiplier.clone()));
            }
        }
        let terms = constraints.iter().map(|(multiplier, density)| {
            Expr::mul([Expr::symbol(multiplier.name()), density.clone()])
        });
        Ok(Self {
            density: sum(std::iter::once(self.density.clone()).chain(terms)),
            ..*self
        })
    }

    fn validate_components(
        &self,
        components: &[Expr],
        count: usize,
        role: &'static str,
        maximum: Option<usize>,
    ) -> Result<(), VariationalError> {
        check_size(components.len(), count, role)?;
        for component in components {
            self.jet.validate(component, maximum)?;
        }
        Ok(())
    }

    fn prolonged(
        &self,
        partials: &[JetPartial],
        direction: &[Expr],
    ) -> Result<Vec<Expr>, VariationalError> {
        partials
            .iter()
            .map(|partial| {
                let coordinate = &partial.coordinate;
                self.jet
                    .apply_derivative(&direction[coordinate.field], &coordinate.orders)
            })
            .collect()
    }

    fn partials(&self, expression: &Expr) -> Result<Vec<JetPartial>, VariationalError> {
        let mut partials = Vec::new();
        for symbol in free_symbols(expression) {
            if let Some(coordinate) = self.jet.resolve(&symbol)? {
                partials.push(JetPartial {
                    coordinate,
                    value: differentiate(expression, &symbol)?,
                    symbol,
                });
            }
        }
        Ok(partials)
    }
}

struct JetPartial {
    coordinate: Coordinate,
    symbol: Symbol,
    value: Expr,
}

fn check_size(actual: usize, expected: usize, role: &'static str) -> Result<(), VariationalError> {
    if actual != expected {
        return Err(VariationalError::Dimension {
            role,
            expected,
            actual,
        });
    }
    Ok(())
}

fn guarded_zero(expression: &Expr) -> Expr {
    Expr::integer(0).with_conditions(expression.domain_conditions().iter().cloned())
}

fn is_zero(expression: &Expr) -> bool {
    expression.as_rational().is_some_and(Zero::is_zero)
}

fn neg(expression: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression])
}

fn sum(terms: impl IntoIterator<Item = Expr>) -> Expr {
    simplify_full(&Expr::add(terms), None)
}

#[cfg(test)]
mod tests;
