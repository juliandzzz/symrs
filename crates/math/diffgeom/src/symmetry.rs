//! Metric symmetries and exact expressions along parameterized curves.

use std::collections::HashMap;

use symrs::{DomainCondition, Expr, Symbol, substitute};
use thiserror::Error;

use crate::GeometryError;
use crate::metric::{Connection, MetricTensor};
use crate::scalar::{check_expression, is_zero, negate, normalize, partial, scale};
use crate::tensor::CoordinateTensor;

pub mod geometric_flows;

/// Failure to construct a Killing first integral.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KillingConservedQuantityError {
    /// An invalid geometry input or an error from exact scalar operations.
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    /// At least one Killing residual did not normalize to exact zero.
    #[error("could not certify that the vector field is Killing")]
    NotKilling,
}

/// Returns the covariant tensor `L_ξ g`, whose vanishing is Killing’s equation.
///
/// # Errors
/// Returns an error for a different chart, a vector of incorrect variance, or
/// a failed exact differentiation or normalization.
pub fn killing_equations(
    metric: &MetricTensor,
    vector: &CoordinateTensor,
) -> Result<CoordinateTensor, GeometryError> {
    metric.killing_equations(vector)
}

/// Returns whether every component of `L_ξ g` normalizes to exact zero.
/// A `false` result can also indicate an identity outside the scalar normalizer.
///
/// # Errors
/// Returns the same errors as [`killing_equations`].
pub fn is_killing_vector(
    metric: &MetricTensor,
    vector: &CoordinateTensor,
) -> Result<bool, GeometryError> {
    metric.is_killing(vector)
}

/// Returns the conformal factor `ψ` when `L_ξ g = 2ψg` is certified.
///
/// The factor is `tr_g(L_ξ g) / (2d)` for chart dimension `d`. A Killing vector
/// has factor zero. `None` means a residual did not normalize to zero.
///
/// # Errors
/// Returns the same errors as [`killing_equations`] or an error during the
/// contraction or exact normalization of a conformal residual.
pub fn is_conformal_killing_vector(
    metric: &MetricTensor,
    vector: &CoordinateTensor,
) -> Result<Option<Expr>, GeometryError> {
    let derivative = killing_equations(metric, vector)?;
    let dimension = metric.dimension();
    let trace = (0..dimension)
        .flat_map(|i| (0..dimension).map(move |j| (i, j)))
        .map(|(i, j)| {
            Ok(Expr::mul([
                metric.inverse_component(i, j)?,
                derivative.at(&[i, j]).clone(),
            ]))
        })
        .sum::<Result<Expr, GeometryError>>()?;
    let psi = normalize(
        Expr::mul([Expr::rational(1, 2 * dimension)?, trace])
            .with_conditions(metric.domain_conditions().iter().cloned()),
    )?;
    let twice_psi = scale(psi.clone(), 2, 1);
    for i in 0..dimension {
        for j in i..dimension {
            let residual = normalize(Expr::add([
                derivative.at(&[i, j]).clone(),
                negate(Expr::mul([twice_psi.clone(), metric.component(i, j)?])),
            ]))?;
            if !is_zero(&residual) {
                return Ok(None);
            }
        }
    }
    Ok(Some(psi))
}

/// Returns the affine geodesic residuals `ẍⁱ + Γⁱⱼₖ(x) ẋʲ ẋᵏ` for a curve.
///
/// Supply one differentiable coordinate expression per chart coordinate, in
/// chart order. The returned expressions are the left sides of equations to
/// set equal to zero; this does not solve the ODE or prove chart membership.
/// For a formal, unsolved coordinate function `q(s)`, pass `Derivative(0, q, s)`.
///
/// # Errors
/// Returns an error for an incorrect number of coordinate expressions, failed
/// differentiation or substitution, or exhausted exact-work bounds.
pub fn geodesic_equations(
    connection: &Connection,
    affine_param: &Symbol,
    coord_funcs: &[Expr],
) -> Result<Vec<Expr>, GeometryError> {
    let curve = ParametricCurve::new(
        connection.chart_substitution(coord_funcs)?,
        connection.domain_conditions(),
        affine_param,
        coord_funcs,
    )?;
    curve.geodesic_residuals(connection)
}

/// Returns `g(ξ, ẋ)` along a curve after certifying that `ξ` is Killing.
///
/// This contraction is constant along affinely parameterized geodesics on the
/// regular domain. The supplied curve is not itself checked to be a geodesic.
///
/// # Errors
/// Returns [`KillingConservedQuantityError::NotKilling`] when a Killing residual
/// does not normalize to zero, or propagates geometry errors from the Killing
/// check or curve evaluation.
pub fn killing_conserved_quantity(
    metric: &MetricTensor,
    vector: &CoordinateTensor,
    affine_param: &Symbol,
    coord_funcs: &[Expr],
) -> Result<Expr, KillingConservedQuantityError> {
    if !is_killing_vector(metric, vector)? {
        return Err(KillingConservedQuantityError::NotKilling);
    }
    let curve = ParametricCurve::new(
        metric.chart_substitution(coord_funcs)?,
        metric.domain_conditions(),
        affine_param,
        coord_funcs,
    )?;
    Ok(curve.killing_contraction(metric, vector)?)
}

struct ParametricCurve<'a> {
    affine_param: &'a Symbol,
    position: HashMap<Expr, Expr>,
    velocity: Vec<Expr>,
    metric_domain: Vec<DomainCondition>,
}

impl<'a> ParametricCurve<'a> {
    fn new(
        position: HashMap<Expr, Expr>,
        domain: &[DomainCondition],
        affine_param: &'a Symbol,
        coord_funcs: &[Expr],
    ) -> Result<Self, GeometryError> {
        let velocity = coord_funcs
            .iter()
            .map(|coordinate| partial(coordinate, affine_param))
            .collect::<Result<_, _>>()?;
        let metric_domain = substitute(
            &Expr::integer(0).with_conditions(domain.iter().cloned()),
            &position,
        )?
        .domain_conditions()
        .to_vec();
        Ok(Self {
            affine_param,
            position,
            velocity,
            metric_domain,
        })
    }

    fn geodesic_residuals(&self, connection: &Connection) -> Result<Vec<Expr>, GeometryError> {
        let acceleration = self
            .velocity
            .iter()
            .map(|v| partial(v, self.affine_param))
            .collect::<Result<Vec<_>, _>>()?;
        connection
            .geodesic_residuals(&self.velocity, &acceleration, |gamma| self.pull_back(gamma))?
            .into_iter()
            .map(|residual| {
                let residual = self.restrict(residual);
                check_expression(&residual)?;
                Ok(residual)
            })
            .collect()
    }

    fn killing_contraction(
        &self,
        metric: &MetricTensor,
        vector: &CoordinateTensor,
    ) -> Result<Expr, GeometryError> {
        let mut terms = Vec::with_capacity(metric.dimension());
        for (j, velocity) in self.velocity.iter().enumerate() {
            let mut covector = Vec::with_capacity(metric.dimension());
            for i in 0..metric.dimension() {
                covector.push(Expr::mul([
                    metric.component(i, j)?,
                    vector.at(&[i]).clone(),
                ]));
            }
            terms.push(Expr::mul([
                self.pull_back(&Expr::add(covector))?,
                velocity.clone(),
            ]));
        }
        normalize(self.restrict(Expr::add(terms)))
    }

    fn pull_back(&self, coefficient: &Expr) -> Result<Expr, GeometryError> {
        Ok(substitute(coefficient, &self.position)?)
    }

    fn restrict(&self, value: Expr) -> Expr {
        value.with_conditions(self.metric_domain.iter().cloned())
    }
}

#[cfg(test)]
mod tests;
