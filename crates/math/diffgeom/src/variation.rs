//! Vacuum metric field equations and their covariant conservation identities.

use std::collections::HashMap;

use symrs::{Expr, Symbol, substitute};

use crate::metric::{Connection, MetricTensor};
use crate::scalar::{check_expression, negate, normalize, partial, scale};
use crate::{CoordinateTensor, GeometryError};

/// Euler–Lagrange left-hand sides of the vacuum Brans–Dicke action.
///
/// The normalization is δS = ∫√|g| (E_μν δg^μν + E_φ δφ) up to a boundary
/// term, for S = ∫√|g| [φR − ω(∇φ)²/φ − V(φ)].
#[derive(Debug)]
pub struct BransDickeEquations {
    metric_lhs: CoordinateTensor,
    scalar_lhs: Expr,
    gradient: CoordinateTensor,
    connection: Connection,
}

/// Einstein–Hilbert metric left-hand side G_μν + Λg_μν, for the action
/// density √|g|(R − 2Λ). The cosmological constant may be symbolic.
///
/// # Errors
/// Returns an error for chart-dependent `lambda` or if exact computation fails.
pub fn einstein_hilbert(
    metric: &MetricTensor,
    lambda: &Expr,
) -> Result<CoordinateTensor, GeometryError> {
    require_constant_parameters(metric, "lambda", lambda, None)?;
    let einstein = metric.einstein_tensor()?;
    metric.tensor_from_fn(0, 2, |indices| {
        normalize(Expr::add([
            einstein.at(indices).clone(),
            Expr::mul([lambda.clone(), metric.component(indices[0], indices[1])?]),
        ]))
    })
}

/// Metric left-hand side for the action density √|g|f(R):
/// f′(R)R_μν − ½g_μνf(R) + (g_μν□ − ∇_μ∇_ν)f′(R).
///
/// `curvature_symbol` is the formal argument of `f`, differentiated before
/// substituting the Ricci scalar. Other symbols are chart-independent parameters.
///
/// # Errors
/// Returns an error for explicit chart dependence or if exact computation fails.
pub fn f_r(
    metric: &MetricTensor,
    f: &Expr,
    curvature_symbol: &Symbol,
) -> Result<CoordinateTensor, GeometryError> {
    require_constant_parameters(metric, "f(R)", f, Some(curvature_symbol))?;
    let derivative = partial(f, curvature_symbol)?;
    let connection = metric.connection()?;
    let curvature = connection.curvature()?;
    let value = curvature.evaluate_at_ricci_scalar(f, curvature_symbol)?;
    let slope = curvature.evaluate_at_ricci_scalar(&derivative, curvature_symbol)?;
    let derivatives = ScalarDerivatives::new(metric, &connection, &slope)?;
    let algebraic = curvature.weighted_ricci(&slope, &scale(value, -1, 2))?;
    algebraic.try_map_components(|indices, component| {
        let g = metric.component(indices[0], indices[1])?;
        normalize(Expr::add([
            component.clone(),
            derivatives.metric_correction(&g, indices),
        ]))
    })
}

/// Vacuum Brans–Dicke equations with constant `omega` and nonzero scalar field `phi`.
///
/// `potential` represents V in its formal argument `field_symbol`; other symbols
/// are chart-independent parameters. The scalar left-hand side is the action
/// derivative R + 2ω□φ/φ − ω(∇φ)²/φ² − V′(φ), not a trace-reduced equation.
///
/// # Errors
/// Returns an error for explicit chart dependence in `omega` or `potential`, an
/// identically zero `phi`, or if exact computation fails.
pub fn brans_dicke(
    metric: &MetricTensor,
    phi: &Expr,
    omega: &Expr,
    potential: &Expr,
    field_symbol: &Symbol,
) -> Result<BransDickeEquations, GeometryError> {
    require_constant_parameters(metric, "omega", omega, None)?;
    require_constant_parameters(metric, "V(phi)", potential, Some(field_symbol))?;
    let phi = normalize(phi.clone())?;
    let inverse_phi = Expr::pow(phi.clone(), -1)?;
    let kinetic_weight = Expr::mul([omega.clone(), inverse_phi.clone()]);
    let substitutions = substitution(field_symbol, &phi);
    let potential_derivative = substitute(&partial(potential, field_symbol)?, &substitutions)?;
    let potential = substitute(potential, &substitutions)?;
    let connection = metric.connection()?;
    let curvature = connection.curvature()?;
    let einstein = curvature.einstein()?;
    let derivatives = ScalarDerivatives::new(metric, &connection, &phi)?;
    let gradient_norm = contract_inverse(metric, |mu, nu| derivatives.gradient_product(mu, nu))?;
    let metric_lhs = metric.tensor_from_fn(0, 2, |indices| {
        let (mu, nu) = (indices[0], indices[1]);
        let g = metric.component(mu, nu)?;
        let kinetic_tensor = Expr::add([
            derivatives.gradient_product(mu, nu),
            scale(Expr::mul([g.clone(), gradient_norm.clone()]), -1, 2),
        ]);
        normalize(Expr::add([
            Expr::mul([phi.clone(), einstein.at(indices).clone()]),
            derivatives.metric_correction(&g, indices),
            negate(Expr::mul([kinetic_weight.clone(), kinetic_tensor])),
            scale(Expr::mul([g, potential.clone()]), 1, 2),
        ]))
    })?;
    let scalar_lhs = normalize(Expr::add([
        curvature.ricci_scalar().clone(),
        scale(
            Expr::mul([kinetic_weight.clone(), derivatives.laplacian]),
            2,
            1,
        ),
        negate(Expr::mul([kinetic_weight, inverse_phi, gradient_norm])),
        negate(potential_derivative),
    ]))?;
    Ok(BransDickeEquations {
        metric_lhs,
        scalar_lhs,
        gradient: derivatives.gradient,
        connection,
    })
}

/// Computes the covector ∇^μ T_μν using the metric’s Levi–Civita connection.
/// `tensor` need not be symmetric. Use [`CoordinateTensor::is_zero`] to check
/// whether the computed divergence vanishes exactly on its domain.
///
/// # Errors
/// Returns an error for a different chart, variance other than (0, 2), or if
/// exact computation fails.
pub fn covariant_divergence(
    metric: &MetricTensor,
    tensor: &CoordinateTensor,
) -> Result<CoordinateTensor, GeometryError> {
    metric.connection()?.covariant_divergence(tensor)
}

impl BransDickeEquations {
    /// E_μν, the covariant metric left-hand side.
    pub fn metric_lhs(&self) -> &CoordinateTensor {
        &self.metric_lhs
    }

    /// E_φ, the scalar left-hand side in the action normalization.
    pub fn scalar_lhs(&self) -> &Expr {
        &self.scalar_lhs
    }

    /// Computes ∇^μE_μν directly from the metric left-hand side. It vanishes
    /// on the scalar shell, but generally not off shell.
    ///
    /// # Errors
    /// Returns an error if exact computation fails.
    pub fn metric_divergence(&self) -> Result<CoordinateTensor, GeometryError> {
        self.connection.covariant_divergence(&self.metric_lhs)
    }

    /// Computes the off-shell Noether residual ∇^μE_μν + ½E_φ ∂_νφ.
    /// Check it with [`CoordinateTensor::is_zero`].
    ///
    /// # Errors
    /// Returns an error if exact computation fails.
    pub fn noether_residual(&self) -> Result<CoordinateTensor, GeometryError> {
        let divergence = self.metric_divergence()?;
        divergence.try_map_components(|indices, component| {
            normalize(Expr::add([
                component.clone(),
                scale(
                    Expr::mul([self.scalar_lhs.clone(), self.gradient.at(indices).clone()]),
                    1,
                    2,
                ),
            ]))
        })
    }
}

fn require_constant_parameters(
    metric: &MetricTensor,
    parameter: &'static str,
    expression: &Expr,
    formal_argument: Option<&Symbol>,
) -> Result<(), GeometryError> {
    check_expression(expression)?;
    for axis in 0..metric.dimension() {
        let coordinate = metric.coordinate(axis)?;
        if Some(coordinate) != formal_argument && expression.contains_symbol(coordinate) {
            return Err(GeometryError::CoordinateDependentParameter {
                parameter,
                coordinate: coordinate.name().to_owned(),
            });
        }
    }
    Ok(())
}

fn substitution(argument: &Symbol, value: &Expr) -> HashMap<Expr, Expr> {
    HashMap::from([(Expr::symbol(argument.name()), value.clone())])
}

struct ScalarDerivatives {
    gradient: CoordinateTensor,
    hessian: CoordinateTensor,
    laplacian: Expr,
}

impl ScalarDerivatives {
    fn new(
        metric: &MetricTensor,
        connection: &Connection,
        field: &Expr,
    ) -> Result<Self, GeometryError> {
        let gradient = metric.tensor_from_fn(0, 1, |indices| {
            partial(field, metric.coordinate(indices[0])?)
        })?;
        let hessian = connection.covariant_derivative(&gradient)?;
        let laplacian = contract_inverse(metric, |mu, nu| hessian.at(&[mu, nu]).clone())?;
        Ok(Self {
            gradient,
            hessian,
            laplacian,
        })
    }

    fn metric_correction(&self, metric_component: &Expr, indices: &[usize]) -> Expr {
        Expr::add([
            Expr::mul([metric_component.clone(), self.laplacian.clone()]),
            negate(self.hessian.at(indices).clone()),
        ])
    }

    fn gradient_product(&self, mu: usize, nu: usize) -> Expr {
        Expr::mul([
            self.gradient.at(&[mu]).clone(),
            self.gradient.at(&[nu]).clone(),
        ])
    }
}

fn contract_inverse(
    metric: &MetricTensor,
    component: impl Fn(usize, usize) -> Expr,
) -> Result<Expr, GeometryError> {
    let n = metric.dimension();
    let sum = (0..n)
        .flat_map(|mu| (0..n).map(move |nu| (mu, nu)))
        .map(|(mu, nu)| {
            Ok(Expr::mul([
                metric.inverse_component(mu, nu)?,
                component(mu, nu),
            ]))
        })
        .sum::<Result<Expr, GeometryError>>()?;
    normalize(sum)
}

#[cfg(test)]
mod tests;
