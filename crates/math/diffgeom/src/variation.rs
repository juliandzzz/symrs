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
mod tests {
    use super::*;
    use crate::scalar::is_zero;
    use crate::{Chart, Signature};

    #[test]
    fn linear_f_r_recovers_schwarzschild_vacuum() {
        let metric = MetricTensor::schwarzschild(Expr::symbol("M")).unwrap();
        let lhs = f_r(&metric, &Expr::symbol("R"), &Symbol::new("R")).unwrap();

        assert_eq!(lhs.variance(), (0, 2));
        assert!(lhs.is_zero(), "metric lhs: {lhs:?}");
    }

    #[test]
    fn cosmological_constant_matches_equivalent_curvature_lagrangian() {
        let metric = flat_flrw();
        let lambda = Expr::symbol("Lambda");
        let f = Expr::add([Expr::symbol("R"), scale(lambda.clone(), -2, 1)]);
        let lhs = einstein_hilbert(&metric, &lambda).unwrap();
        let alternative = f_r(&metric, &f, &Symbol::new("R")).unwrap();

        assert_expr(&at_time(lhs.component(&[0, 0]).unwrap(), 0), negate(lambda));
        for mu in 0..metric.dimension() {
            for nu in 0..metric.dimension() {
                assert_expr(
                    lhs.component(&[mu, nu]).unwrap(),
                    alternative.component(&[mu, nu]).unwrap().clone(),
                );
            }
        }
        assert!(covariant_divergence(&metric, &lhs).unwrap().is_zero());
    }

    #[test]
    fn quadratic_f_r_is_conserved_at_nonconstant_curvature() {
        let metric = flat_flrw();
        let formal_r = Expr::symbol("R");
        let alpha = Expr::symbol("alpha");
        let f = Expr::add([
            formal_r.clone(),
            Expr::mul([alpha.clone(), Expr::pow(formal_r, 2).unwrap()]),
        ]);
        let lhs = f_r(&metric, &f, &Symbol::new("R")).unwrap();

        let ricci_scalar = metric.ricci_scalar().unwrap();
        assert!(!is_zero(
            &partial(&ricci_scalar, &Symbol::new("t")).unwrap()
        ));
        let correction = scale(alpha, -72, 1);
        assert_expr(
            &at_time(lhs.component(&[0, 0]).unwrap(), 0),
            correction.clone(),
        );
        assert_expr(
            &at_time(lhs.component(&[1, 1]).unwrap(), 0),
            Expr::add([Expr::integer(-4), correction]),
        );
        let divergence = covariant_divergence(&metric, &lhs).unwrap();
        assert!(divergence.is_zero(), "metric divergence: {divergence:?}");
    }

    #[test]
    fn brans_dicke_metric_is_not_conserved_off_shell_but_satisfies_noether_identity() {
        let metric = flat_flrw();
        let phi = scale_factor();
        let omega = Expr::symbol("omega");
        let beta = Expr::symbol("beta");
        let potential = Expr::mul([beta.clone(), Expr::pow(Expr::symbol("Phi"), 2).unwrap()]);
        let equations =
            brans_dicke(&metric, &phi, &omega, &potential, &Symbol::new("Phi")).unwrap();

        assert_expr(
            &at_time(equations.metric_lhs().component(&[0, 0]).unwrap(), 1),
            Expr::add([
                Expr::integer(12),
                negate(omega.clone()),
                scale(beta.clone(), -2, 1),
            ]),
        );
        let scalar_at_one = Expr::add([Expr::integer(12), scale(omega, -7, 1), scale(beta, -4, 1)]);
        assert_expr(&at_time(equations.scalar_lhs(), 1), scalar_at_one.clone());
        let divergence = equations.metric_divergence().unwrap();
        assert!(!divergence.is_zero());
        assert_expr(
            &at_time(divergence.component(&[0]).unwrap(), 1),
            negate(scalar_at_one),
        );
        let noether = equations.noether_residual().unwrap();
        assert!(noether.is_zero(), "Noether residual: {noether:?}");
    }

    #[test]
    fn divergence_contracts_the_derivative_and_first_tensor_slot_in_a_null_basis() {
        let chart = Chart::new(["x", "y"].into_iter().map(Symbol::new).collect()).unwrap();
        let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
        let (zero, one) = (Expr::integer(0), Expr::integer(1));
        let metric = MetricTensor::new(
            chart.clone(),
            vec![vec![zero.clone(), one.clone()], vec![one, zero.clone()]],
        )
        .unwrap();
        let tensor = CoordinateTensor::from_components(
            chart,
            0,
            2,
            vec![
                zero.clone(),
                Expr::pow(y.clone(), 2).unwrap(),
                Expr::pow(x.clone(), 3).unwrap(),
                zero,
            ],
        )
        .unwrap();

        let divergence = covariant_divergence(&metric, &tensor).unwrap();
        assert_eq!(divergence.variance(), (0, 1));
        assert_expr(
            divergence.component(&[0]).unwrap(),
            scale(Expr::pow(x, 2).unwrap(), 3, 1),
        );
        assert_expr(divergence.component(&[1]).unwrap(), scale(y, 2, 1));
        assert!(matches!(
            covariant_divergence(&metric, &divergence),
            Err(GeometryError::Variance { .. })
        ));
        assert!(matches!(
            covariant_divergence(&MetricTensor::minkowski(2).unwrap(), &tensor),
            Err(GeometryError::ChartMismatch)
        ));
    }

    #[test]
    fn vacuum_actions_reject_explicit_chart_dependence() {
        let metric = MetricTensor::minkowski(2).unwrap();
        let time = Expr::symbol("t");
        let one = Expr::integer(1);
        let zero = Expr::integer(0);
        let r = Symbol::new("R");
        let field = Symbol::new("Phi");

        assert!(matches!(
            einstein_hilbert(&metric, &time),
            Err(GeometryError::CoordinateDependentParameter {
                parameter: "lambda",
                ..
            })
        ));
        assert!(matches!(
            f_r(&metric, &time, &r),
            Err(GeometryError::CoordinateDependentParameter {
                parameter: "f(R)",
                ..
            })
        ));
        assert!(matches!(
            brans_dicke(&metric, &one, &time, &zero, &field),
            Err(GeometryError::CoordinateDependentParameter {
                parameter: "omega",
                ..
            })
        ));
        assert!(matches!(
            brans_dicke(&metric, &one, &zero, &time, &field),
            Err(GeometryError::CoordinateDependentParameter {
                parameter: "V(phi)",
                ..
            })
        ));
    }

    fn flat_flrw() -> MetricTensor {
        let chart =
            Chart::new(["t", "x", "y", "z"].into_iter().map(Symbol::new).collect()).unwrap();
        let scale_squared = Expr::pow(scale_factor(), 2).unwrap();
        let mut rows = vec![vec![Expr::integer(0); 4]; 4];
        rows[0][0] = Expr::integer(-1);
        for (i, row) in rows.iter_mut().enumerate().skip(1) {
            row[i] = scale_squared.clone();
        }
        MetricTensor::with_signature(chart, rows, Signature::new(3, 1)).unwrap()
    }

    fn scale_factor() -> Expr {
        Expr::add([Expr::integer(1), Expr::pow(Expr::symbol("t"), 2).unwrap()])
    }

    fn at_time(expr: &Expr, time: i64) -> Expr {
        substitute(expr, &substitution(&Symbol::new("t"), &Expr::integer(time))).unwrap()
    }

    fn assert_expr(actual: &Expr, expected: Expr) {
        let difference = normalize(Expr::add([actual.clone(), negate(expected.clone())])).unwrap();
        assert!(
            is_zero(&difference),
            "actual: {actual}; expected: {expected}"
        );
    }
}
