//! Metric symmetries and exact expressions along parameterized curves.

use std::collections::HashMap;

use symrs::{DomainCondition, Expr, Symbol, substitute};
use thiserror::Error;

use crate::GeometryError;
use crate::metric::{Connection, MetricTensor};
use crate::scalar::{check_expression, is_zero, negate, normalize, partial_curve, scale};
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
            .map(|coordinate| partial_curve(coordinate, affine_param))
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
            .map(|v| partial_curve(v, self.affine_param))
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
mod tests {
    use symrs::math::DifferentiationError;
    use symrs::{DomainCondition, Expr, Symbol};

    use super::{
        KillingConservedQuantityError, geodesic_equations, is_conformal_killing_vector,
        is_killing_vector, killing_conserved_quantity, killing_equations,
    };
    use crate::scalar::{is_zero, negate, normalize, partial, scale};
    use crate::{Chart, CoordinateTensor, GeometryError, MetricTensor};

    #[test]
    fn schwarzschild_time_translation_and_axial_rotation_give_first_integrals() {
        let mass = Expr::symbol("M");
        let metric = MetricTensor::schwarzschild(mass.clone()).unwrap();
        let parameter = Symbol::new("s");
        let s = Expr::symbol("s");
        let radius = Expr::add([s.clone(), Expr::integer(3)]);
        let coords = [
            Expr::pow(s.clone(), 2).unwrap(),
            radius.clone(),
            s.clone(),
            Expr::pow(s.clone(), 3).unwrap(),
        ];
        let one_minus_rs_over_r = Expr::add([
            Expr::integer(1),
            Expr::mul([
                Expr::integer(-2),
                mass,
                Expr::pow(radius.clone(), -1).unwrap(),
            ]),
        ]);
        let time_integral = Expr::mul([Expr::integer(-2), s.clone(), one_minus_rs_over_r]);
        let angular_integral = Expr::mul([
            Expr::integer(3),
            Expr::pow(s.clone(), 2).unwrap(),
            Expr::pow(radius, 2).unwrap(),
            Expr::pow(Expr::apply("sin", [s]), 2).unwrap(),
        ]);
        for (axis, expected) in [(0, time_integral), (3, angular_integral)] {
            let field = vector(
                &metric,
                (0..4)
                    .map(|i| Expr::integer(i64::from(i == axis)))
                    .collect(),
            );
            let equations = killing_equations(&metric, &field).unwrap();
            assert_eq!(equations.variance(), (0, 2));
            assert!(equations.is_zero());
            assert!(is_killing_vector(&metric, &field).unwrap());
            assert!(is_zero(
                &is_conformal_killing_vector(&metric, &field)
                    .unwrap()
                    .unwrap()
            ));
            let integral =
                killing_conserved_quantity(&metric, &field, &parameter, &coords).unwrap();
            assert_expr(&integral, expected);
            assert!(
                integral
                    .free_symbols_iter()
                    .all(|symbol| matches!(symbol.name(), "M" | "s"))
            );
        }
    }

    #[test]
    fn killing_contraction_includes_off_diagonal_metric_entries() {
        let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
        let metric = MetricTensor::new(
            chart,
            vec![
                vec![Expr::integer(2), Expr::integer(1)],
                vec![Expr::integer(1), Expr::integer(1)],
            ],
        )
        .unwrap();
        let field = vector(&metric, vec![Expr::integer(1), Expr::integer(0)]);
        let s = Expr::symbol("s");
        let quadratic = Expr::pow(s.clone(), 2).unwrap();
        let cubic = Expr::pow(s.clone(), 3).unwrap();
        let integral = killing_conserved_quantity(
            &metric,
            &field,
            &Symbol::new("s"),
            &[quadratic.clone(), cubic],
        )
        .unwrap();
        assert_expr(
            &integral,
            Expr::add([scale(s, 4, 1), scale(quadratic, 3, 1)]),
        );
    }

    #[test]
    fn conformal_factor_uses_the_full_metric_trace() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
        let metric = MetricTensor::new(
            chart,
            vec![
                vec![Expr::integer(2), Expr::integer(1)],
                vec![Expr::integer(1), Expr::integer(1)],
            ],
        )
        .unwrap();
        // X = x, Y = x+y gives g = dX²+dY². The vector in (X,Y) is (X²−Y², 2XY).
        let sum = Expr::add([x.clone(), y]);
        let first = Expr::add([
            Expr::pow(x.clone(), 2).unwrap(),
            negate(Expr::pow(sum.clone(), 2).unwrap()),
        ]);
        let second = Expr::add([
            scale(Expr::mul([x.clone(), sum]), 2, 1),
            negate(first.clone()),
        ]);
        let field = vector(&metric, vec![first, second]);
        assert!(!is_killing_vector(&metric, &field).unwrap());
        let psi = is_conformal_killing_vector(&metric, &field)
            .unwrap()
            .unwrap();
        assert_expr(&psi, scale(x, 2, 1));
    }

    #[test]
    fn trace_free_shear_is_neither_killing_nor_conformal() {
        let metric = MetricTensor::minkowski(2).unwrap();
        let x = Expr::symbol(metric.chart().coordinates()[1].name());
        let field = vector(&metric, vec![x, Expr::integer(0)]);
        let equations = killing_equations(&metric, &field).unwrap();
        for axis in 0..2 {
            assert!(is_zero(equations.component(&[axis, axis]).unwrap()));
        }
        assert_expr(equations.component(&[0, 1]).unwrap(), Expr::integer(-1));
        assert!(!is_killing_vector(&metric, &field).unwrap());
        assert!(
            is_conformal_killing_vector(&metric, &field)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            killing_conserved_quantity(
                &metric,
                &field,
                &Symbol::new("s"),
                &[Expr::integer(0), Expr::integer(1)],
            ),
            Err(KillingConservedQuantityError::NotKilling)
        ));
    }

    #[test]
    fn geodesic_residuals_differentiate_curve_and_substitute_only_the_connection() {
        let metric = MetricTensor::new(
            Chart::new(vec![Symbol::new("r"), Symbol::new("theta")]).unwrap(),
            vec![
                vec![Expr::integer(1), Expr::integer(0)],
                vec![Expr::integer(0), Expr::pow(Expr::symbol("r"), 2).unwrap()],
            ],
        )
        .unwrap();
        // The affine parameter deliberately has the same spelling as a chart symbol.
        let parameter = Symbol::new("r");
        let s = Expr::symbol("r");
        let radius = Expr::add([s.clone(), Expr::integer(1)]);
        let squared_parameter = Expr::pow(s.clone(), 2).unwrap();
        let residuals = geodesic_equations(
            &metric.connection().unwrap(),
            &parameter,
            &[radius.clone(), squared_parameter.clone()],
        )
        .unwrap();
        assert_expr(
            &residuals[0],
            scale(Expr::mul([radius.clone(), squared_parameter]), -4, 1),
        );
        assert_expr(
            &residuals[1],
            Expr::add([
                Expr::integer(2),
                Expr::mul([Expr::integer(4), s, Expr::pow(radius, -1).unwrap()]),
            ]),
        );
    }

    #[test]
    fn nonlinear_affine_geodesic_has_constant_killing_contraction() {
        let chart = Chart::new(vec![Symbol::new("u")]).unwrap();
        let u = Expr::symbol("u");
        let metric =
            MetricTensor::new(chart, vec![vec![Expr::pow(u.clone(), -4).unwrap()]]).unwrap();
        let field = vector(&metric, vec![Expr::pow(u, 2).unwrap()]);
        let parameter = Symbol::new("s");
        let s = Expr::symbol("s");
        let coord_funcs = [Expr::pow(s.clone(), -1).unwrap()];
        let residuals =
            geodesic_equations(&metric.connection().unwrap(), &parameter, &coord_funcs).unwrap();
        assert!(residuals.iter().all(is_zero));

        let first_integral =
            killing_conserved_quantity(&metric, &field, &parameter, &coord_funcs).unwrap();
        assert_expr(&first_integral, Expr::integer(-1));
        assert!(is_zero(&partial(&first_integral, &parameter).unwrap()));
        assert!(
            first_integral
                .domain_conditions()
                .contains(&DomainCondition::NonZero(s))
        );
    }

    #[test]
    fn formal_coordinate_function_retains_its_own_derivative_family() {
        let chart = Chart::new(vec![Symbol::new("x")]).unwrap();
        let metric =
            MetricTensor::new(chart, vec![vec![Expr::pow(Expr::symbol("x"), 2).unwrap()]]).unwrap();
        let parameter = Symbol::new("s");
        let jet = |order| {
            Expr::apply(
                "Derivative",
                [Expr::integer(order), Expr::symbol("q"), Expr::symbol("s")],
            )
        };
        let residuals =
            geodesic_equations(&metric.connection().unwrap(), &parameter, &[jet(0)]).unwrap();
        assert_expr(
            &residuals[0],
            Expr::add([
                jet(2),
                Expr::mul([
                    Expr::pow(jet(0), -1).unwrap(),
                    Expr::pow(jet(1), 2).unwrap(),
                ]),
            ]),
        );
    }

    #[test]
    fn curve_inputs_report_shape_and_differentiation_errors() {
        let metric = MetricTensor::minkowski(2).unwrap();
        let connection = metric.connection().unwrap();
        let parameter = Symbol::new("s");
        assert!(matches!(
            geodesic_equations(&connection, &parameter, &[]),
            Err(GeometryError::Shape {
                expected: 2,
                actual: 0
            })
        ));
        let unsupported = Expr::apply("unregistered_curve", [Expr::symbol("s")]);
        assert!(matches!(
            geodesic_equations(&connection, &parameter, &[unsupported, Expr::integer(0)]),
            Err(GeometryError::Differentiation(
                DifferentiationError::UnsupportedFunction { .. }
            ))
        ));
    }

    fn vector(metric: &MetricTensor, components: Vec<Expr>) -> CoordinateTensor {
        CoordinateTensor::vector(metric.chart().clone(), components).unwrap()
    }

    fn assert_expr(actual: &Expr, expected: Expr) {
        let difference = normalize(Expr::add([actual.clone(), negate(expected.clone())])).unwrap();
        assert!(
            is_zero(&difference),
            "expected {expected}, got {actual}; difference: {difference}"
        );
    }
}
