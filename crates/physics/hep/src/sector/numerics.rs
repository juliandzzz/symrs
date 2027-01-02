//! Deterministic real cubature of the endpoint-subtracted Laurent integrands.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::ToPrimitive;
use rayon::prelude::*;
use symrs::math::approximation::quadrature::gaussian::{
    GaussianFamily, GaussianRuleError, gaussian_rule_f64,
};
use symrs::math::numeric::{
    OptimizationError, OptimizedProgram, optimize_for_evaluation_with_variables,
};
use symrs_algebra::ball::{self, RealBall};
use symrs_core::{Expr, ExprView, Symbol, TryFold, free_symbols};

use super::{SectorError, SectorLaurent};

impl SectorLaurent {
    /// Integrates all available coefficients using tensor Gauss–Legendre quadrature.
    ///
    /// `quadrature_order` is the number of nodes per coordinate (at least two).
    /// A fourth-power coordinate map clusters nodes near logarithmic endpoints.
    /// This is a fixed-order estimate, not an error bound; compare two orders
    /// to check convergence. Cost is exponential in the cube dimension.
    ///
    /// The numerical specialization is checked for nonnegative residual
    /// coefficients and positive constant terms, sufficient for absence of
    /// zeros on the closed cube. If a specialization removes a constant,
    /// rebuild the decomposition at that point.
    pub fn evaluate(
        &self,
        kinematics: &BTreeMap<Symbol, f64>,
        quadrature_order: usize,
    ) -> Result<BTreeMap<i32, f64>, SectorError> {
        symrs_core::check_cancelled()?;
        if quadrature_order < 2 {
            return Err(SectorError::InvalidQuadratureOrder(quadrature_order));
        }
        if self.coefficients().is_empty() {
            return Ok(BTreeMap::new());
        }
        self.validate_kinematics(kinematics)?;
        let mut budget = self.max_quadrature_points;
        for terms in self.coefficients().values() {
            for term in terms {
                let count = quadrature_order
                    .checked_pow(term.variables().len() as u32)
                    .ok_or(SectorError::ResourceLimit("quadrature point budget"))?;
                budget = budget
                    .checked_sub(count)
                    .ok_or(SectorError::ResourceLimit("quadrature point budget"))?;
            }
        }
        let nodes = endpoint_nodes(quadrature_order)?;
        let active = symrs_core::ActiveCancellation::snapshot();
        self.coefficients()
            .iter()
            .map(|(&order, terms)| {
                let integrate = |term: &super::SectorIntegrand| {
                    Cubature::compile(term.expression(), term.variables(), kinematics)?
                        .integrate(&nodes)
                };
                let parallel = terms.len() > 1
                    && terms.iter().any(|term| {
                        quadrature_order.saturating_pow(term.variables().len() as u32) > 4096
                    });
                let values: Vec<_> = if parallel {
                    terms
                        .par_iter()
                        .map(|term| active.enter(|| integrate(term)))
                        .collect()
                } else {
                    terms.iter().map(integrate).collect()
                };
                let mut sum = CompensatedSum::default();
                for value in values {
                    sum.add(value?);
                }
                Ok((order, finite(sum.value)?))
            })
            .collect()
    }

    fn validate_kinematics(&self, kinematics: &BTreeMap<Symbol, f64>) -> Result<(), SectorError> {
        for (coefficient, constant) in self.euclidean_coefficients() {
            let value = Cubature::compile(coefficient, &[], kinematics)?.value()?;
            if value < 0.0 || (*constant && value == 0.0) {
                return Err(SectorError::NonEuclidean);
            }
        }
        Ok(())
    }
}

struct Cubature {
    program: OptimizedProgram,
    dimension: usize,
    point: Vec<f64>,
}

impl Cubature {
    fn compile(
        expression: &Expr,
        axes: &[Symbol],
        kinematics: &BTreeMap<Symbol, f64>,
    ) -> Result<Self, SectorError> {
        // The Euclidean checks and open cube discharge the guards on sector powers.
        let expression = SectorForm.try_fold(expression)?.without_conditions();
        let mut variables = axes.to_vec();
        let mut point = vec![0.0; axes.len()];
        for symbol in free_symbols(&expression) {
            if axes.contains(&symbol) {
                continue;
            }
            let value = kinematics
                .get(&symbol)
                .ok_or_else(|| SectorError::MissingKinematics(symbol.clone()))?;
            variables.push(symbol);
            point.push(finite(*value)?);
        }
        let program =
            optimize_for_evaluation_with_variables(&expression, &variables).map_err(|error| {
                match error {
                    OptimizationError::ResourceLimit { resource, .. } => {
                        SectorError::ResourceLimit(resource)
                    }
                    _ => SectorError::NonFinite,
                }
            })?;
        Ok(Self {
            program,
            dimension: axes.len(),
            point,
        })
    }

    fn value(&self) -> Result<f64, SectorError> {
        finite(
            self.program
                .eval_point_f64(&self.point)
                .expect("one slot per declared variable"),
        )
    }

    fn integrate(mut self, nodes: &[(f64, f64)]) -> Result<f64, SectorError> {
        let mut sum = CompensatedSum::default();
        self.visit(nodes, 0, 1.0, &mut sum)?;
        finite(sum.value)
    }

    fn visit(
        &mut self,
        nodes: &[(f64, f64)],
        axis: usize,
        weight: f64,
        sum: &mut CompensatedSum,
    ) -> Result<(), SectorError> {
        symrs_core::check_cancelled()?;
        if axis == self.dimension {
            sum.add(weight * self.value()?);
            return Ok(());
        }
        for &(x, w) in nodes {
            self.point[axis] = x;
            self.visit(nodes, axis + 1, weight * w, sum)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct CompensatedSum {
    value: f64,
    correction: f64,
}

impl CompensatedSum {
    fn add(&mut self, term: f64) {
        let corrected = term - self.correction;
        let sum = self.value + corrected;
        self.correction = (sum - self.value) - corrected;
        self.value = sum;
    }
}

struct SectorForm;

impl TryFold for SectorForm {
    type Output = Expr;
    type Error = SectorError;

    fn fold(&mut self, node: &Expr, mut children: Vec<Expr>) -> Result<Expr, SectorError> {
        Ok(match node.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => node.clone(),
            ExprView::Add(_) => Expr::add(children),
            ExprView::Mul(_) => Expr::mul(children),
            ExprView::Pow { exponent, .. } => {
                Expr::pow(children.pop().expect("power base"), exponent.clone())?
            }
            // Laurent powers are integral or half-integral, including negative odd numerators.
            ExprView::RationalPow { exponent, .. } if exponent.denom().to_u32() == Some(2) => {
                Expr::pow(Expr::apply("sqrt", children), exponent.numer().clone())?
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("Pi", []) => node.clone(),
                ("Log", [_]) => Expr::apply("log", children),
                ("Zeta", [order]) => zeta_constant(order)?,
                _ => return Err(SectorError::NonFinite),
            },
            ExprView::RationalPow { .. } => return Err(SectorError::NonFinite),
        })
    }
}

fn zeta_constant(order: &Expr) -> Result<Expr, SectorError> {
    let order = order
        .as_rational()
        .and_then(ToPrimitive::to_f64)
        .ok_or(SectorError::NonFinite)?;
    let value = RealBall::zeta_binary64(order).map_err(|error| match error {
        ball::Error::Cancelled(reason) => SectorError::Cancelled(reason),
        ball::Error::Limit(resource) => SectorError::ResourceLimit(resource),
        _ => SectorError::NonFinite,
    })?;
    Ok(Expr::from_normalized_rational(
        BigRational::from_float(value).ok_or(SectorError::NonFinite)?,
    ))
}

fn finite(value: f64) -> Result<f64, SectorError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(SectorError::NonFinite)
}

fn endpoint_nodes(order: usize) -> Result<Vec<(f64, f64)>, SectorError> {
    if !crate::fits_dense_buffer::<(f64, f64)>(&[order]) {
        return Err(SectorError::ResourceLimit("quadrature node storage"));
    }
    let rule =
        gaussian_rule_f64(&GaussianFamily::Legendre, order).map_err(|error| match error {
            GaussianRuleError::Cancelled(reason) => SectorError::Cancelled(reason),
            GaussianRuleError::NodeStorage => SectorError::ResourceLimit("quadrature node storage"),
            GaussianRuleError::InvalidOrder { order, .. } => {
                SectorError::InvalidQuadratureOrder(order)
            }
            _ => SectorError::NonFinite,
        })?;
    let mut nodes = rule.into_nodes_and_weights();
    for (x, weight) in &mut nodes {
        let t = (1.0 + *x) * 0.5;
        *x = t.powi(4);
        *weight *= 2.0 * t.powi(3);
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubature_integrates_half_powers_and_binds_only_fixed_symbols() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let integrand = Expr::mul([
            Expr::pow_rational(x, BigRational::new((-1).into(), 2.into())).unwrap(),
            Expr::pow_rational(y, BigRational::new(3.into(), 2.into())).unwrap(),
            Expr::add([
                Expr::apply("Log", [Expr::symbol("s")]),
                Expr::apply("Zeta", [Expr::integer(2)]),
            ]),
        ]);
        let axes = ["x", "y", "unused"].map(Symbol::new);
        let kinematics = BTreeMap::from([(Symbol::new("s"), 3.0), (Symbol::new("x"), f64::NAN)]);
        let program = Cubature::compile(&integrand, &axes, &kinematics).unwrap();
        // With x=t⁴ and y=u⁴, the highest degree is nine: order five is exact.
        let value = program.integrate(&endpoint_nodes(5).unwrap()).unwrap();
        let expected = 0.8 * (3.0_f64.ln() + std::f64::consts::PI.powi(2) / 6.0);
        assert!((value - expected).abs() < 1e-13);
    }

    #[test]
    fn nonfinite_kinematics_and_singular_values_are_rejected() {
        let s = Expr::symbol("s");
        let bindings = |value| BTreeMap::from([(Symbol::new("s"), value)]);
        assert!(matches!(
            Cubature::compile(&s, &[], &bindings(f64::INFINITY)),
            Err(SectorError::NonFinite)
        ));
        let reciprocal = Expr::pow(s, -1).unwrap();
        let program = Cubature::compile(&reciprocal, &[], &bindings(0.0)).unwrap();
        assert!(matches!(
            program.integrate(&[]),
            Err(SectorError::NonFinite)
        ));
    }

    #[test]
    fn zeta_constants_compile_without_narrowing_and_preserve_cancellation() {
        let compile = |order: i64| {
            let zeta = Expr::apply("Zeta", [Expr::integer(order)]);
            Cubature::compile(&zeta, &[], &BTreeMap::new())
        };
        let program = compile(i64::MAX).unwrap();
        assert_eq!(program.integrate(&[]).unwrap(), 1.0);
        assert!(matches!(compile(1), Err(SectorError::NonFinite)));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || compile(2));
        assert!(matches!(result, Err(SectorError::Cancelled(_))));
    }
}
