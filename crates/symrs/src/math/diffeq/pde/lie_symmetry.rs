//! Lie point prolongations and infinitesimal invariance on scalar jets.

use crate::{Expr, differentiate};

use super::analysis::{PdeAnalysisError, bounded, neg, normal_form, zero};
use super::jet::{
    JetAxis, JetCoordinate, JetFrame, JetSpace, SolvedJetEquation, coordinates_through,
};

/// Infinitesimal generator `xi*d_x + tau*d_t + eta*d_u`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiePointSymmetry {
    infinitesimals: [Expr; 3],
}

/// The prolongation of a point generator, with coefficients through the
/// requested jet order. The mixed jet `u_xt` occurs only once.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LieProlongation {
    jet: JetSpace,
    coefficients: ProlongedCoefficients,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ProlongedCoefficients {
    independent: [Expr; 2],
    dependent: Vec<Expr>,
    order: u8,
}

impl LiePointSymmetry {
    /// Constructs a candidate generator. Prolongation checks that its
    /// coefficients depend only on `x,t,u` and free parameters.
    pub fn new(xi: Expr, tau: Expr, eta: Expr) -> Self {
        Self {
            infinitesimals: [xi, tau, eta],
        }
    }

    /// Returns the coefficients ordered as `(xi,tau,eta)`.
    pub fn infinitesimals(&self) -> [&Expr; 3] {
        self.infinitesimals.each_ref()
    }

    /// Computes `pr^(order) X` using the total derivative recurrence.
    /// Orders zero, one, and two are supported.
    pub fn prolong(&self, jet: &JetSpace, order: u8) -> Result<LieProlongation, PdeAnalysisError> {
        let coefficients = self.prolonged_coefficients(jet, order)?;
        Ok(LieProlongation {
            jet: jet.clone(),
            coefficients,
        })
    }

    /// Returns `pr^(n) X(Delta)` restricted to `Delta = 0`, without
    /// imposing higher-order differential consequences.
    pub fn invariance_residual(
        &self,
        equation: &SolvedJetEquation,
    ) -> Result<Expr, PdeAnalysisError> {
        let prolonged = self.prolonged_coefficients(equation, equation.order())?;
        equation.restrict(&prolonged.apply(equation, &equation.residual())?)
    }

    /// An exact zero invariance residual certifies infinitesimal invariance.
    /// A nonzero residual means no invariance was established by this check.
    pub fn is_symmetry(&self, equation: &SolvedJetEquation) -> Result<bool, PdeAnalysisError> {
        Ok(zero(&self.invariance_residual(equation)?))
    }

    fn prolonged_coefficients(
        &self,
        jet: &impl JetFrame,
        order: u8,
    ) -> Result<ProlongedCoefficients, PdeAnalysisError> {
        if order > 2 {
            return Err(PdeAnalysisError::InvalidJetOrder);
        }
        bounded(&self.infinitesimals())?;
        for coefficient in self.infinitesimals() {
            jet.validate_order(coefficient, 0)?;
        }
        let [xi, tau, eta] = &self.infinitesimals;
        let mut dependent = vec![eta.clone()];
        if order >= 1 {
            let dx = [
                jet.total_derivative(xi, JetAxis::X)?,
                jet.total_derivative(tau, JetAxis::X)?,
            ];
            let dt = [
                jet.total_derivative(xi, JetAxis::T)?,
                jet.total_derivative(tau, JetAxis::T)?,
            ];
            use JetCoordinate::{Ut, Utt, Ux, Uxt, Uxx};
            let eta_x = extend(jet, eta, JetAxis::X, [Ux, Ut], &dx)?;
            let eta_t = extend(jet, eta, JetAxis::T, [Ux, Ut], &dt)?;
            dependent.extend([eta_x, eta_t]);
            if order == 2 {
                let eta_x = &dependent[Ux as usize];
                let eta_t = &dependent[Ut as usize];
                let second = [
                    extend(jet, eta_x, JetAxis::X, [Uxx, Uxt], &dx)?,
                    extend(jet, eta_x, JetAxis::T, [Uxx, Uxt], &dt)?,
                    extend(jet, eta_t, JetAxis::T, [Uxt, Utt], &dt)?,
                ];
                dependent.extend(second);
            }
        }
        Ok(ProlongedCoefficients {
            independent: [xi.clone(), tau.clone()],
            dependent,
            order,
        })
    }
}

impl LieProlongation {
    /// The prolonged coefficient on a dependent jet, if within the order.
    pub fn coefficient(&self, coordinate: JetCoordinate) -> Option<&Expr> {
        self.coefficients.dependent.get(coordinate as usize)
    }

    /// Applies this prolonged vector field to a free-jet expression.
    pub fn apply(&self, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        self.coefficients.apply(&self.jet, expression)
    }
}

impl ProlongedCoefficients {
    fn apply(&self, jet: &impl JetFrame, expression: &Expr) -> Result<Expr, PdeAnalysisError> {
        let symbols = jet.validate_order(expression, self.order)?;
        let mut terms = Vec::new();
        for (axis, coefficient) in [JetAxis::X, JetAxis::T].into_iter().zip(&self.independent) {
            let symbol = jet.independent(axis);
            if !zero(coefficient) && symbols.contains(symbol) {
                terms.push(Expr::mul([
                    coefficient.clone(),
                    differentiate(expression, symbol)?,
                ]));
            }
        }
        for (coordinate, coefficient) in coordinates_through(self.order).zip(&self.dependent) {
            let symbol = jet.coordinate_symbol(coordinate);
            if !zero(coefficient) && symbols.contains(symbol) {
                terms.push(Expr::mul([
                    coefficient.clone(),
                    differentiate(expression, symbol)?,
                ]));
            }
        }
        let result = Expr::add(terms).with_conditions(
            expression
                .domain_conditions()
                .iter()
                .chain(
                    self.independent
                        .iter()
                        .chain(&self.dependent)
                        .flat_map(Expr::domain_conditions),
                )
                .cloned(),
        );
        normal_form(result)
    }
}

fn extend(
    jet: &impl JetFrame,
    coefficient: &Expr,
    axis: JetAxis,
    coordinates: [JetCoordinate; 2],
    derivatives: &[Expr; 2],
) -> Result<Expr, PdeAnalysisError> {
    let [ux, ut] = coordinates.map(|c| jet.coordinate(c));
    normal_form(Expr::add([
        jet.total_derivative(coefficient, axis)?,
        neg(Expr::mul([ux, derivatives[0].clone()])),
        neg(Expr::mul([ut, derivatives[1].clone()])),
    ]))
}
