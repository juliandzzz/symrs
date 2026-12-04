//! Exact polynomial renormalization-group flows and their perturbative fixed points.
//!
//! The convention is `β_i = μ ∂g_i/∂μ`. At a fixed point a stability eigenvalue
//! with positive real part is infrared-attractive; a negative real part is relevant.
//! A zero real part requires analysis beyond the linearization.

mod phi4;
mod profiles;
mod series;

pub use phi4::{
    CriticalExponents, CubicBranch, cubic_crossover_threshold, cubic_exponents, cubic_fixed_point,
    cubic_stability_exponents, wilson_fisher, wilson_fisher_exponents, wilson_fisher_omega,
};
pub use profiles::{Phi4Profile, cubic_beta, cubic_profile, on_beta, on_profile};
pub use series::EpsilonExpansion;

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use symrs::math::{
    DifferentiationError, RealPolynomialSolutionSet, RealPolynomialSolveError,
    RealPolynomialSolverLimits, differentiate, solve_real_polynomial_system_with_limits,
};
use symrs_algebra::{
    Polynomial, PolynomialError, RationalFunction, RationalFunctionError, RationalFunctionMatrix,
    RationalFunctionMatrixError,
};
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

/// An autonomous polynomial beta vector with one component per ordered coupling.
/// Symbols other than the couplings are fixed parameters, not running variables.
#[derive(Clone, Debug)]
pub struct RgFlow {
    couplings: Vec<Symbol>,
    beta: Vec<Polynomial>,
}

/// Coordinates of a regular perturbative branch `g* = ε a + ε² b + O(ε³)`.
#[derive(Clone, Debug)]
pub struct PerturbativeFixedPoint {
    coordinates: Vec<EpsilonExpansion>,
    leading_determinant: RationalFunction,
}

/// Errors in the construction, evaluation, or solution of an RG flow.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RgError {
    #[error("an RG flow must have at least one coupling")]
    EmptyFlow,
    #[error("duplicate RG coupling {}", .0.name())]
    DuplicateCoupling(Symbol),
    #[error("expected {expected} RG components or coordinates, got {actual}")]
    WrongArity { expected: usize, actual: usize },
    #[error("cannot use running coupling {} as a fixed parameter", .0.name())]
    CouplingAsParameter(Symbol),
    #[error("coordinate {} depends on running coupling or expansion symbol {}", .coordinate.name(), .symbol.name())]
    CoordinateDependency { coordinate: Symbol, symbol: Symbol },
    #[error("beta component {} has a term of total degree below two in the couplings and ε", .0.name())]
    LowPerturbativeDegree(Symbol),
    #[error("leading coefficient vector does not solve the rescaled beta equations")]
    InvalidLeadingPoint,
    #[error("the leading rescaled beta Jacobian is singular; this branch is not regular")]
    SingularLeadingPoint,
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
    #[error(transparent)]
    RealSolve(#[from] RealPolynomialSolveError),
}

impl RgFlow {
    /// Converts the beta expressions to ordinary, unrestricted rational polynomials.
    /// The coupling list fixes the order of beta components, coordinates and Jacobian axes.
    pub fn new(couplings: Vec<Symbol>, beta: &[Expr]) -> Result<Self, RgError> {
        if couplings.is_empty() {
            return Err(RgError::EmptyFlow);
        }
        check_arity(couplings.len(), beta.len())?;
        let mut distinct = BTreeSet::new();
        for coupling in &couplings {
            if !distinct.insert(coupling) {
                return Err(RgError::DuplicateCoupling(coupling.clone()));
            }
        }
        let beta = beta
            .iter()
            .map(Polynomial::from_expr)
            .collect::<Result<_, _>>()?;
        Ok(Self { couplings, beta })
    }

    pub fn couplings(&self) -> &[Symbol] {
        &self.couplings
    }

    pub fn beta_functions(&self) -> &[Polynomial] {
        &self.beta
    }

    /// Evaluates β by simultaneous substitution in the exact rational-function field.
    pub fn beta_at(
        &self,
        coordinates: &[RationalFunction],
    ) -> Result<Vec<RationalFunction>, RgError> {
        let point = self.coordinate_map(coordinates, None)?;
        evaluate_polynomials(&self.beta, &point)
    }

    /// Computes the full symbolic stability matrix `∂β_i/∂g_j`.
    pub fn stability_matrix(&self) -> Result<RationalFunctionMatrix, RgError> {
        self.matrix(
            self.jacobian(&self.beta)?
                .into_iter()
                .map(RationalFunction::from_polynomial)
                .collect(),
        )
    }

    /// Evaluates the stability matrix at the supplied coupling coordinates.
    /// Does not assume the coordinates are a fixed point; use [`Self::beta_at`] to check.
    pub fn stability_matrix_at(
        &self,
        coordinates: &[RationalFunction],
    ) -> Result<RationalFunctionMatrix, RgError> {
        let point = self.coordinate_map(coordinates, None)?;
        self.matrix(evaluate_polynomials(&self.jacobian(&self.beta)?, &point)?)
    }

    /// Finds all real fixed points of the exact specified beta polynomials after
    /// substituting rational parameter values. This solves the supplied polynomials
    /// as written, not their perturbative branches.
    ///
    /// The real polynomial solver requires a zero-dimensional triangular system
    /// in its supported class. Unassigned parameters, unsupported systems, and
    /// resource exhaustion are errors rather than incomplete root lists.
    pub fn fixed_points(
        &self,
        parameters: &HashMap<Symbol, BigRational>,
        limits: RealPolynomialSolverLimits,
    ) -> Result<RealPolynomialSolutionSet, RgError> {
        for coupling in &self.couplings {
            if parameters.contains_key(coupling) {
                return Err(RgError::CouplingAsParameter(coupling.clone()));
            }
        }
        let parameters = parameters
            .iter()
            .map(|(symbol, value)| {
                (
                    symbol.clone(),
                    RationalFunction::from_rational(value.clone()),
                )
            })
            .collect();
        let beta = evaluate_polynomials(&self.beta, &parameters)?
            .iter()
            .map(RationalFunction::to_polynomial)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(solve_real_polynomial_system_with_limits(
            &beta,
            &self.couplings,
            limits,
        )?)
    }

    /// Lifts a supplied leading coefficient vector through second order in ε.
    ///
    /// Set `g = ε x`. Every β monomial must have total degree at least two in
    /// `(g, ε)`. Write `β(ε x, ε)/ε² = B₀(x) + ε B₁(x) + O(ε²)`; then
    /// `B₀(a) = 0` and `D B₀(a) b = -B₁(a)` imply `β(g*, ε) = O(ε⁴)`.
    /// Higher-weight terms cannot affect the result. Leading coefficients are
    /// rational functions of the fixed parameters only. The result is valid
    /// where those coefficients are defined and the leading Jacobian is nonsingular.
    pub fn perturbative_fixed_point(
        &self,
        epsilon: &Symbol,
        leading: &[RationalFunction],
    ) -> Result<PerturbativeFixedPoint, RgError> {
        if self.couplings.contains(epsilon) {
            return Err(RgError::CouplingAsParameter(epsilon.clone()));
        }
        let point = self.coordinate_map(leading, Some(epsilon))?;
        let (quadratic, cubic) = self.rescaled_beta(epsilon)?;
        if evaluate_polynomials(&quadratic, &point)?
            .iter()
            .any(|value| !value.is_zero())
        {
            return Err(RgError::InvalidLeadingPoint);
        }
        let jacobian = self.matrix(evaluate_polynomials(&self.jacobian(&quadratic)?, &point)?)?;
        let leading_determinant = jacobian.determinant()?;
        if leading_determinant.is_zero() {
            return Err(RgError::SingularLeadingPoint);
        }
        let forcing = evaluate_polynomials(&cubic, &point)?
            .iter()
            .map(RationalFunction::neg)
            .collect();
        let correction =
            jacobian.solve(&RationalFunctionMatrix::new(leading.len(), 1, forcing)?)?;
        let coordinates = leading
            .iter()
            .zip(correction.entries())
            .map(|(a, b)| EpsilonExpansion::new([RationalFunction::zero(), a.clone(), b.clone()]))
            .collect();
        Ok(PerturbativeFixedPoint {
            coordinates,
            leading_determinant,
        })
    }

    fn rescaled_beta(
        &self,
        epsilon: &Symbol,
    ) -> Result<(Vec<Polynomial>, Vec<Polynomial>), RgError> {
        let mut quadratic = Vec::with_capacity(self.beta.len());
        let mut cubic = Vec::with_capacity(self.beta.len());
        for (coupling, beta) in self.couplings.iter().zip(&self.beta) {
            let (second, third) = rescale_component(coupling, beta, &self.couplings, epsilon)?;
            quadratic.push(second);
            cubic.push(third);
        }
        Ok((quadratic, cubic))
    }

    fn coordinate_map(
        &self,
        coordinates: &[RationalFunction],
        epsilon: Option<&Symbol>,
    ) -> Result<HashMap<Symbol, RationalFunction>, RgError> {
        check_arity(self.couplings.len(), coordinates.len())?;
        for (coordinate, value) in self.couplings.iter().zip(coordinates) {
            if let Some(symbol) = self.couplings.iter().chain(epsilon).find(|symbol| {
                value.numerator().variables().contains(symbol)
                    || value.denominator().variables().contains(symbol)
            }) {
                return Err(RgError::CoordinateDependency {
                    coordinate: coordinate.clone(),
                    symbol: symbol.clone(),
                });
            }
        }
        Ok(self
            .couplings
            .iter()
            .cloned()
            .zip(coordinates.iter().cloned())
            .collect())
    }

    fn jacobian(&self, polynomials: &[Polynomial]) -> Result<Vec<Polynomial>, RgError> {
        let mut entries = Vec::new();
        for component in polynomials {
            let expression = component.to_expr();
            for coupling in &self.couplings {
                entries.push(Polynomial::from_expr(&differentiate(
                    &expression,
                    coupling,
                )?)?);
            }
        }
        Ok(entries)
    }

    fn matrix(&self, entries: Vec<RationalFunction>) -> Result<RationalFunctionMatrix, RgError> {
        let size = self.couplings.len();
        Ok(RationalFunctionMatrix::new(size, size, entries)?)
    }
}

impl PerturbativeFixedPoint {
    /// Coordinate expansions in the flow's coupling order.
    pub fn coordinates(&self) -> &[EpsilonExpansion] {
        &self.coordinates
    }

    /// The determinant of `D B₀(a)`. Specializations making it zero are outside
    /// the regular-branch guarantee, even if a reduced coefficient has no pole there.
    pub fn leading_determinant(&self) -> &RationalFunction {
        &self.leading_determinant
    }
}

fn check_arity(expected: usize, actual: usize) -> Result<(), RgError> {
    if expected != actual {
        return Err(RgError::WrongArity { expected, actual });
    }
    Ok(())
}

fn evaluate_polynomials(
    polynomials: &[Polynomial],
    point: &HashMap<Symbol, RationalFunction>,
) -> Result<Vec<RationalFunction>, RgError> {
    polynomials
        .iter()
        .map(
            |component| Ok(RationalFunction::from_polynomial(component.clone()).substitute(point)?),
        )
        .collect()
}

fn rescale_component(
    coupling: &Symbol,
    beta: &Polynomial,
    couplings: &[Symbol],
    epsilon: &Symbol,
) -> Result<(Polynomial, Polynomial), RgError> {
    let symbols = beta.variables();
    let running = symbols
        .iter()
        .map(|symbol| symbol == epsilon || couplings.contains(symbol))
        .collect::<Vec<_>>();
    let mut second = Vec::new();
    let mut third = Vec::new();
    for (powers, coefficient) in beta.terms() {
        let weight = powers
            .iter()
            .zip(&running)
            .filter_map(|(&power, &weighted)| weighted.then_some(power))
            .fold(0_u32, u32::saturating_add);
        let component = match weight {
            0 | 1 => return Err(RgError::LowPerturbativeDegree(coupling.clone())),
            2 => &mut second,
            3 => &mut third,
            _ => continue,
        };
        let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
        for (symbol, &power) in symbols.iter().zip(powers) {
            if symbol != epsilon && power > 0 {
                factors.push(Expr::pow(Expr::symbol(symbol.name()), power)?);
            }
        }
        component.push(Expr::mul(factors));
    }
    Ok((
        Polynomial::from_expr(&Expr::add(second))?,
        Polynomial::from_expr(&Expr::add(third))?,
    ))
}

#[cfg(test)]
mod tests;
