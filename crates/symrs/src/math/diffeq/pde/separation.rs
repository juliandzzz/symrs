//! Exact product separation and eigenmodes for constant-coefficient PDEs.

use crate::{Expr, Symbol, differentiate};

use super::analysis::{PdeAnalysisError, neg, normal_form, zero};

/// Linear, homogeneous PDEs admitting constant-coefficient product separation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SeparablePde {
    /// `u_t = diffusivity * u_xx`.
    Heat { diffusivity: Expr },
    /// `u_tt = speed^2 * u_xx`.
    Wave { speed: Expr },
    /// `u_xx + u_yy = 0`. The second independent coordinate is spatial.
    Laplace,
}

/// The coupled eigenvalue ODEs `X'' + lambda*X = 0` and
/// `Y^(order) + multiplier*Y = 0` for a product `u = X*Y`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SeparatedEquation {
    coordinates: [Symbol; 2],
    eigenvalue: Expr,
    second: SecondFactor,
}

/// A separated solution whose two ODE residuals and PDE residual are zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SeparatedMode {
    factors: [Expr; 2],
    residual: Expr,
}

impl SeparablePde {
    /// Separates in independent coordinates `(x,t)` or `(x,y)`. The
    /// coefficient and eigenvalue must be independent of both coordinates.
    pub fn separate(
        &self,
        coordinates: [Symbol; 2],
        eigenvalue: Expr,
    ) -> Result<SeparatedEquation, PdeAnalysisError> {
        validate_coordinates(&coordinates)?;
        validate_parameter(&eigenvalue, &coordinates)?;
        let second = match self {
            Self::Heat { diffusivity } => {
                validate_parameter(diffusivity, &coordinates)?;
                SecondFactor::First(Expr::mul([diffusivity.clone(), eigenvalue.clone()]))
            }
            Self::Wave { speed } => {
                validate_parameter(speed, &coordinates)?;
                SecondFactor::Second(Expr::mul([
                    Expr::pow(speed.clone(), 2)?,
                    eigenvalue.clone(),
                ]))
            }
            Self::Laplace => SecondFactor::Second(neg(eigenvalue.clone())),
        };
        Ok(SeparatedEquation {
            coordinates,
            eigenvalue,
            second,
        })
    }

    /// Constructs the exact cosine mode with wave number `k` and
    /// eigenvalue `k^2`. Heat modes decay exponentially for positive
    /// diffusivity, wave modes oscillate, and Laplace modes grow/decay.
    pub fn eigenmode(
        &self,
        coordinates: [Symbol; 2],
        wave_number: Expr,
    ) -> Result<SeparatedMode, PdeAnalysisError> {
        validate_parameter(&wave_number, &coordinates)?;
        let separated = self.separate(coordinates, Expr::pow(wave_number.clone(), 2)?)?;
        let [x, y] = separated
            .coordinates
            .each_ref()
            .map(|symbol| Expr::symbol(symbol.name()));
        let first = cosine(Expr::mul([wave_number.clone(), x]));
        let second = match self {
            Self::Heat { diffusivity } => exponential(neg(Expr::mul([
                diffusivity.clone(),
                separated.eigenvalue.clone(),
                y,
            ]))),
            Self::Wave { speed } => cosine(Expr::mul([speed.clone(), wave_number, y])),
            Self::Laplace => exponential(Expr::mul([wave_number, y])),
        };
        let factors = [first, second];
        if !separated
            .factor_residuals(factors.each_ref())?
            .iter()
            .all(zero)
        {
            return Err(PdeAnalysisError::VerificationFailed(
                "separated eigenvalue equations",
            ));
        }
        let residual = self.residual(&separated.coordinates, &Expr::mul(factors.clone()))?;
        if !zero(&residual) {
            return Err(PdeAnalysisError::VerificationFailed("separated mode PDE"));
        }
        Ok(SeparatedMode { factors, residual })
    }

    /// Verifies an independently supplied candidate against the original PDE.
    pub fn residual(
        &self,
        coordinates: &[Symbol; 2],
        candidate: &Expr,
    ) -> Result<Expr, PdeAnalysisError> {
        validate_coordinates(coordinates)?;
        symrs_core::check_cancelled()?;
        let [x, y] = coordinates;
        let xx = second_derivative(candidate, x)?;
        normal_form(match self {
            Self::Heat { diffusivity } => {
                validate_parameter(diffusivity, coordinates)?;
                Expr::add([
                    differentiate(candidate, y)?,
                    neg(Expr::mul([diffusivity.clone(), xx])),
                ])
            }
            Self::Wave { speed } => {
                validate_parameter(speed, coordinates)?;
                Expr::add([
                    second_derivative(candidate, y)?,
                    neg(Expr::mul([Expr::pow(speed.clone(), 2)?, xx])),
                ])
            }
            Self::Laplace => Expr::add([xx, second_derivative(candidate, y)?]),
        })
    }
}

impl SeparatedEquation {
    /// The common spectral value `lambda`.
    pub fn eigenvalue(&self) -> &Expr {
        &self.eigenvalue
    }

    /// Returns the order and zero-order multiplier of the second factor ODE.
    pub fn second_factor_operator(&self) -> (u8, &Expr) {
        match &self.second {
            SecondFactor::First(multiplier) => (1, multiplier),
            SecondFactor::Second(multiplier) => (2, multiplier),
        }
    }

    /// Substitutes factors into the two separated ODEs. Neither factor may
    /// depend on the other factor's independent variable.
    pub fn factor_residuals(&self, factors: [&Expr; 2]) -> Result<[Expr; 2], PdeAnalysisError> {
        let [first, second] = factors;
        let [x, y] = &self.coordinates;
        symrs_core::check_cancelled()?;
        if first.contains_symbol(y) || second.contains_symbol(x) {
            return Err(PdeAnalysisError::InvalidCoordinates);
        }
        let lhs = normal_form(Expr::add([
            second_derivative(first, x)?,
            Expr::mul([self.eigenvalue.clone(), first.clone()]),
        ]))?;
        let (order, multiplier) = self.second_factor_operator();
        let dy = if order == 1 {
            differentiate(second, y)?
        } else {
            second_derivative(second, y)?
        };
        let rhs = normal_form(Expr::add([
            dy,
            Expr::mul([multiplier.clone(), second.clone()]),
        ]))?;
        Ok([lhs, rhs])
    }
}

impl SeparatedMode {
    /// The exact separated product.
    pub fn expression(&self) -> Expr {
        Expr::mul(self.factors.clone())
    }

    /// The verified zero PDE residual, including any inherited domain conditions.
    pub fn verification_residual(&self) -> &Expr {
        &self.residual
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum SecondFactor {
    First(Expr),
    Second(Expr),
}

pub(super) fn validate_coordinates(coordinates: &[Symbol; 2]) -> Result<(), PdeAnalysisError> {
    if coordinates[0] == coordinates[1] {
        return Err(PdeAnalysisError::InvalidCoordinates);
    }
    Ok(())
}

pub(super) fn validate_parameter(
    expression: &Expr,
    coordinates: &[Symbol],
) -> Result<(), PdeAnalysisError> {
    symrs_core::check_cancelled()?;
    if expression
        .free_symbols_iter()
        .any(|symbol| coordinates.contains(symbol))
    {
        return Err(PdeAnalysisError::InvalidCoordinates);
    }
    Ok(())
}

pub(super) fn second_derivative(
    expression: &Expr,
    variable: &Symbol,
) -> Result<Expr, PdeAnalysisError> {
    Ok(differentiate(
        &differentiate(expression, variable)?,
        variable,
    )?)
}

fn cosine(argument: Expr) -> Expr {
    if zero(&argument) {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("cos", [argument])
    }
}

pub(super) fn exponential(argument: Expr) -> Expr {
    if zero(&argument) {
        Expr::integer(1).with_conditions(argument.domain_conditions().iter().cloned())
    } else {
        Expr::apply("exp", [argument])
    }
}
