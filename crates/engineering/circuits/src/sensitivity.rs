//! Exact logarithmic sensitivity, including its response on the imaginary axis.

use symrs::math::{DifferentiationError, differentiate};
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

/// Normalized sensitivities at `s = jω`, for real parameters and frequency.
/// The logarithm of magnitude is natural; the phase is measured in radians.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BodeSensitivity {
    log_magnitude: Expr,
    phase_radians: Expr,
}

/// A normalized sensitivity cannot be formed from these inputs.
#[derive(Debug, Error)]
pub enum SensitivityError {
    #[error("normalized sensitivity is undefined for the zero response")]
    ZeroResponse,
    #[error("angular-frequency symbol {} collides with a response variable or parameter", .0.name())]
    FrequencyCollision(Symbol),
    #[error("Laplace symbol {} cannot be a Bode sensitivity parameter", .0.name())]
    LaplaceParameter(Symbol),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
}

/// Returns `p/H * ∂H/∂p` for the rational response `H` and parameter `p`.
/// A circuit expression can be passed through `RationalFunction::from_expr_algebraic`
/// to opt in to generic rational-field semantics before using this operation.
/// The result is defined only where the reduced numerator and denominator of `H`
/// are nonzero.
///
/// # Errors
/// An identically zero response does not have a normalized sensitivity.
pub fn normalized_sensitivity(
    response: &RationalFunction,
    parameter: &Symbol,
) -> Result<Expr, SensitivityError> {
    if response.is_zero() {
        return Err(SensitivityError::ZeroResponse);
    }
    let logarithmic_derivative = |value: Expr| -> Result<Expr, SensitivityError> {
        Ok(Expr::mul([
            differentiate(&value, parameter)?,
            Expr::pow(value, -1)?,
        ]))
    };
    Ok(scale_difference(
        parameter,
        logarithmic_derivative(response.numerator().to_expr())?,
        logarithmic_derivative(response.denominator().to_expr())?,
    ))
}

impl BodeSensitivity {
    /// Computes `p * ∂ln|H(jω)|/∂p` and `p * ∂arg H(jω)/∂p` exactly.
    ///
    /// This operation assumes all parameters and `ω` are real and takes the local
    /// phase derivative, without choosing an angle branch or unwrapping phase.
    /// Both results are defined away from zeros and poles of the reduced response.
    ///
    /// # Errors
    /// Returns an error for a zero response, for use of the Laplace symbol as
    /// a parameter, or for a non-fresh angular-frequency symbol.
    pub fn from_response(
        response: &RationalFunction,
        laplace: &Symbol,
        angular_frequency: &Symbol,
        parameter: &Symbol,
    ) -> Result<Self, SensitivityError> {
        if response.is_zero() {
            return Err(SensitivityError::ZeroResponse);
        }
        if parameter == laplace {
            return Err(SensitivityError::LaplaceParameter(laplace.clone()));
        }
        if angular_frequency == parameter {
            return Err(SensitivityError::FrequencyCollision(
                angular_frequency.clone(),
            ));
        }
        let [num, den] = Quadrature::from_response(response, laplace, angular_frequency)?;
        let [n_mag, n_phase] = num.log_derivatives(parameter)?;
        let [d_mag, d_phase] = den.log_derivatives(parameter)?;
        Ok(Self {
            log_magnitude: scale_difference(parameter, n_mag, d_mag),
            phase_radians: scale_difference(parameter, n_phase, d_phase),
        })
    }

    /// Sensitivity of the natural log of magnitude; multiply by `20/ln(10)` for dB.
    pub fn log_magnitude(&self) -> &Expr {
        &self.log_magnitude
    }

    /// Local phase sensitivity in radians.
    pub fn phase_radians(&self) -> &Expr {
        &self.phase_radians
    }
}

pub(super) struct Quadrature {
    pub(super) real: Expr,
    pub(super) imaginary: Expr,
}

impl Quadrature {
    pub(super) fn from_response(
        response: &RationalFunction,
        laplace: &Symbol,
        angular_frequency: &Symbol,
    ) -> Result<[Self; 2], SensitivityError> {
        if angular_frequency == laplace
            || response.numerator().variables().contains(angular_frequency)
            || response
                .denominator()
                .variables()
                .contains(angular_frequency)
        {
            return Err(SensitivityError::FrequencyCollision(
                angular_frequency.clone(),
            ));
        }
        Ok([response.numerator(), response.denominator()]
            .map(|poly| Self::from_polynomial(poly, laplace, angular_frequency)))
    }

    fn from_polynomial(polynomial: &Polynomial, laplace: &Symbol, omega: &Symbol) -> Self {
        let mut real = Vec::new();
        let mut imaginary = Vec::new();
        let variables = polynomial.variables();
        let laplace_index = variables.iter().position(|variable| variable == laplace);
        for (powers, coefficient) in polynomial.terms() {
            let phase = laplace_index.map_or(0, |index| powers[index] % 4);
            let mut coefficient = Expr::from_normalized_rational(coefficient.clone());
            if phase >= 2 {
                coefficient = negate(coefficient);
            }
            let factors = variables
                .iter()
                .zip(powers)
                .filter_map(|(variable, &power)| {
                    if power == 0 {
                        return None;
                    }
                    let variable = if variable == laplace { omega } else { variable };
                    Some(
                        Expr::pow(Expr::symbol(variable.name()), power)
                            .expect("positive integer powers are defined"),
                    )
                });
            let term = Expr::mul(std::iter::once(coefficient).chain(factors));
            if phase % 2 == 0 {
                real.push(term);
            } else {
                imaginary.push(term);
            }
        }
        Self {
            real: Expr::add(real),
            imaginary: Expr::add(imaginary),
        }
    }

    fn log_derivatives(self, parameter: &Symbol) -> Result<[Expr; 2], SensitivityError> {
        let Self {
            real: a,
            imaginary: b,
        } = self;
        let da = differentiate(&a, parameter)?;
        let db = differentiate(&b, parameter)?;
        let norm_inverse = Expr::pow(
            Expr::add([Expr::pow(a.clone(), 2)?, Expr::pow(b.clone(), 2)?]),
            -1,
        )?;
        let real = Expr::add([
            Expr::mul([a.clone(), da.clone()]),
            Expr::mul([b.clone(), db.clone()]),
        ]);
        let phase = Expr::add([Expr::mul([a, db]), negate(Expr::mul([b, da]))]);
        Ok([
            Expr::mul([real, norm_inverse.clone()]),
            Expr::mul([phase, norm_inverse]),
        ])
    }
}

fn scale_difference(parameter: &Symbol, numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([
        Expr::symbol(parameter.name()),
        Expr::add([numerator, negate(denominator)]),
    ])
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}
