//! Kovacic’s algorithm for second-order linear homogeneous equations over Q(x).
//!
//! Local ansätze are those of J. J. Kovacic, *An algorithm for solving
//! second order linear homogeneous differential equations* (1986). The finite
//! case uses indicial exponents of the indicated symmetric powers and exact
//! differential divisibility instead of explicitly extracting algebraic branches.
//!
//! Solutions are local over the complex numbers: a Riccati root selects a
//! branch on an ordinary simply connected region. The output retains the
//! original coefficient domain conditions rather than extending it by cancellation.

mod local;
mod number_field;
mod rational;
mod search;
mod symmetric;

use num_rational::BigRational;
use symrs_algebra::extension::{AlgebraicExtension, ExtensionError, merge_extensions};
use symrs_algebra::rational::rational_function::{RationalFunction, RationalFunctionError};
use symrs_core::{DomainCondition, Expr, Symbol};
use thiserror::Error;

use local::Singularities;
use number_field::generator_expression;
use rational::Rat;
use symmetric::certifies;

/// First Kovacic case admitting a solution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KovacicCase {
    /// An algebraic-constant rational function solves the Riccati equation.
    RationalRiccati,
    /// A quadratic algebraic function solves the Riccati equation.
    QuadraticRiccati,
    /// A primitive finite group admits a Riccati polynomial of degree 4, 6, or 12.
    FiniteGroup { symmetric_power: usize },
}

/// Exact classification, provided the computation did not return an error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum KovacicOutcome {
    /// A certified Liouvillian solution by quadrature.
    Liouvillian(Box<KovacicSolution>),
    /// All three Liouvillian cases were excluded by exhaustive exact search.
    NonLiouvillian,
}

/// An input error or a computation that did not establish a classification.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum KovacicError {
    #[error("coefficients must be rational functions in the independent variable only")]
    NotUnivariate,
    #[error("a polynomial degree exceeds the representable range")]
    DegreeOverflow,
    #[error("bounds of the exact rational factorizer were exceeded")]
    FactorizationLimit,
    #[error("a Kovacic witness failed its exact Riccati certificate")]
    CertificationFailed,
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Extension(#[from] ExtensionError),
}

/// Represents `y = exp(∫(w + g) dx)`, where `w` is any local branch of a
/// root of the reduced Riccati polynomial and `g = -a/2`. The second
/// independent solution follows by reduction of order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KovacicSolution {
    case: KovacicCase,
    variable: Symbol,
    a: Rat,
    b: Rat,
    polynomial: Vec<Rat>,
    field: AlgebraicExtension,
    generator: Expr,
    conditions: Vec<DomainCondition>,
}

impl KovacicSolution {
    pub fn case(&self) -> KovacicCase {
        self.case
    }

    pub fn variable(&self) -> &Symbol {
        &self.variable
    }

    /// Monic square-free polynomial coefficients in ascending powers of `w`.
    pub fn riccati_polynomial(&self) -> Vec<Expr> {
        let x = Expr::symbol(self.variable.name());
        self.polynomial
            .iter()
            .map(|coefficient| coefficient.to_expr(&x, &self.generator))
            .collect()
    }

    /// The logarithmic derivative of the gauge factor, `g = -a/2`.
    pub fn gauge_logarithmic_derivative(&self) -> Expr {
        Expr::mul([
            Expr::from_normalized_rational(ratio(-1, 2)),
            self.a
                .to_expr(&Expr::symbol(self.variable.name()), &self.generator),
        ])
    }

    /// Domain conditions on the input coefficients prior to algebraic normalization.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        &self.conditions
    }

    /// Rechecks the original normalized ODE exactly for every represented root.
    pub fn verify(&self) -> Result<bool, KovacicError> {
        certifies(&self.field, &self.polynomial, &self.a, &self.b)
    }
}

/// Solves `y″ + a y′ + b y = 0`, for `a,b ∈ Q(x)`.
///
/// Searches rational Riccati, degree-two, and finite-group symmetric powers
/// in that order. Resource or arithmetic failure is an error, never a proof
/// of non-Liouvillian behavior.
pub fn solve_kovacic(a: &Expr, b: &Expr, x: &Symbol) -> Result<KovacicOutcome, KovacicError> {
    let conditions = Expr::add([a.clone(), b.clone()])
        .domain_conditions()
        .to_vec();
    let base_a = RationalFunction::from_expr_algebraic(a)?;
    let base_b = RationalFunction::from_expr_algebraic(b)?;
    let (rational, _) = merge_extensions(&[])?;
    let r = potential(
        &rational,
        &Rat::from_base(&base_a, x, &rational)?,
        &Rat::from_base(&base_b, x, &rational)?,
    )?;
    let sites = Singularities::new(&rational, r)?;
    let Some(witness) = search::solve(&sites)? else {
        return Ok(KovacicOutcome::NonLiouvillian);
    };
    let solution = KovacicSolution {
        case: witness.case,
        variable: x.clone(),
        a: Rat::from_base(&base_a, x, &witness.field)?,
        b: Rat::from_base(&base_b, x, &witness.field)?,
        generator: generator_expression(&witness.field)?,
        polynomial: witness.polynomial,
        field: witness.field,
        conditions,
    };
    if !solution.verify()? {
        return Err(KovacicError::CertificationFailed);
    }
    Ok(KovacicOutcome::Liouvillian(Box::new(solution)))
}

pub(super) fn ratio(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn potential(field: &AlgebraicExtension, a: &Rat, b: &Rat) -> Result<Rat, ExtensionError> {
    let half = a.scale(&field.from_rational(ratio(1, 2)))?;
    half.derivative()?.add(&half.mul(&half)?)?.sub(b)
}

#[cfg(test)]
mod tests;
