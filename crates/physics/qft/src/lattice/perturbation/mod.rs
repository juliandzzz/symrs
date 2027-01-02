//! Tree-level kernels and weak-coupling utilities on the four-dimensional Euclidean lattice.
//! Momenta, masses and kernels are in lattice units (a = 1); propagators omit color identity.

use std::convert::Infallible;

use num_rational::BigRational;
use num_traits::Signed;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_core::{DomainCondition, ExactConstant, Expr, ExprError, ExprView};
use thiserror::Error;

mod domain_wall;
mod fermion;
mod gauge;
mod spin;
mod vertices;
mod weak_coupling;

pub use fermion::{FermionAction, MAX_FIFTH_EXTENT};
pub use gauge::{GaugeAction, MAX_AXIS_TAYLOR_ORDER};
pub use weak_coupling::{
    lambda_ms_over_lattice, one_loop_matching, plaquette_u0, watson_integral,
    wilson_plaquette_one_loop, wilson_u0_one_loop,
};

/// Four real momentum components in direction order 0 through 3.
pub type Momentum = [Expr; 4];

/// A four-by-four expression matrix, with rows first.
pub type Matrix4 = [[Expr; 4]; 4];

/// An invalid perturbative lattice parameter or undefined expression.
#[derive(Debug, Error)]
pub enum PerturbationError {
    #[error(transparent)]
    GaugeMatrix(#[from] FieldError<Infallible>),
    #[error(
        "loop coefficients must have nonzero denominators and satisfy c0 + 8*c1 + 8*c2 + 16*c3 = 1"
    )]
    GaugeNormalization,
    #[error("{name} must be {range}")]
    Parameter {
        name: &'static str,
        range: &'static str,
    },
    #[error("the Landau limit has a propagator but no finite gauge-fixed kernel")]
    LandauKernel,
    #[error("direction {0} is outside 0..4")]
    Direction(usize),
    #[error("a fifth-coordinate (row, column) pair is required for a domain-wall block")]
    MissingFifthCoordinates,
    #[error("fifth-coordinate indices {row}, {column} are outside 0..{extent}")]
    FifthCoordinates {
        row: usize,
        column: usize,
        extent: usize,
    },
    #[error("fifth coordinates apply only to domain-wall fermions")]
    UnexpectedFifthCoordinates,
    #[error("vertices are implemented only for Wilson and Clover fermions")]
    UnsupportedVertex,
    #[error("the free kernel is singular at the supplied parameters")]
    SingularKernel,
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Quadrature(#[from] symrs::math::approximation::quadrature::numerical::NumericalQuadratureError),
}

/// Fermionic lattice momentum sin(p_mu).
pub fn sine_momentum(momentum: &Momentum) -> Momentum {
    momentum.each_ref().map(sine)
}

/// Midpoint (gauge) lattice momentum 2 sin(p_mu / 2).
pub fn hat_momentum(momentum: &Momentum) -> Momentum {
    momentum.each_ref().map(|p| 2 * sine(&(half() * p)))
}

/// Dimensionful fermion momentum sin(a p_mu) / a for positive lattice spacing a.
pub fn sine_momentum_at_spacing(
    momentum: &Momentum,
    spacing: &Expr,
) -> Result<Momentum, PerturbationError> {
    momentum_at_spacing(momentum, spacing, sine_momentum)
}

/// Dimensionful midpoint momentum 2 sin(a p_mu / 2) / a for positive spacing a.
pub fn hat_momentum_at_spacing(
    momentum: &Momentum,
    spacing: &Expr,
) -> Result<Momentum, PerturbationError> {
    momentum_at_spacing(momentum, spacing, hat_momentum)
}

fn momentum_at_spacing(
    momentum: &Momentum,
    spacing: &Expr,
    lattice_momentum: impl FnOnce(&Momentum) -> Momentum,
) -> Result<Momentum, PerturbationError> {
    let spacing = positive_real(spacing, "lattice spacing")?;
    let inverse = spacing.pow_i64(-1)?;
    let dimensionless = momentum.each_ref().map(|component| component * &spacing);
    Ok(lattice_momentum(&dimensionless).map(|component| component * &inverse))
}

fn sine(angle: &Expr) -> Expr {
    trig(symrs::sin(angle), angle)
}

fn cosine(angle: &Expr) -> Expr {
    trig(symrs::cos(angle), angle)
}

fn trig(value: Expr, angle: &Expr) -> Expr {
    let pi = symrs::pi();
    if angle.is_zero()
        || angle == &pi
        || matches!(angle.view(), ExprView::Mul([coefficient, constant])
            if coefficient.as_rational().is_some() && constant == &pi)
    {
        return symrs::simplify_elementary(&value)
            .expect("a single exact trig angle fits the simplification limits");
    }
    value
}

fn half() -> Expr {
    Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()))
}

fn i() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

fn square(value: &Expr) -> Expr {
    value
        .pow_i64(2)
        .expect("a positive integer power is always defined")
}

fn inverse_denominator(denominator: &Expr) -> Result<Expr, PerturbationError> {
    if denominator.is_zero() {
        return Err(PerturbationError::SingularKernel);
    }
    Ok(denominator.pow_i64(-1)?)
}

fn matrix4(mut entry: impl FnMut(usize, usize) -> Expr) -> Matrix4 {
    std::array::from_fn(|row| std::array::from_fn(|column| entry(row, column)))
}

fn check_direction(direction: usize) -> Result<(), PerturbationError> {
    if direction < 4 {
        Ok(())
    } else {
        Err(PerturbationError::Direction(direction))
    }
}

fn positive_real(value: &Expr, name: &'static str) -> Result<Expr, PerturbationError> {
    reject_rational(value, |value| !value.is_positive(), name, "positive")?;
    if value.as_rational().is_some() {
        return Ok(value.clone());
    }
    Ok(value.with_domain_condition(DomainCondition::predicate(
        symrs::math::REAL_POSITIVE_DOMAIN_PREDICATE,
        [value.clone()],
    )))
}

fn reject_rational(
    value: &Expr,
    invalid: impl FnOnce(&BigRational) -> bool,
    name: &'static str,
    range: &'static str,
) -> Result<(), PerturbationError> {
    if value.as_rational().is_some_and(invalid) {
        return Err(PerturbationError::Parameter { name, range });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensionful_momentum_and_spacing_domain() {
        let p = [
            half() * symrs::pi(),
            Expr::integer(0),
            Expr::integer(0),
            Expr::integer(0),
        ];
        let a = Expr::integer(2);
        assert_eq!(
            hat_momentum_at_spacing(&p, &a).unwrap()[0],
            Expr::integer(1)
        );
        let p = p.map(|component| half() * component);
        assert_eq!(sine_momentum_at_spacing(&p, &a).unwrap()[0], half());
        assert!(sine_momentum_at_spacing(&p, &Expr::integer(0)).is_err());
    }
}
