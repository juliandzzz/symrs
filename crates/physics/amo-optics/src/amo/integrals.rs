//! Cartesian primitive Gaussian integrals and the Boys auxiliary function.
//!
//! The primitive is the unnormalized Cartesian monomial about its center times
//! `exp(-α |r − A|²)`. Use its normalization factor when forming normalized
//! primitives or contracted orbitals. Integrals use atomic units.

use std::f64::consts::PI;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_core::{Expr, ExprError};
use thiserror::Error;

pub use self::boys::{
    MAX_BOYS_ORDER, boys_derivative, boys_expr, boys_f64, boys_recurrence_rhs, boys_table_f64,
};
pub use self::coulomb::{
    electron_repulsion, electron_repulsion_exact, nuclear_attraction, nuclear_attraction_exact,
};

mod boys;
mod coulomb;
mod pair;

use self::pair::{GaussianPair, exact, rational, square_root};

/// Maximum total Cartesian degree across the primitives of one integral.
pub const MAX_TOTAL_ANGULAR_MOMENTUM: u16 = 16;

/// Cartesian powers of the x, y and z displacements from a primitive center.
pub type CartesianPowers = [u8; 3];

/// A primitive Cartesian Gaussian with finite real center and positive exponent.
#[derive(Clone, Debug, PartialEq)]
pub struct CartesianGaussian<T = f64> {
    exponent: T,
    center: [T; 3],
    powers: CartesianPowers,
}

/// Invalid parameters or unsupported evaluation range for a Gaussian integral.
#[derive(Debug, Error)]
pub enum IntegralError {
    /// A primitive exponent was not strictly positive and finite.
    #[error("Gaussian exponent must be strictly positive and finite")]
    InvalidExponent,
    /// A coordinate, charge, or raw rational with denominator zero is invalid.
    #[error("Gaussian center, nuclear center and charge must be finite")]
    InvalidGeometry,
    /// Total angular degree exceeds the supported recurrence budget.
    #[error("total angular degree {degree} exceeds {MAX_TOTAL_ANGULAR_MOMENTUM}")]
    AngularDegree {
        /// Sum of the Cartesian powers of all primitives involved.
        degree: u16,
    },
    /// Boys order exceeds the supported evaluation range.
    #[error("Boys order {order} exceeds {MAX_BOYS_ORDER}")]
    BoysOrder {
        /// Requested order.
        order: u16,
    },
    /// The floating-point Boys function requires a finite nonnegative argument.
    #[error("numerical Boys argument must be finite and nonnegative")]
    InvalidBoysArgument,
    /// A floating-point intermediate or result was outside the supported range.
    #[error("Gaussian integral exceeds the supported floating-point range")]
    NumericRange,
    /// Failure constructing an exact scalar expression.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Failure constructing the symbolic Boys hypergeometric expression.
    #[error(transparent)]
    Hypergeometric(#[from] symrs::HypergeometricError),
    /// Failure evaluating the error function for the numerical Boys seed.
    #[error(transparent)]
    SpecialFunction(#[from] symrs::SpecialEvalError),
}

impl<T> CartesianGaussian<T> {
    /// The exponent α.
    pub fn exponent(&self) -> &T {
        &self.exponent
    }

    /// The center coordinates in bohr.
    pub fn center(&self) -> &[T; 3] {
        &self.center
    }

    /// The x, y and z monomial powers.
    pub fn powers(&self) -> CartesianPowers {
        self.powers
    }
}

impl CartesianGaussian {
    /// Constructs a primitive from floating-point parameters.
    ///
    /// # Errors
    /// Rejects a nonpositive/nonfinite exponent, nonfinite center, or excess angular degree.
    pub fn new(
        exponent: f64,
        center: [f64; 3],
        powers: CartesianPowers,
    ) -> Result<Self, IntegralError> {
        if !exponent.is_finite() || exponent <= 0.0 {
            return Err(IntegralError::InvalidExponent);
        }
        if !center.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(IntegralError::InvalidGeometry);
        }
        check_degree([powers])?;
        Ok(Self {
            exponent,
            center,
            powers,
        })
    }

    /// The factor multiplying this primitive to give unit L² norm.
    ///
    /// # Errors
    /// Returns [`IntegralError::NumericRange`] if the normalization overflows.
    pub fn normalization(&self) -> Result<f64, IntegralError> {
        let log_alpha = self.exponent.ln();
        let radial = 0.75 * (log_alpha + 2.0_f64.ln() - PI.ln());
        let angular = 0.5
            * (f64::from(degree(self.powers)) * (log_alpha + 4.0_f64.ln())
                - (odd_double_factorials(self.powers) as f64).ln());
        finite_result((radial + angular).exp())
    }
}

impl CartesianGaussian<BigRational> {
    /// Constructs a primitive from exact rational parameters.
    ///
    /// # Errors
    /// Rejects a nonpositive exponent, malformed ratio, or excess angular degree.
    pub fn new_exact(
        exponent: BigRational,
        center: [BigRational; 3],
        powers: CartesianPowers,
    ) -> Result<Self, IntegralError> {
        let exponent = canonical_rational(exponent).ok_or(IntegralError::InvalidExponent)?;
        if !exponent.is_positive() {
            return Err(IntegralError::InvalidExponent);
        }
        let center = canonical_center(&center)?;
        check_degree([powers])?;
        Ok(Self {
            exponent,
            center,
            powers,
        })
    }

    /// The exact factor multiplying this primitive to give unit L² norm.
    ///
    /// # Errors
    /// Propagates an exact expression construction error.
    pub fn normalization_exact(&self) -> Result<Expr, IntegralError> {
        let pi_power = Expr::pow_rational(symrs::pi(), rational(-3, 4))?;
        let radial = Expr::pow_rational(exact(&self.exponent * rational(2, 1)), rational(3, 4))?;
        let angular = (&self.exponent * rational(4, 1)).pow(i32::from(degree(self.powers)))
            / num_bigint::BigInt::from(odd_double_factorials(self.powers));
        Ok(Expr::mul([pi_power, radial, square_root(exact(angular))?]))
    }
}

/// Evaluates the overlap ⟨a|b⟩ of two unnormalized Cartesian primitives.
///
/// # Errors
/// Rejects excess total angular degree or unsupported floating-point range.
pub fn overlap(a: &CartesianGaussian, b: &CartesianGaussian) -> Result<f64, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.with_overlap_prefactor(pair.overlap(a.powers, b.powers))
}

/// Constructs the exact overlap ⟨a|b⟩ of two unnormalized Cartesian primitives.
///
/// # Errors
/// Rejects excess total angular degree or an exact expression construction error.
pub fn overlap_exact(
    a: &CartesianGaussian<BigRational>,
    b: &CartesianGaussian<BigRational>,
) -> Result<Expr, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.overlap_expression(pair.overlap(a.powers, b.powers))
}

/// Evaluates the kinetic integral ⟨a|−∇²/2|b⟩ of two unnormalized primitives.
///
/// # Errors
/// Rejects excess total angular degree or unsupported floating-point range.
pub fn kinetic(a: &CartesianGaussian, b: &CartesianGaussian) -> Result<f64, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.with_overlap_prefactor(pair.kinetic(a.powers, b))
}

/// Constructs the exact kinetic integral ⟨a|−∇²/2|b⟩ of unnormalized primitives.
///
/// # Errors
/// Rejects excess total angular degree or an exact expression construction error.
pub fn kinetic_exact(
    a: &CartesianGaussian<BigRational>,
    b: &CartesianGaussian<BigRational>,
) -> Result<Expr, IntegralError> {
    check_degree([a.powers, b.powers])?;
    let pair = GaussianPair::new(a, b)?;
    pair.overlap_expression(pair.kinetic(a.powers, b))
}

fn check_degree<const N: usize>(powers: [CartesianPowers; N]) -> Result<u16, IntegralError> {
    let degree: u16 = powers.into_iter().map(degree).sum();
    if degree > MAX_TOTAL_ANGULAR_MOMENTUM {
        return Err(IntegralError::AngularDegree { degree });
    }
    Ok(degree)
}

fn degree(powers: CartesianPowers) -> u16 {
    powers.into_iter().map(u16::from).sum()
}

fn odd_double_factorials(powers: CartesianPowers) -> u64 {
    powers
        .into_iter()
        .flat_map(|l| (0..u64::from(l)).map(|k| 2 * k + 1))
        .product()
}

fn finite_result(value: f64) -> Result<f64, IntegralError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IntegralError::NumericRange)
    }
}

fn canonical_rational(value: BigRational) -> Option<BigRational> {
    (!value.denom().is_zero())
        .then(|| BigRational::new(value.numer().clone(), value.denom().clone()))
}

fn canonical_center(center: &[BigRational; 3]) -> Result<[BigRational; 3], IntegralError> {
    let [x, y, z] = center.clone().map(canonical_rational);
    match (x, y, z) {
        (Some(x), Some(y), Some(z)) => Ok([x, y, z]),
        _ => Err(IntegralError::InvalidGeometry),
    }
}

#[cfg(test)]
mod tests;
