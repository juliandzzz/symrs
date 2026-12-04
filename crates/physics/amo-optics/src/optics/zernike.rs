//! Exact real Zernike modes and radial polynomials on the unit disk.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Pow, Zero};
use symrs::math::trigsimp;
use symrs::{cos, pi, sin};
use symrs_core::Expr;
use thiserror::Error;

/// A real Zernike mode with radial normalization `R_n^|m|(1) = 1`.
///
/// Positive orders use `cos(m θ)`, negative orders use `sin(|m| θ)`,
/// and the zero-order angular factor is one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ZernikeMode {
    radial: ZernikeRadial,
    signed_order: i32,
}

/// The radial factor `R_n^|m|` of a Zernike mode on the unit disk.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ZernikeRadial {
    degree: u32,
    order: u32,
    coefficients: Vec<BigInt>,
}

/// Invalid Zernike mode indices.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[error("Zernike indices require |m| ≤ n and even n − |m|; got n={n}, m={m}")]
pub struct ZernikeIndexError {
    /// Requested radial degree.
    pub n: u32,
    /// Requested signed azimuthal order.
    pub m: i32,
}

impl ZernikeMode {
    /// Constructs the real mode `Z_n^m`.
    ///
    /// # Errors
    /// Returns [`ZernikeIndexError`] if `|m| > n` or `n - |m|` is odd.
    pub fn new(n: u32, m: i32) -> Result<Self, ZernikeIndexError> {
        Ok(Self {
            radial: ZernikeRadial::new(n, m)?,
            signed_order: m,
        })
    }

    /// Returns the radial factor of this mode.
    pub const fn radial(&self) -> &ZernikeRadial {
        &self.radial
    }

    /// Returns the signed azimuthal index `m`.
    pub const fn azimuthal_order(&self) -> i32 {
        self.signed_order
    }

    /// Constructs the exact angular factor at an angle in radians.
    pub fn angular_factor(&self, angle: &Expr) -> Expr {
        if self.signed_order == 0 {
            return Expr::integer(1).with_conditions(angle.domain_conditions().iter().cloned());
        }
        let argument = i64::from(self.radial.order()) * angle;
        trigsimp(&if self.signed_order > 0 {
            cos(argument)
        } else {
            sin(argument)
        })
    }

    /// Constructs the exact real mode in polar coordinates.
    pub fn to_expr(&self, radius: &Expr, angle: &Expr) -> Expr {
        self.radial.to_expr(radius) * self.angular_factor(angle)
    }

    /// Integrates the product of two real modes over the unit disk.
    ///
    /// The area measure is `ρ dρ dθ` (`0 ≤ θ ≤ 2π`). Distinct modes are
    /// orthogonal. The squared norm is `π/(n + 1)` for `m = 0` and
    /// `π/(2 (n + 1))` otherwise.
    pub fn disk_inner_product(&self, other: &Self) -> Expr {
        if self.signed_order != other.signed_order {
            return Expr::integer(0);
        }
        let radial = self.radial.inner_product(&other.radial);
        let angular = if self.signed_order == 0 {
            2 * pi()
        } else {
            pi()
        };
        Expr::from_normalized_rational(radial) * angular
    }
}

impl ZernikeRadial {
    /// Constructs the radial factor for signed azimuthal order `m`.
    ///
    /// # Errors
    /// Returns [`ZernikeIndexError`] if `|m| > n` or `n - |m|` is odd.
    pub fn new(n: u32, m: i32) -> Result<Self, ZernikeIndexError> {
        let order = m.unsigned_abs();
        if order > n || !(n - order).is_multiple_of(2) {
            return Err(ZernikeIndexError { n, m });
        }
        Ok(Self {
            degree: n,
            order,
            coefficients: radial_coefficients(n, (n - order) / 2),
        })
    }

    /// Returns the radial degree `n`.
    pub const fn degree(&self) -> u32 {
        self.degree
    }

    /// Returns the unsigned azimuthal order `|m|`.
    pub const fn order(&self) -> u32 {
        self.order
    }

    /// Iterates over `(power of ρ, coefficient)` in descending power order.
    pub fn coefficients(&self) -> impl Iterator<Item = (u32, &BigInt)> {
        (self.order..=self.degree)
            .rev()
            .step_by(2)
            .zip(&self.coefficients)
    }

    /// Evaluates the radial polynomial exactly, including outside the unit disk.
    pub fn evaluate(&self, radius: &BigRational) -> BigRational {
        let square = radius * radius;
        let value = self
            .coefficients
            .iter()
            .fold(BigRational::zero(), |acc, c| {
                acc * &square + BigRational::from_integer(c.clone())
            });
        value * Pow::pow(radius, self.order)
    }

    /// Constructs the radial polynomial as a symbolic expression in `radius`.
    pub fn to_expr(&self, radius: &Expr) -> Expr {
        let square = radius * radius;
        let value = self.coefficients.iter().fold(Expr::integer(0), |acc, c| {
            acc * &square + Expr::integer(c.clone())
        });
        value * symbolic_power(radius, self.order)
    }

    /// Integrates `self(ρ) other(ρ) ρ dρ` over `0 ≤ ρ ≤ 1` exactly.
    ///
    /// At a fixed azimuthal order this is zero for distinct radial degrees,
    /// and `1 / (2 (n + 1))` for equal degrees. Distinct azimuthal orders
    /// need not be orthogonal under the radial inner product alone.
    pub fn inner_product(&self, other: &Self) -> BigRational {
        let mut result = BigRational::zero();
        for (i, a) in self.coefficients() {
            for (j, b) in other.coefficients() {
                result += BigRational::new(a * b, (u64::from(i) + u64::from(j) + 2).into());
            }
        }
        result
    }
}

fn radial_coefficients(n: u32, k: u32) -> Vec<BigInt> {
    let high = n - k;
    let mut coefficient = BigInt::one();
    for i in 1..=k {
        coefficient *= high + i;
        coefficient /= i;
    }
    let mut coefficients = vec![coefficient.clone()];
    // Consecutive coefficients have ratio −(high − s)(k − s) / ((s + 1)(n − s)).
    for s in 0..k {
        coefficient *= high - s;
        coefficient *= k - s;
        coefficient /= s + 1;
        coefficient /= n - s;
        coefficient = -coefficient;
        coefficients.push(coefficient.clone());
    }
    coefficients
}

fn symbolic_power(base: &Expr, exponent: u32) -> Expr {
    if exponent == 0 {
        return 1.into();
    }
    Expr::pow(base.clone(), exponent).expect("positive integer powers are defined")
}

#[cfg(test)]
mod tests;
