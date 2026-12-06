//! Exact four-dimensional `N = 1` superspace over the Gaussian rationals.
//!
//! A superpolynomial is an exterior polynomial in `θ¹, θ², θ̄¹, θ̄²`, in that
//! order, with supercommuting component-jet coefficients on the right. Odd
//! jets anticommute with the coordinates as well as with each other.
//! The metric is `diag(1, −1, −1, −1)` and spacetime derivatives are `∂_μ`.

pub mod compiler;

mod components;
mod coordinates;
mod spinors;
mod superfields;

pub use symrs_algebra::fields::complex_exact::GaussianRational as Gaussian;

pub use components::{ComponentMonomial, ComponentParity, ComponentPolynomial, Jet};
pub use coordinates::{SuperspacePolynomial, Theta, bar_theta_squared, theta_squared};
pub use spinors::{LorentzIndex, SpinorIndex, bar_sigma, epsilon_lower, epsilon_upper, sigma};
pub use superfields::{antichiral, chiral, vector_wz, w_alpha, wbar_dot};

fn rational(numerator: i64, denominator: i64) -> Gaussian {
    Gaussian::from_integer(numerator)
        .try_div(&Gaussian::from_integer(denominator))
        .expect("nonzero constant denominator")
}

fn pow_by_squaring<T: Clone>(
    base: &T,
    mut exponent: usize,
    mut product: T,
    multiply: impl Fn(&T, &T) -> T,
) -> T {
    if exponent == 0 {
        return product;
    }
    let mut power = base.clone();
    loop {
        if exponent & 1 != 0 {
            product = multiply(&product, &power);
        }
        exponent >>= 1;
        if exponent == 0 {
            return product;
        }
        power = multiply(&power, &power);
    }
}

#[cfg(test)]
mod tests;
