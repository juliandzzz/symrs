use num_rational::BigRational;
use symrs_core::{Expr, Symbol};

use super::{RgError, RgFlow};

/// Minimal-subtraction RG functions for the dimensionless φ⁴ couplings.
/// In `d = 4 − ε` the interaction is `16π² μ^ε [u (φ²)² + v Σᵢ φᵢ⁴] / 4!`.
/// At three loops, beta terms reach degree four and anomalous terms reach
/// degree three in the couplings. The coefficient `ζ(3)` is an exact `zeta(3)`
/// expression, not a floating-point approximation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Phi4Profile<const COUPLINGS: usize> {
    /// `μ ∂g_i/∂μ` at fixed bare couplings, in the profile's coupling order.
    pub beta: [Expr; COUPLINGS],
    /// `μ ∂log(Z_φ^(1/2))/∂μ`; the field exponent is `η = 2γ_φ(g*)`.
    pub gamma_phi: Expr,
    /// `μ ∂log(m²)/∂μ` at fixed bare parameters (the negative of
    /// `μ ∂log Z_{m²}/∂μ`). The thermal exponent is `1/ν = 2 − γ_m²(g*)`.
    pub gamma_mass_squared: Expr,
}

/// Exact three-loop O(n) profile in the coupling `u`.
/// Coefficients: [Kleinert and Schulte-Frohlinde, Eqs. (10), (12), (13)](https://arxiv.org/abs/cond-mat/9503038), at `v = 0`.
pub fn on_profile(n: &Expr, u: &Expr, epsilon: &Expr) -> Phi4Profile<1> {
    let v = Expr::integer(0);
    let zeta_three = Expr::apply("zeta", [Expr::integer(3)]);
    let (gamma_phi, gamma_mass_squared) = anomalous_dimensions(n, u, &v);
    Phi4Profile {
        beta: [Expr::add([
            beta_u_two_loop(n, u, &v, epsilon),
            beta_u_three_loop(n, u, &v, &zeta_three),
        ])],
        gamma_phi,
        gamma_mass_squared,
    }
}

/// Exact three-loop cubic-anisotropy profile, in coupling order `(u, v)`.
/// Coefficients: [Kleinert and Schulte-Frohlinde, Eqs. (10)–(13)](https://arxiv.org/abs/cond-mat/9503038).
pub fn cubic_profile(n: &Expr, u: &Expr, v: &Expr, epsilon: &Expr) -> Phi4Profile<2> {
    let zeta_three = Expr::apply("zeta", [Expr::integer(3)]);
    let (gamma_phi, gamma_mass_squared) = anomalous_dimensions(n, u, v);
    Phi4Profile {
        beta: [
            Expr::add([
                beta_u_two_loop(n, u, v, epsilon),
                beta_u_three_loop(n, u, v, &zeta_three),
            ]),
            Expr::add([
                beta_v_two_loop(n, u, v, epsilon),
                beta_v_three_loop(n, u, v, &zeta_three),
            ]),
        ],
        gamma_phi,
        gamma_mass_squared,
    }
}

/// Two-loop O(n) beta vector in the coupling `u`, with parameters `n` and `epsilon`.
/// Use [`on_profile`] for the additional three-loop terms.
pub fn on_beta() -> Result<RgFlow, RgError> {
    let u = Expr::symbol("u");
    let n = Expr::symbol("n");
    let epsilon = Expr::symbol("epsilon");
    RgFlow::new(
        vec![Symbol::new("u")],
        &[beta_u_two_loop(&n, &u, &Expr::integer(0), &epsilon)],
    )
}

/// Two-loop cubic beta vector in coupling order `(u, v)`, with parameters `n` and `epsilon`.
/// Use [`cubic_profile`] for the additional three-loop terms.
pub fn cubic_beta() -> Result<RgFlow, RgError> {
    let u = Expr::symbol("u");
    let v = Expr::symbol("v");
    let n = Expr::symbol("n");
    let epsilon = Expr::symbol("epsilon");
    RgFlow::new(
        vec![Symbol::new("u"), Symbol::new("v")],
        &[
            beta_u_two_loop(&n, &u, &v, &epsilon),
            beta_v_two_loop(&n, &u, &v, &epsilon),
        ],
    )
}

pub(super) fn anomalous_dimensions(n: &Expr, u: &Expr, v: &Expr) -> (Expr, Expr) {
    let n2 = affine(n, 1, 2);
    let n8 = affine(n, 1, 8);
    let field = Expr::add([
        term(1, 36, [&n2, u, u]),
        term(1, 6, [u, v]),
        term(1, 12, [v, v]),
        term(-1, 432, [&n2, &n8, u, u, u]),
        term(-1, 48, [&n8, u, u, v]),
        term(-3, 16, [u, v, v]),
        term(-1, 16, [v, v, v]),
    ]);
    let mass_squared = Expr::add([
        term(1, 3, [&n2, u]),
        v.clone(),
        term(-5, 18, [&n2, u, u]),
        term(-5, 3, [u, v]),
        term(-5, 6, [v, v]),
        term(1, 36, [&n2, &affine(n, 5, 37), u, u, u]),
        term(1, 4, [&affine(n, 5, 37), u, u, v]),
        term(1, 24, [&affine(n, 1, 251), u, v, v]),
        term(7, 2, [v, v, v]),
    ]);
    (field, mass_squared)
}

fn beta_u_two_loop(n: &Expr, u: &Expr, v: &Expr, epsilon: &Expr) -> Expr {
    Expr::add([
        term(-1, 1, [epsilon, u]),
        term(1, 3, [&affine(n, 1, 8), u, u]),
        term(2, 1, [u, v]),
        term(-1, 3, [&affine(n, 3, 14), u, u, u]),
        term(-22, 3, [u, u, v]),
        term(-5, 3, [u, v, v]),
    ])
}

fn beta_v_two_loop(n: &Expr, u: &Expr, v: &Expr, epsilon: &Expr) -> Expr {
    Expr::add([
        term(-1, 1, [epsilon, v]),
        term(4, 1, [u, v]),
        term(3, 1, [v, v]),
        term(-1, 9, [&affine(n, 5, 82), u, u, v]),
        term(-46, 3, [u, v, v]),
        term(-17, 3, [v, v, v]),
    ])
}

fn beta_u_three_loop(n: &Expr, u: &Expr, v: &Expr, zeta: &Expr) -> Expr {
    let u4 = Expr::add([
        term(1, 216, [&quadratic(n, 33, 922, 2960)]),
        term(1, 9, [&affine(n, 20, 88), zeta]),
    ]);
    let u3v = Expr::add([term(1, 36, [&affine(n, 79, 1318)]), term(64, 3, [zeta])]);
    let u2v2 = Expr::add([term(1, 24, [&affine(n, 1, 642)]), term(8, 1, [zeta])]);
    Expr::add([
        term(1, 1, [&u4, u, u, u, u]),
        term(1, 1, [&u3v, u, u, u, v]),
        term(1, 1, [&u2v2, u, u, v, v]),
        term(7, 1, [u, v, v, v]),
    ])
}

fn beta_v_three_loop(n: &Expr, u: &Expr, v: &Expr, zeta: &Expr) -> Expr {
    let u3v = Expr::add([
        term(1, 108, [&quadratic(n, -13, 368, 3284)]),
        term(1, 9, [&affine(n, 16, 224), zeta]),
    ]);
    let u2v2 = Expr::add([term(1, 24, [&affine(n, 17, 1950)]), term(64, 1, [zeta])]);
    let uv3 = Expr::add([term(131, 2, []), term(48, 1, [zeta])]);
    let v4 = Expr::add([term(145, 8, []), term(12, 1, [zeta])]);
    Expr::add([
        term(1, 1, [&u3v, u, u, u, v]),
        term(1, 1, [&u2v2, u, u, v, v]),
        term(1, 1, [&uv3, u, v, v, v]),
        term(1, 1, [&v4, v, v, v, v]),
    ])
}

fn term<const N: usize>(numerator: i64, denominator: i64, factors: [&Expr; N]) -> Expr {
    let coefficient =
        Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()));
    Expr::mul(std::iter::once(coefficient).chain(factors.into_iter().cloned()))
}

fn affine(variable: &Expr, scale: i64, offset: i64) -> Expr {
    Expr::add([term(scale, 1, [variable]), Expr::integer(offset)])
}

fn quadratic(variable: &Expr, squared: i64, linear: i64, offset: i64) -> Expr {
    Expr::add([
        term(squared, 1, [variable, variable]),
        affine(variable, linear, offset),
    ])
}
