use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_core::{ExactConstant, Expr, int};

use super::{SpectrumError, spherical_eigenvalue, validate_mode};

mod numeric;
pub use numeric::{
    LeaverRootLimits, schwarzschild_gravitational_fundamental, schwarzschild_leaver_residual,
    schwarzschild_leaver_root, schwarzschild_leaver_root_with_limits,
};

/// Exact radial Leaver recurrence, in the horizon variable
/// `z = (r - r_+) / (r - r_-)` and with the ingoing-horizon/outgoing-infinity
/// prefactor of [Leaver (1985)](https://doi.org/10.1098/rspa.1985.0119).
/// In the notation of this module, the series is multiplied by
/// `exp(i*omega*r) * (r-r_-)^(-1-s+2iw+i*sigma_+) * (r-r_+)^(-s-i*sigma_+)`,
/// with `sigma_+ = (2*w*r_+ - m*a)/(r_+ - r_-)`.
#[derive(Clone, Debug)]
pub struct LeaverRadial {
    // The alpha, beta, gamma polynomials in n, each in ascending powers.
    rows: [[Expr; 3]; 3],
}

/// Coefficients of `alpha_n*u_(n+1) + beta_n*u_n + gamma_n*u_(n-1) = 0`.
/// Leaver sets `u_(-1) = 0`; bilateral MST retains *both* neighbors at `n = 0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadialCoefficients {
    pub alpha: Expr,
    pub beta: Expr,
    pub gamma: Expr,
}

impl RadialCoefficients {
    /// Exact residual in increasing index order `(uₙ₋₁, uₙ, uₙ₊₁)`.
    pub fn residual(&self, previous: &Expr, current: &Expr, next: &Expr) -> Expr {
        &self.gamma * previous + &self.beta * current + &self.alpha * next
    }
}

impl LeaverRadial {
    /// Returns the three exact coefficients at Frobenius index `n`.
    pub fn coefficients(&self, n: u64) -> RadialCoefficients {
        let n = Expr::integer(n);
        let [alpha, beta, gamma] = self.rows.each_ref().map(|[a, b, c]| a + &n * (b + &n * c));
        RadialCoefficients { alpha, beta, gamma }
    }
}

/// Constructs the exact recurrence for subextremal Kerr, with integer spin
/// weight `spin`, azimuthal number `m`, and `w = M*omega`. The input
/// `angular_a` is `A`, not `lambda`; it may be symbolic or complex.
///
/// `chi = a/M` is real, with `|chi| < 1`. For symbolic `chi` the caller
/// must supply this domain; the exact square root and reciprocal also carry
/// their domain conditions in the resulting expressions. With
/// `kappa = sqrt(1 - chi²)`, the horizons are `r_± = M(1 ± kappa)`.
///
/// This is [Cook & Zalutskiy (2014), Eqs. (23)–(32)](https://arxiv.org/abs/1410.7698)
/// in the variables `u = i*w` and `t = i*(2*w - m*chi)/kappa`.
///
/// # Errors
/// Returns an error if `chi` is a rational outside `(-1, 1)` or if the
/// horizon square root or its reciprocal is undefined.
pub fn kerr_leaver_radial(
    spin: i32,
    m: i32,
    chi: &Expr,
    w: &Expr,
    angular_a: &Expr,
) -> Result<LeaverRadial, SpectrumError> {
    if chi
        .as_rational()
        .is_some_and(|x| x.abs() >= BigRational::one())
    {
        return Err(SpectrumError::NotSubextremal);
    }
    let chi_sq = chi * chi;
    let kappa = Expr::pow_rational(1 - &chi_sq, BigRational::new(1.into(), 2.into()))?;
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let u = &i * w;
    let t = (2 * &u - i * chi * i64::from(m)).div(&kappa)?;
    Ok(radial_from_parameters(
        spin, &kappa, &chi_sq, &u, &t, angular_a,
    ))
}

/// Constructs the exact Schwarzschild radial recurrence with `w = M*omega`.
/// It is independent of `m` since `a = 0`; `A = l(l+1) - s(s+1)`.
///
/// # Errors
/// Returns [`SpectrumError::InvalidMode`] if `ell < |spin|`.
pub fn schwarzschild_leaver_radial(
    spin: i32,
    ell: u32,
    w: &Expr,
) -> Result<LeaverRadial, SpectrumError> {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    schwarzschild_radial_in_u(spin, ell, &(i * w))
}

fn schwarzschild_radial_in_u(spin: i32, ell: u32, u: &Expr) -> Result<LeaverRadial, SpectrumError> {
    validate_mode(spin, ell, 0)?;
    let angular_a = Expr::integer(spherical_eigenvalue(spin, ell));
    Ok(radial_from_parameters(
        spin,
        &int(1),
        &int(0),
        u,
        &(2 * u),
        &angular_a,
    ))
}

fn radial_from_parameters(
    spin: i32,
    kappa: &Expr,
    chi_sq: &Expr,
    u: &Expr,
    t: &Expr,
    angular_a: &Expr,
) -> LeaverRadial {
    let s = i64::from(spin);
    let d0 = 1 - s - 2 * u - t;
    let d1 = -4 + (8 + 4 * kappa) * u + 2 * t;
    let d2 = 3 + s - 6 * u - t;
    let horizon_factor = 4 + 2 * kappa;
    let d3 = -angular_a - s - 1 + &horizon_factor * u - (12 + 8 * kappa - chi_sq) * (u * u)
        + (1 - horizon_factor * u) * t;
    let d4 = (1 + s - 2 * u - t) * (1 - 4 * u);

    LeaverRadial {
        rows: [
            [d0.clone(), d0 + 1, int(1)],
            [d3, d1 + 2, int(-2)],
            [d4 - &d2 + 2, d2 - 3, int(1)],
        ],
    }
}
