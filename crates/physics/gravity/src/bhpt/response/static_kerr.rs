//! Static ingoing Teukolsky solution and its asymptotic connection.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Expr;

use super::coefficient::Coefficient;
use super::{KerrMode, exact, q};

/// Static future-horizon solution, normalized after stripping the ingoing factor.
///
/// With `x = (r - r₊)/(r₊ - r₋)`, `s` the nonnegative spin, and
/// `C = am/(r₊ - r₋)`, the Boyer–Lindquist radial function is
/// `R = [x(1+x)]^s (x/(1+x))^(i C) P(x)`.
/// It is `P`, not the Boyer–Lindquist phase, that is polynomial.
#[derive(Clone, Debug)]
pub struct StaticRadial {
    mode: KerrMode,
    polynomial: Vec<Coefficient>,
    connection: Coefficient,
}

/// Constructs the exact `ω = 0` ingoing radial solution.
///
/// Uses the terminating hypergeometric expression of Charalambous, Dubovsky and Ivanov,
/// [arXiv:2102.08917](https://arxiv.org/abs/2102.08917),
/// Eqs. (6.1)–(6.5), with `s` denoting minus their Teukolsky weight.
pub fn static_response(mode: &KerrMode) -> StaticRadial {
    let drag = mode.m_chi() / (&mode.kappa_squared * q(2));
    let s = i64::from(mode.spin as u32);
    let ell = i64::from(mode.ell);
    let kappa_squared = &mode.kappa_squared;
    let mut polynomial = vec![Coefficient::real(BigRational::one())];
    for k in 0..ell - s {
        let denominator = Coefficient {
            re: q(k + s + 1),
            im_over_kappa: &drag * q(2),
        };
        let numerator = q(ell - s - k) * q(ell + s + k + 1) / q(k + 1);
        let previous = &polynomial[polynomial.len() - 1];
        polynomial.push(
            previous
                .product(&denominator.reciprocal(kappa_squared), kappa_squared)
                .scale(&numerator),
        );
    }
    StaticRadial {
        mode: mode.clone(),
        polynomial,
        connection: connection(mode, drag),
    }
}

impl StaticRadial {
    /// Coefficients of `P(x)` in ascending powers, with `P(0) = 1`.
    pub fn polynomial_coefficients(&self) -> impl ExactSizeIterator<Item = Expr> + '_ {
        self.polynomial.iter().map(|c| c.to_expr(&self.mode.kappa))
    }

    /// The exact real phase parameter `C = am/(r₊ - r₋)`.
    pub fn horizon_drag(&self) -> Expr {
        Expr::mul([
            self.mode.kappa.clone(),
            exact(self.mode.m_chi() / (&self.mode.kappa_squared * q(2))),
        ])
    }

    /// Exact coefficient of the analytically separated falling branch relative
    /// to the growing one, with powers normalized in `x`.
    ///
    /// Defined by continuing `ell` off the integers before taking the limit.
    /// A polynomial in the horizon-regular frame cannot by itself determine
    /// this coefficient. It is generally nonzero and imaginary for `am ≠ 0`.
    pub fn connection_coefficient(&self) -> Expr {
        self.connection.to_expr(&self.mode.kappa)
    }

    /// Conservative static response, the real part of the exact connection.
    pub fn conservative_love(&self) -> &BigRational {
        &self.connection.re
    }

    /// Checks normalization, degree and the full exact polynomial ODE residual.
    ///
    /// The regular Frobenius solution is unique at `x = 0`: its recurrence
    /// denominators have strictly positive real part for every step.
    pub fn certifies_horizon_polynomial(&self) -> bool {
        let s = i64::from(self.mode.spin as u32);
        let ell = i64::from(self.mode.ell);
        if self.polynomial.len() as i64 != ell - s + 1
            || self.polynomial[0] != Coefficient::real(BigRational::one())
            || self.polynomial[self.polynomial.len() - 1].is_zero()
        {
            return false;
        }
        let kappa_squared = &self.mode.kappa_squared;
        let phase = self.mode.m_chi() / kappa_squared;
        // x(x+1) Pʺ + [(s+1)(2x+1)+2iC] Pʹ + [s(s+1)-ell(ell+1)] P.
        self.polynomial.iter().zip(0..).all(|(c, k): (_, i64)| {
            let diagonal =
                q(k) * q(k - 1) + q(2 * (s + 1)) * q(k) + q(s) * q(s + 1) - q(ell) * q(ell + 1);
            let mut residual = c.scale(&diagonal);
            if let Some(next) = self.polynomial.get((k + 1) as usize) {
                let derivative = Coefficient {
                    re: q(k + s + 1),
                    im_over_kappa: phase.clone(),
                };
                residual.add_assign(&derivative.product(next, kappa_squared).scale(&q(k + 1)));
            }
            residual.is_zero()
        })
    }
}

fn connection(mode: &KerrMode, drag: BigRational) -> Coefficient {
    if drag.is_zero() {
        return Coefficient::default();
    }
    let ell = i64::from(mode.ell);
    let s = i64::from(mode.spin as u32);
    let factorial = |n: i64| (2..=n).map(BigInt::from).product::<BigInt>();
    // Γ(-2ell-1)/Γ(s-ell) contributes a ratio of pole residues. The
    // remaining Γ(ell+1+2iC)/Γ(-ell+2iC) reduces to paired factors.
    let sign = if s == 1 { 1 } else { -1 };
    let prefactor = BigRational::new(
        sign * factorial(ell - s) * factorial(ell + s),
        factorial(2 * ell) * factorial(2 * ell + 1),
    );
    let four_drag_squared = &mode.kappa_squared * &drag * &drag * q(4);
    let im_over_kappa = (1..=ell).fold(prefactor * drag, |acc, j| {
        acc * (q(j) * q(j) + &four_drag_squared)
    });
    Coefficient {
        re: BigRational::zero(),
        im_over_kappa,
    }
}
