//! Static ingoing Teukolsky solution and its asymptotic connection.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;
use symrs_core::{ExactConstant, Expr, int};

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
    rotation: StaticRotation,
    polynomial: Vec<StaticCoefficient>,
    connection: StaticCoefficient,
}

/// Constructs the exact `ω = 0` ingoing radial solution.
///
/// Uses the terminating hypergeometric expression of Charalambous, Dubovsky and Ivanov,
/// [arXiv:2102.08917](https://arxiv.org/abs/2102.08917),
/// Eqs. (6.1)–(6.5), with `s` denoting minus their Teukolsky weight.
pub fn static_response(mode: &KerrMode) -> StaticRadial {
    let rotation = StaticRotation::new(mode);
    let s = i64::from(mode.spin as u32);
    let ell = i64::from(mode.ell);
    let mut polynomial = vec![StaticCoefficient::one()];
    for k in 0..ell - s {
        let numerator = q(ell - s - k) * q(ell + s + k + 1) / q(k + 1);
        let previous = &polynomial[polynomial.len() - 1];
        polynomial.push(previous.advance(&rotation, &q(k + s + 1), &numerator));
    }
    StaticRadial {
        mode: mode.clone(),
        connection: connection(&rotation, s, ell),
        rotation,
        polynomial,
    }
}

impl StaticRadial {
    /// Coefficients of `P(x)` in ascending powers, with `P(0) = 1`.
    pub fn polynomial_coefficients(&self) -> impl ExactSizeIterator<Item = Expr> + '_ {
        self.polynomial.iter().map(|c| c.to_expr(&self.mode))
    }

    /// The exact real phase parameter `C = am/(r₊ - r₋)`.
    pub fn horizon_drag(&self) -> Expr {
        let value = self
            .rotation
            .m_chi
            .scale(&BigRational::new(1.into(), 2.into()));
        self.mode
            .guard(divide(eval(&value, self.mode.chi()), &self.mode.kappa))
    }

    /// Exact coefficient of the analytically separated falling branch relative
    /// to the growing one, with powers normalized in `x`.
    ///
    /// Defined by continuing `ell` off the integers before taking the limit.
    /// A polynomial in the horizon-regular frame cannot by itself determine
    /// this coefficient. It is generally nonzero and imaginary for `am ≠ 0`.
    pub fn connection_coefficient(&self) -> Expr {
        self.connection.to_expr(&self.mode)
    }

    /// Conservative static response, the real part of the exact connection.
    pub fn conservative_love(&self) -> &BigRational {
        static VANISHING: BigRational = BigRational::ZERO;
        &VANISHING
    }

    /// Checks normalization, degree and the full exact polynomial ODE residual.
    ///
    /// The regular Frobenius solution is unique at `x = 0`: its recurrence
    /// denominators have strictly positive real part for every step.
    pub fn certifies_horizon_polynomial(&self) -> bool {
        let s = i64::from(self.mode.spin as u32);
        let ell = i64::from(self.mode.ell);
        if self.polynomial.len() as i64 != ell - s + 1
            || self.polynomial[0] != StaticCoefficient::one()
        {
            return false;
        }
        // x(x+1) Pʺ + [(s+1)(2x+1)+2iC] Pʹ + [s(s+1)-ell(ell+1)] P.
        let kappa_squared = &self.rotation.kappa_squared;
        let m_chi = &self.rotation.m_chi;
        self.polynomial.iter().zip(0..).all(|(c, k): (_, i64)| {
            let diagonal =
                q(k) * q(k - 1) + q(2 * (s + 1)) * q(k) + q(s) * q(s + 1) - q(ell) * q(ell + 1);
            if let Some(next) = self.polynomial.get((k + 1) as usize) {
                let d_kappa_squared = kappa_squared.scale(&q(k + s + 1));
                let factor = c.denominator.scale(&q(k + 1));
                let direct = kappa_squared * &next.denominator.scale(&diagonal);
                let re = &d_kappa_squared * &next.re - kappa_squared * &(m_chi * &next.im);
                let im = &d_kappa_squared * &next.im + m_chi * &next.re;
                (&direct * &c.re + &factor * re).is_zero()
                    && (&direct * &c.im + &factor * im).is_zero()
            } else {
                diagonal.is_zero() && !(c.re.is_zero() && c.im.is_zero())
            }
        })
    }
}

#[derive(Clone, Debug)]
struct StaticRotation {
    kappa_squared: UniPolynomial,
    m_chi: UniPolynomial,
}

impl StaticRotation {
    fn new(mode: &KerrMode) -> Self {
        let chi = match mode.chi().as_rational() {
            Some(value) => UniPolynomial::constant(value.clone()),
            None => UniPolynomial::monomial(1, BigRational::one()),
        };
        Self {
            kappa_squared: UniPolynomial::one() - &chi * &chi,
            m_chi: chi.scale(&q(mode.m)),
        }
    }
}

/// `(re + i κ im) / denominator`, with polynomials in the real spin parameter.
#[derive(Clone, Debug, Eq, PartialEq)]
struct StaticCoefficient {
    re: UniPolynomial,
    im: UniPolynomial,
    denominator: UniPolynomial,
}

impl StaticCoefficient {
    fn one() -> Self {
        Self {
            re: UniPolynomial::one(),
            im: UniPolynomial::zero(),
            denominator: UniPolynomial::one(),
        }
    }

    fn advance(&self, rotation: &StaticRotation, d: &BigRational, factor: &BigRational) -> Self {
        // Invert d + i mχ/κ by multiplying by the conjugate and clearing κ².
        let kappa_squared = &rotation.kappa_squared;
        let t = &rotation.m_chi;
        if t.is_zero() {
            return Self {
                re: self.re.scale(&(factor / d)),
                im: UniPolynomial::zero(),
                denominator: self.denominator.clone(),
            };
        }
        let d_kappa_squared = kappa_squared.scale(d);
        Self {
            re: (kappa_squared * &(self.re.scale(d) + &self.im * t)).scale(factor),
            im: (&d_kappa_squared * &self.im - t * &self.re).scale(factor),
            denominator: &self.denominator * (d_kappa_squared.scale(d) + t * t),
        }
    }

    fn to_expr(&self, mode: &KerrMode) -> Expr {
        let chi = mode.chi();
        let denominator = eval(&self.denominator, chi);
        let re = divide(eval(&self.re, chi), &denominator);
        let im = divide(eval(&self.im, chi), &denominator);
        if im.is_zero() {
            return mode.guard(re);
        }
        mode.guard(re + Expr::exact_constant(ExactConstant::ImaginaryUnit) * &mode.kappa * im)
    }
}

fn connection(rotation: &StaticRotation, s: i64, ell: i64) -> StaticCoefficient {
    if rotation.m_chi.is_zero() {
        return StaticCoefficient {
            re: UniPolynomial::zero(),
            ..StaticCoefficient::one()
        };
    }
    let factorial = |n: i64| (2..=n).map(BigInt::from).product::<BigInt>();
    // Γ(-2ell-1)/Γ(s-ell) contributes a ratio of pole residues. The
    // remaining Γ(ell+1+2iC)/Γ(-ell+2iC) reduces to paired factors.
    let sign = if s == 1 { 1 } else { -1 };
    let prefactor = BigRational::new(
        sign * factorial(ell - s) * factorial(ell + s),
        2 * factorial(2 * ell) * factorial(2 * ell + 1),
    );
    let kappa_squared = &rotation.kappa_squared;
    let t_squared = &rotation.m_chi * &rotation.m_chi;
    let mut im = rotation.m_chi.scale(&prefactor);
    let mut denominator = kappa_squared.clone();
    for j in 1..=ell {
        im *= kappa_squared.scale(&(q(j) * q(j))) + &t_squared;
        denominator *= kappa_squared;
    }
    StaticCoefficient {
        re: UniPolynomial::zero(),
        im,
        denominator,
    }
}

fn eval(polynomial: &UniPolynomial, at: &Expr) -> Expr {
    polynomial
        .coefficients()
        .iter()
        .rev()
        .fold(int(0), |value, c| value * at + exact(c.clone()))
}

fn divide(numerator: Expr, denominator: &Expr) -> Expr {
    if numerator.is_zero() {
        return numerator;
    }
    numerator
        .div(denominator)
        .expect("nonzero on the subextremal Kerr domain")
}
