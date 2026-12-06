//! The pure SU(2) elliptic curve and its weak-coupling period data.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

/// The curve `y² = (x − u)(x² − Λ⁴)` at exact rational `u` and `Λ²`.
/// Degenerate fibers are retained and have zero discriminant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Su2Curve {
    u: BigRational,
    lambda_squared: BigRational,
}

/// Exact coefficient arrays for the Frobenius pair at `z = Λ⁴/u² = 0`.
/// For positive real `u > Λ² > 0`, the electric period is `a = √u A(z)` and
/// the geometric dual is `(i/π) [a (log(u/Λ²) + log(8) − 2) + √u B(z)]`.
/// The geometric cycle is fixed by the derivative ratio `i K(1−m)/K(m)`,
/// where `K` takes the elliptic parameter `m = 2Λ²/(u+Λ²)`. Its leading
/// asymptotic `(i/π) log(8u/Λ²)` fixes the additive electric period.
/// The same expressions define a formal series with the logarithm explicit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Su2Periods {
    electric: Vec<BigRational>,
    dual_regular: Vec<BigRational>,
}

impl Su2Curve {
    #[must_use]
    pub fn new(u: BigRational, lambda_squared: BigRational) -> Self {
        Self { u, lambda_squared }
    }

    /// The finite branch points `[u, Λ², −Λ²]`; the fourth is at infinity.
    #[must_use]
    pub fn branch_points(&self) -> [BigRational; 3] {
        [
            self.u.clone(),
            self.lambda_squared.clone(),
            -&self.lambda_squared,
        ]
    }

    /// Coefficients of the right-hand cubic in increasing degree.
    #[must_use]
    pub fn rhs_coefficients(&self) -> [BigRational; 4] {
        let lambda_fourth = self.lambda_squared.pow(2);
        [
            &self.u * &lambda_fourth,
            -lambda_fourth,
            -&self.u,
            BigRational::one(),
        ]
    }

    /// Discriminant of the monic right-hand cubic, `4Λ⁴(u² − Λ⁴)²`.
    #[must_use]
    pub fn discriminant(&self) -> BigRational {
        let lambda_fourth = self.lambda_squared.pow(2);
        let gap = self.u.pow(2) - &lambda_fourth;
        integer(4) * lambda_fourth * gap.pow(2)
    }
}

impl Su2Periods {
    /// Coefficients of `A(z)`, starting with `A(0) = 1`.
    #[must_use]
    pub fn electric(&self) -> &[BigRational] {
        &self.electric
    }

    /// Coefficients of `B(z)`, starting with `B(0) = 0`.
    #[must_use]
    pub fn dual_regular(&self) -> &[BigRational] {
        &self.dual_regular
    }
}

/// Solve `(u² − Λ⁴) f″ + f/4 = 0` through degree `order` in `z`.
#[must_use]
pub fn su2_periods(order: usize) -> Su2Periods {
    let electric = electric_series(order);
    let mut dual_regular = vec![BigRational::zero()];
    for n in 1..=order {
        let degree = integer(n);
        let previous = integer(n - 1);
        // P(B) = (1 − z) θA for P = (1 − z) θ² + z/16, θ = z d/dz.
        let forcing = &degree * &electric[n] - previous * &electric[n - 1];
        dual_regular.push(frobenius_ratio(n) * &dual_regular[n - 1] + forcing / degree.pow(2));
    }
    Su2Periods {
        electric,
        dual_regular,
    }
}

/// Coefficients of `u/a²` in `q/a⁴` through degree `order`, with `q = Λ⁴/4`.
#[must_use]
pub fn su2_mirror_map(order: usize) -> Vec<BigRational> {
    let electric = electric_series(order);
    let mut scale = BigInt::one();
    let mut mirror = vec![BigRational::one()];
    for n in 1..=order {
        scale *= 4;
        // z = (Λ⁴/a⁴) A(z)^4, u/a² = A(z)^−2. Lagrange–Bürmann turns
        // [s^n] u/a² into −[z^n] A(z)^(4n−2) / (2n−1) for s = Λ⁴/a⁴.
        let n_rat = integer(n);
        let exponent = integer(4) * &n_rat - integer(2);
        let coefficient = power_coefficient(&electric[..=n], &exponent);
        mirror.push(-coefficient * integer(scale.clone()) / (integer(2) * n_rat - integer(1)));
    }
    mirror
}

/// Coefficients of `F_inst/a²` in `q/a⁴`, starting with zero, in the
/// `−ε₁ε₂ log Z` convention. This excludes the classical, one-loop and
/// polynomial ambiguity of the geometric primitive.
#[must_use]
pub fn su2_prepotential(order: usize) -> Vec<BigRational> {
    // The Wronskian of a and D = (π/i) a_D in u is 1, so
    // d(D/a)/da = (du/da)/a². Integrating a·(D/a) and multiplying by
    // −4 gives [x^k] F_inst/a² = [x^k] (u/a²) / k, x = q/a⁴.
    let mut coefficients = su2_mirror_map(order);
    coefficients[0] = BigRational::zero();
    for (n, coefficient) in coefficients.iter_mut().enumerate().skip(1) {
        *coefficient /= integer(n);
    }
    coefficients
}

fn electric_series(order: usize) -> Vec<BigRational> {
    let mut coefficients = vec![BigRational::one()];
    for n in 1..=order {
        coefficients.push(frobenius_ratio(n) * &coefficients[n - 1]);
    }
    coefficients
}

fn frobenius_ratio(n: usize) -> BigRational {
    (integer(n - 1).pow(2) - BigRational::new(1.into(), 16.into())) / integer(n).pow(2)
}

fn power_coefficient(series: &[BigRational], exponent: &BigRational) -> BigRational {
    // F G′ = m F′ G for G = F^m and F(0) = G(0) = 1.
    let mut power = vec![BigRational::one()];
    let exponent_plus_one = exponent + BigRational::one();
    for n in 1..series.len() {
        let degree = integer(n);
        let sum: BigRational = (1..=n)
            .map(|j| (&exponent_plus_one * integer(j) - &degree) * &series[j] * &power[n - j])
            .sum();
        power.push(sum / degree);
    }
    power
        .into_iter()
        .last()
        .expect("a unit power series has a constant term")
}

fn integer(value: impl Into<BigInt>) -> BigRational {
    BigRational::from_integer(value.into())
}
