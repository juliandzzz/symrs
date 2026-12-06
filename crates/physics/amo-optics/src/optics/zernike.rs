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
mod tests {
    use super::*;
    use symrs_core::expand;

    #[test]
    fn evaluates_full_real_modes_with_signed_cosine_and_sine_factors() {
        let r = Expr::symbol("r");
        let theta = Expr::symbol("theta");
        let cosine = ZernikeMode::new(1, 1).expect("horizontal tilt");
        let sine = ZernikeMode::new(1, -1).expect("vertical tilt");
        assert_eq!(cosine.to_expr(&r, &theta), &r * cos(&theta));
        assert_eq!(sine.to_expr(&r, &theta), &r * sin(&theta));
        assert_eq!(sine.azimuthal_order(), -1);
        assert_eq!(cosine.radial(), sine.radial());

        let quarter_pi = pi().div(&4.into()).expect("nonzero denominator");
        let oblique_astigmatism = ZernikeMode::new(2, -2).expect("valid astigmatism mode");
        let axial_astigmatism = ZernikeMode::new(2, 2).expect("valid astigmatism mode");
        assert_eq!(oblique_astigmatism.to_expr(&r, &quarter_pi), &r * &r);
        assert_eq!(axial_astigmatism.to_expr(&r, &quarter_pi), 0.into());
        let defocus = ZernikeMode::new(2, 0).expect("defocus");
        assert_eq!(defocus.to_expr(&r, &theta), 2 * &r * &r - 1);
    }

    #[test]
    fn unit_disk_inner_product_certifies_angular_and_radial_orthogonality() {
        let piston = ZernikeMode::new(0, 0).expect("piston");
        let defocus = ZernikeMode::new(2, 0).expect("defocus");
        let cosine = ZernikeMode::new(2, 2).expect("axial astigmatism");
        let sine = ZernikeMode::new(2, -2).expect("oblique astigmatism");
        assert_eq!(piston.disk_inner_product(&defocus), 0.into());
        assert_eq!(defocus.disk_inner_product(&cosine), 0.into());
        assert_eq!(cosine.disk_inner_product(&sine), 0.into());
        assert_eq!(
            defocus.disk_inner_product(&defocus),
            pi().div(&3.into()).expect("nonzero norm denominator")
        );
        assert_eq!(
            sine.disk_inner_product(&sine),
            pi().div(&6.into()).expect("nonzero norm denominator")
        );
    }

    #[test]
    fn radial_coefficients_match_defocus_spherical_and_coma() {
        for (n, m, expected) in [
            (2, 0, vec![(2, 2), (0, -1)]),
            (4, 0, vec![(4, 6), (2, -6), (0, 1)]),
            (3, -1, vec![(3, 3), (1, -2)]),
            (5, 5, vec![(5, 1)]),
        ] {
            let polynomial = ZernikeRadial::new(n, m).expect("valid Zernike indices");
            assert_eq!(
                (polynomial.degree(), polynomial.order()),
                (n, m.unsigned_abs())
            );
            assert_eq!(
                polynomial
                    .coefficients()
                    .map(|(power, c)| (power, c.clone()))
                    .collect::<Vec<_>>(),
                expected
                    .into_iter()
                    .map(|(power, c)| (power, BigInt::from(c)))
                    .collect::<Vec<_>>()
            );
            assert_eq!(polynomial.evaluate(&BigRational::one()), BigRational::one());
        }
        assert_eq!(ZernikeRadial::new(7, -3), ZernikeRadial::new(7, 3));
    }

    #[test]
    fn evaluation_agrees_with_symbolic_polynomial() {
        let polynomial = ZernikeRadial::new(3, 1).expect("coma");
        let r = Expr::symbol("r");
        let expected = 3 * Expr::pow(r.clone(), 3).expect("positive power") - 2 * &r;
        assert_eq!(
            expand(&polynomial.to_expr(&r)).expect("polynomial expansion"),
            expected
        );
        assert_eq!(
            polynomial.evaluate(&BigRational::new(1.into(), 2.into())),
            BigRational::new((-5).into(), 8.into())
        );
        let constant = ZernikeRadial::new(0, 0).expect("piston");
        assert_eq!(constant.to_expr(&Expr::integer(0)), Expr::integer(1));
        assert_eq!(constant.evaluate(&BigRational::zero()), BigRational::one());
    }

    #[test]
    fn integrates_exact_radial_orthogonality_and_norms() {
        for m in 0..4 {
            let modes: Vec<_> = (0..5)
                .map(|k| {
                    ZernikeRadial::new(u32::try_from(m + 2 * k).expect("nonnegative degree"), m)
                        .expect("valid indices")
                })
                .collect();
            for a in &modes {
                for b in &modes {
                    let expected = if a == b {
                        BigRational::new(1.into(), (2 * (u64::from(a.degree()) + 1)).into())
                    } else {
                        BigRational::zero()
                    };
                    assert_eq!(a.inner_product(b), expected);
                }
            }
        }
        let piston = ZernikeRadial::new(0, 0).expect("piston");
        let tilt = ZernikeRadial::new(1, 1).expect("tilt");
        assert_eq!(
            piston.inner_product(&tilt),
            BigRational::new(1.into(), 3.into())
        );
    }

    #[test]
    fn handles_the_minimum_signed_order_without_overflow() {
        let n = 1u32 << 31;
        let polynomial = ZernikeRadial::new(n, i32::MIN).expect("valid single-term mode");
        assert_eq!(
            polynomial.coefficients().collect::<Vec<_>>(),
            vec![(n, &BigInt::one())]
        );
        assert_eq!(polynomial.evaluate(&BigRational::one()), BigRational::one());
        assert_eq!(
            polynomial.inner_product(&polynomial),
            BigRational::new(1.into(), (2 * (u64::from(n) + 1)).into())
        );
    }

    #[test]
    fn rejects_excess_and_wrong_parity_orders() {
        for (n, m) in [(0, 1), (2, 1), (1, -3), (1, i32::MIN)] {
            assert_eq!(ZernikeRadial::new(n, m), Err(ZernikeIndexError { n, m }));
        }
    }
}
