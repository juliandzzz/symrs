//! Weierstrass Laurent series and complex evaluation by duplication.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionError, HighPrecisionReal as Real,
};
use symrs_algebra::linear::RingContext;
use symrs_algebra::series::{SeriesError, product_coefficient};

use crate::{AntError, Result};

/// The analytic Weierstrass functions for invariants `(g₂, g₃)`.
#[derive(Clone, Debug)]
pub struct WeierstrassFunctions {
    g2: Complex,
    g3: Complex,
}

/// Values of `(℘, ℘′, ζ, σ)` at a common argument.
#[derive(Clone, Debug)]
pub struct WeierstrassValues {
    wp: Complex,
    derivative: Complex,
    zeta: Complex,
    sigma: Complex,
}

impl WeierstrassFunctions {
    /// Constructs the functions for equal-precision invariants with nonzero discriminant.
    pub fn new(g2: Complex, g3: Complex) -> Result<Self> {
        if g2.precision() != g3.precision() {
            return Err(AntError::InvalidInput("Weierstrass precision mismatch"));
        }
        if discriminant_zero(&g2, &g3) {
            return Err(AntError::InvalidInput("singular Weierstrass invariants"));
        }
        Ok(Self { g2, g3 })
    }

    /// Returns `[c₁, …, c_terms]` for `℘(z) = z⁻² + Σ cₙ z²ⁿ`.
    /// Integrate the regular tail with a minus sign to obtain `ζ(z) - 1/z`,
    /// and integrate again to obtain `log(σ(z)/z)`.
    pub fn wp_laurent(&self, terms: usize) -> Result<Vec<Complex>> {
        if terms > 512 {
            return Err(AntError::ResourceLimit(
                "Weierstrass Laurent coefficient count",
            ));
        }
        coefficients(&self.g2, &self.g3, terms)
    }

    /// Evaluates all four functions at the invariants' precision.
    ///
    /// Reduces `z` into the Laurent convergence disk, then applies duplication.
    /// This is numerical, not an enclosure. Evaluation near the period lattice
    /// is ill-conditioned and can require higher input precision.
    pub fn evaluate(&self, z: &Complex) -> Result<WeierstrassValues> {
        if z.precision() != self.g2.precision() {
            return Err(AntError::InvalidInput("Weierstrass precision mismatch"));
        }
        if z.is_zero() {
            return Err(AntError::InvalidInput("Weierstrass pole at zero"));
        }
        let output = z.precision();
        let steps = self.duplications(z)?;
        let working = BinaryPrecision::new(output.bits() + 32 + 4 * steps)
            .map_err(|_| AntError::ResourceLimit("Weierstrass working precision"))?;
        let z0 = scale(&with_precision(z, working)?, 1, 1_i64 << steps)?;
        let g2 = with_precision(&self.g2, working)?;
        let g3 = with_precision(&self.g3, working)?;
        let mut values = seed(&z0, &g2, &g3)?;
        for _ in 0..steps {
            values = values.duplicate(&g2)?;
        }
        values.with_precision(output)
    }

    /// Evaluates the entire function σ, including its zero at the origin.
    pub fn sigma(&self, z: &Complex) -> Result<Complex> {
        if z.precision() != self.g2.precision() {
            return Err(AntError::InvalidInput("Weierstrass precision mismatch"));
        }
        if z.is_zero() {
            return Ok(Complex::zero(z.precision()));
        }
        Ok(self.evaluate(z)?.sigma)
    }

    fn duplications(&self, z: &Complex) -> Result<u32> {
        fn norm_bound(value: &Complex) -> BigRational {
            value.real().to_rational().abs() + value.imaginary().to_rational().abs()
        }
        let z_bound = norm_bound(z);
        let mut a = norm_bound(&self.g2) * z_bound.pow(4) * BigInt::from(1 << 8);
        let mut b = norm_bound(&self.g3) * z_bound.pow(6) * BigInt::from(1 << 12);
        for steps in 0..=48 {
            if a.numer() <= a.denom() && b.numer() <= b.denom() {
                return Ok(steps);
            }
            a /= BigInt::from(16);
            b /= BigInt::from(64);
        }
        Err(AntError::ResourceLimit("Weierstrass argument reduction"))
    }
}

impl WeierstrassValues {
    pub const fn wp(&self) -> &Complex {
        &self.wp
    }

    pub const fn derivative(&self) -> &Complex {
        &self.derivative
    }

    pub const fn zeta(&self) -> &Complex {
        &self.zeta
    }

    pub const fn sigma(&self) -> &Complex {
        &self.sigma
    }

    fn duplicate(self, g2: &Complex) -> Result<Self> {
        let second = scale(&pow(&self.wp, 2)?, 6, 1)?.checked_sub(&scale(g2, 1, 2)?)?;
        let ratio = second.checked_div(&self.derivative)?;
        let ratio2 = pow(&ratio, 2)?;
        let wp = scale(&ratio2, 1, 4)?.checked_sub(&scale(&self.wp, 2, 1)?)?;
        let factor = scale(&self.wp, 12, 1)?.checked_sub(&ratio2)?;
        let derivative =
            scale(&ratio.checked_mul(&factor)?, 1, 4)?.checked_sub(&self.derivative)?;
        let zeta = scale(&self.zeta, 2, 1)?.checked_add(&scale(&ratio, 1, 2)?)?;
        let sigma = scale(&self.derivative, -1, 1)?.checked_mul(&pow(&self.sigma, 4)?)?;
        Ok(Self {
            wp,
            derivative,
            zeta,
            sigma,
        })
    }

    fn with_precision(&self, precision: BinaryPrecision) -> Result<Self> {
        Ok(Self {
            wp: with_precision(&self.wp, precision)?,
            derivative: with_precision(&self.derivative, precision)?,
            zeta: with_precision(&self.zeta, precision)?,
            sigma: with_precision(&self.sigma, precision)?,
        })
    }
}

fn seed(z: &Complex, g2: &Complex, g3: &Complex) -> Result<WeierstrassValues> {
    let precision = z.precision();
    let one = Complex::one(precision);
    let z_exact = exact_parts(z);
    let [x, y] = &z_exact;
    let modulus_squared = x.pow(2) + y.pow(2);
    let inv_z = round_parts([x / &modulus_squared, -y / modulus_squared], precision)?;
    let mut wp = one.clone();
    let mut derivative = scale(&one, -2, 1)?;
    let mut zeta = one;
    let mut log_sigma = Complex::zero(precision);
    // For rₙ = cₙ z²ⁿ⁺², the reduction bounds give |rₙ| ≤ 16⁻⁽ⁿ⁺¹⁾ by induction.
    let z2 = mul_parts(&z_exact, &z_exact);
    let z4 = mul_parts(&z2, &z2);
    let z6 = mul_parts(&z2, &z4);
    let a = round_parts(mul_parts(&exact_parts(g2), &z4), precision)?;
    let b = round_parts(mul_parts(&exact_parts(g3), &z6), precision)?;
    let terms = precision.bits().div_ceil(4) as usize + 1;
    for (i, coefficient) in coefficients(&a, &b, terms)?.iter().enumerate() {
        let k = 2 * (i as i64 + 1);
        wp = wp.checked_add(coefficient)?;
        derivative = derivative.checked_add(&scale(coefficient, k, 1)?)?;
        zeta = zeta.checked_sub(&scale(coefficient, 1, k + 1)?)?;
        log_sigma = log_sigma.checked_sub(&scale(coefficient, 1, (k + 1) * (k + 2))?)?;
    }
    Ok(WeierstrassValues {
        wp: pow(&inv_z, 2)?.checked_mul(&wp)?,
        derivative: pow(&inv_z, 3)?.checked_mul(&derivative)?,
        zeta: inv_z.checked_mul(&zeta)?,
        sigma: z.checked_mul(&exp(&log_sigma)?)?,
    })
}

fn coefficients(a: &Complex, b: &Complex, terms: usize) -> Result<Vec<Complex>> {
    let ring = ComplexRing(a.precision());
    let mut result = Vec::with_capacity(terms);
    if terms > 0 {
        result.push(scale(a, 1, 20)?);
    }
    if terms > 1 {
        result.push(scale(b, 1, 28)?);
    }
    for n in 3..=terms {
        // The regular tail starts with c₁, so cᵢ cⱼ with i + j = n − 1 has degree n − 3.
        let sum =
            product_coefficient(&result, &result, n - 3, &ring).map_err(|error| match error {
                SeriesError::Scalar(cause) => AntError::Numeric(cause),
                SeriesError::Cancelled(reason) => AntError::Cancelled(reason),
                _ => AntError::Arithmetic("Weierstrass coefficient product"),
            })?;
        let k = 2 * i64::try_from(n).expect("bounded by binary precision or Laurent term count");
        result.push(scale(&sum, 6, (k + 3) * (k - 4))?);
    }
    Ok(result)
}

struct ComplexRing(BinaryPrecision);

impl RingContext<Complex> for ComplexRing {
    type Error = HighPrecisionError;

    fn zero(&self) -> Complex {
        Complex::zero(self.0)
    }
    fn one(&self) -> Complex {
        Complex::one(self.0)
    }
    fn try_is_zero(&self, x: &Complex) -> std::result::Result<bool, Self::Error> {
        Ok(x.is_zero())
    }
    fn add(&self, x: &Complex, y: &Complex) -> std::result::Result<Complex, Self::Error> {
        x.checked_add(y)
    }
    fn sub(&self, x: &Complex, y: &Complex) -> std::result::Result<Complex, Self::Error> {
        x.checked_sub(y)
    }
    fn mul(&self, x: &Complex, y: &Complex) -> std::result::Result<Complex, Self::Error> {
        x.checked_mul(y)
    }
}

fn discriminant_zero(g2: &Complex, g3: &Complex) -> bool {
    let (a, b) = (g2.real().to_rational(), g2.imaginary().to_rational());
    let (c, d) = (g3.real().to_rational(), g3.imaginary().to_rational());
    let three = BigInt::from(3);
    let twenty_seven = BigInt::from(27);
    let a2 = a.pow(2);
    let b2 = b.pow(2);
    let real = &a * (&a2 - &b2 * &three) - (c.pow(2) - d.pow(2)) * twenty_seven;
    let imaginary = b * (a2 * three - b2) - c * d * BigInt::from(54);
    real.is_zero() && imaginary.is_zero()
}

fn exact_parts(z: &Complex) -> [BigRational; 2] {
    [z.real().to_rational(), z.imaginary().to_rational()]
}

fn mul_parts([a, b]: &[BigRational; 2], [c, d]: &[BigRational; 2]) -> [BigRational; 2] {
    [a * c - b * d, a * d + b * c]
}

fn round_parts([a, b]: [BigRational; 2], precision: BinaryPrecision) -> Result<Complex> {
    Ok(Complex::new(
        Real::from_rational(&a, precision)?,
        Real::from_rational(&b, precision)?,
    )?)
}

fn with_precision(z: &Complex, precision: BinaryPrecision) -> Result<Complex> {
    Ok(Complex::new(
        z.real().with_precision(precision)?,
        z.imaginary().with_precision(precision)?,
    )?)
}

fn scale(z: &Complex, numerator: i64, denominator: i64) -> Result<Complex> {
    let precision = z.precision();
    let numerator = Real::from_integer(&numerator.into(), precision)?;
    let denominator = Real::from_integer(&denominator.into(), precision)?;
    Ok(Complex::new(
        z.real()
            .checked_mul(&numerator)?
            .checked_div(&denominator)?,
        z.imaginary()
            .checked_mul(&numerator)?
            .checked_div(&denominator)?,
    )?)
}

fn pow(z: &Complex, power: i64) -> Result<Complex> {
    Ok(z.checked_pow(&power.into())?)
}

fn exp(z: &Complex) -> Result<Complex> {
    let radius = z.real().exp()?;
    Ok(Complex::new(
        radius.checked_mul(&z.imaginary().cos()?)?,
        radius.checked_mul(&z.imaginary().sin()?)?,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::functions::jacobi::jacobi;

    #[test]
    fn lemniscatic_values_match_jacobi_and_laurent_coefficients() {
        let curve = WeierstrassFunctions::new(complex(4.0, 0.0), complex(0.0, 0.0)).unwrap();
        let coefficients = curve.wp_laurent(3).unwrap();
        close(&coefficients[0], 1.0 / 5.0);
        assert!(coefficients[1].is_zero());
        close(&coefficients[2], 1.0 / 75.0);
        for z in [0.125, 0.7, 1.1, 1.4, 2.2] {
            let (sn, _, _) = jacobi(std::f64::consts::SQRT_2 * z, 0.5).unwrap();
            close(
                curve.evaluate(&complex(z, 0.0)).unwrap().wp(),
                2.0 / (sn * sn) - 1.0,
            );
        }
        assert!(curve.sigma(&complex(0.0, 0.0)).unwrap().is_zero());
    }

    #[test]
    fn complex_values_satisfy_weierstrass_equation_and_derivatives() {
        let g2 = complex(2.0, 0.25);
        let g3 = complex(-1.0, 0.5);
        let curve = WeierstrassFunctions::new(g2.clone(), g3.clone()).unwrap();
        let z = complex(0.9, 0.4);
        let v = curve.evaluate(&z).unwrap();
        let identity = scale(&pow(v.wp(), 3).unwrap(), 4, 1)
            .unwrap()
            .checked_sub(&g2.checked_mul(v.wp()).unwrap())
            .unwrap()
            .checked_sub(&g3)
            .unwrap();
        close_complex(&pow(v.derivative(), 2).unwrap(), &identity, 1e-20);
        let h = complex(1e-6, 0.0);
        let above = curve.evaluate(&z.checked_add(&h).unwrap()).unwrap();
        let below = curve.evaluate(&z.checked_sub(&h).unwrap()).unwrap();
        let two_h = scale(&h, 2, 1).unwrap();
        let zeta_derivative = above
            .zeta()
            .checked_sub(below.zeta())
            .unwrap()
            .checked_div(&two_h)
            .unwrap();
        close_complex(&zeta_derivative, &scale(v.wp(), -1, 1).unwrap(), 1e-10);
        let sigma_derivative = above
            .sigma()
            .checked_sub(below.sigma())
            .unwrap()
            .checked_div(&two_h)
            .unwrap();
        close_complex(
            &sigma_derivative,
            &v.zeta().checked_mul(v.sigma()).unwrap(),
            1e-10,
        );
    }

    #[test]
    fn evaluates_very_small_nonzero_arguments_without_squaring_underflow() {
        let curve = WeierstrassFunctions::new(complex(4.0, 0.0), complex(0.0, 0.0)).unwrap();
        let z = complex(2.0_f64.powi(-80), 0.0);
        let values = curve.evaluate(&z).unwrap();
        assert_eq!(values.wp(), &complex(2.0_f64.powi(160), 0.0));
        assert_eq!(values.sigma(), &z);
    }

    #[test]
    fn rejects_singular_invariants_and_poles() {
        assert!(WeierstrassFunctions::new(complex(3.0, 0.0), complex(1.0, 0.0)).is_err());
        let curve = WeierstrassFunctions::new(complex(4.0, 0.0), complex(0.0, 0.0)).unwrap();
        assert!(curve.evaluate(&complex(0.0, 0.0)).is_err());
    }

    fn complex(a: f64, b: f64) -> Complex {
        let precision = BinaryPrecision::new(96).unwrap();
        Complex::new(
            Real::from_f64(a, precision).unwrap(),
            Real::from_f64(b, precision).unwrap(),
        )
        .unwrap()
    }

    fn close(z: &Complex, value: f64) {
        assert!(
            (z.real().to_f64().unwrap() - value).abs() < 3e-13,
            "{z} differs from {value}"
        );
        assert!(z.imaginary().is_zero());
    }

    fn close_complex(a: &Complex, b: &Complex, tolerance: f64) {
        let error = a.checked_sub(b).unwrap();
        assert!(
            error.real().to_f64().unwrap().abs() < tolerance,
            "real error: {error}"
        );
        assert!(
            error.imaginary().to_f64().unwrap().abs() < tolerance,
            "imaginary error: {error}"
        );
    }
}
