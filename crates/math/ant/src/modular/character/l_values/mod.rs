use std::f64::consts::TAU;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::ntheory::sieve_primes;

use super::DirichletCharacter;
use crate::modular::{
    ModularLimits, bernoulli_numbers, binomial_row,
    cyclotomic::{CyclotomicValue, check_root_order},
};
use crate::{AntError, Result};

impl DirichletCharacter {
    /// Evaluates L(1−k, χ) exactly for a positive integer k.
    ///
    /// Uses the generalized Bernoulli formula at the original modulus, so missing
    /// Euler factors of imprimitive characters are included.
    ///
    /// # Errors
    /// Returns an error for k = 0 or if the weight or cyclotomic order exceeds its limit.
    pub fn l_one_minus(&self, k: u32, limits: ModularLimits) -> Result<CyclotomicValue> {
        if k == 0 {
            return Err(AntError::InvalidInput("L(1-k, chi) requires positive k"));
        }
        limits.check_weight(k)?;
        let order = check_root_order(BigInt::from(self.root_order), limits)?;
        let modulus = BigInt::from(self.modulus());
        let coefficients = scaled_bernoulli_polynomial(k, &modulus)?;
        let mut buckets = vec![BigRational::zero(); order];
        for (residue, phase) in self.phases.iter().enumerate() {
            if let Some(phase) = phase {
                // Use residues 1 through m, rather than 0 through m−1, for m = 1.
                let a = BigInt::from(if residue == 0 {
                    self.modulus()
                } else {
                    residue
                });
                let value = coefficients
                    .iter()
                    .fold(BigRational::zero(), |value, c| value * &a + c);
                buckets[*phase as usize] += value;
            }
        }
        let denominator = -modulus * k;
        for value in &mut buckets {
            *value /= &denominator;
        }
        CyclotomicValue::reduce(order, buckets)
    }

    /// Approximates L(s, χ) at positive real s, returning (real, imaginary).
    ///
    /// Sums `periods` full periods, then uses a six-term Euler–Maclaurin tail.
    /// For nonprincipal characters the integrals cancel the pole at one before
    /// numerical evaluation; principal characters are evaluated for s > 1 only.
    /// The floating-point result is not a certified enclosure.
    ///
    /// # Errors
    /// Returns an error for an unsupported s, zero periods, excessive work,
    /// or a nonfinite computed value.
    pub fn l_numeric(&self, s: f64, periods: usize, limits: ModularLimits) -> Result<(f64, f64)> {
        let principal = self.root_order == 1;
        if !s.is_finite() || s <= 0.0 || (principal && s <= 1.0) {
            return Err(AntError::InvalidInput(
                "numeric L needs finite s > 0, or s > 1 for a principal character",
            ));
        }
        if periods == 0 {
            return Err(AntError::InvalidInput(
                "numeric L needs at least one full period",
            ));
        }
        let modulus = self.modulus();
        let cutoff = periods
            .checked_mul(modulus)
            .filter(|&n| n <= limits.max_l_terms)
            .ok_or(AntError::ResourceLimit("numeric L term count"))?;
        let mut real = 0.0;
        let mut imag = 0.0;
        for (a, phase) in (1..=modulus).zip(self.phases.iter().cycle().skip(1)) {
            if let Some(j) = phase {
                let mut value = (a..=cutoff)
                    .step_by(modulus)
                    .map(|n| (n as f64).powf(-s))
                    .sum::<f64>();
                value += progression_tail(s, periods as f64, modulus as f64, a as f64, principal);
                let (re, im) = root_of_unity(*j, self.root_order);
                real += value * re;
                imag += value * im;
            }
        }
        if !real.is_finite() || !imag.is_finite() {
            return Err(AntError::Arithmetic("nonfinite numeric L approximation"));
        }
        Ok((real, imag))
    }

    /// Evaluates the truncated Euler product of L(s, χ), returning (real, imaginary).
    ///
    /// Includes exactly the primes `p <= cutoff`; the factors at nonunits are one.
    /// This f64 approximation does not enclose the omitted tail. Prefer
    /// [`Self::l_numeric`] near s = 1, where convergence of the product is slow.
    ///
    /// # Errors
    /// Returns an error unless s is finite and greater than one and the prime
    /// cutoff is at least two and within the numerical work limit.
    pub fn l_euler_product(
        &self,
        s: f64,
        cutoff: usize,
        limits: ModularLimits,
    ) -> Result<(f64, f64)> {
        if !s.is_finite() || s <= 1.0 || cutoff < 2 {
            return Err(AntError::InvalidInput(
                "Euler product requires finite s > 1 and cutoff at least two",
            ));
        }
        if cutoff > limits.max_l_terms || std::alloc::Layout::array::<u64>(cutoff / 2 + 1).is_err()
        {
            return Err(AntError::ResourceLimit("Euler product prime cutoff"));
        }
        let mut real = 1.0;
        let mut imag = 0.0;
        for prime in sieve_primes(cutoff as u64) {
            if let Some(phase) = self.phases[(prime % self.modulus() as u64) as usize] {
                let (re, im) = root_of_unity(phase, self.root_order);
                let power = (prime as f64).powf(-s);
                let denominator_re = 1.0 - re * power;
                let denominator_im = -im * power;
                let norm = denominator_re * denominator_re + denominator_im * denominator_im;
                (real, imag) = (
                    (real * denominator_re + imag * denominator_im) / norm,
                    (imag * denominator_re - real * denominator_im) / norm,
                );
            }
        }
        Ok((real, imag))
    }
}

fn scaled_bernoulli_polynomial(k: u32, modulus: &BigInt) -> Result<Vec<BigRational>> {
    // The jth coefficient of mᵏ Bₖ(x/m) in descending degree order.
    let mut power = BigInt::one();
    let mut coefficients = bernoulli_numbers(k)?;
    for (coefficient, binomial) in coefficients.iter_mut().zip(binomial_row(u64::from(k))) {
        symrs_core::check_cancelled()?;
        *coefficient *= binomial * &power;
        power *= modulus;
    }
    Ok(coefficients)
}

fn progression_tail(s: f64, periods: f64, modulus: f64, a: f64, principal: bool) -> f64 {
    const COEFFICIENTS: [f64; 6] = [
        1.0 / 12.0,
        -1.0 / 720.0,
        1.0 / 30240.0,
        -1.0 / 1209600.0,
        1.0 / 47900160.0,
        -691.0 / 1307674368000.0,
    ];
    let x = periods + a / modulus;
    let f = (modulus * x).powf(-s);
    let base = (modulus * periods).powf(-s) * periods;
    let log_ratio = (a / modulus / periods).ln_1p();
    // Subtract a common integral for a nonprincipal character, using Σχ(a) = 0.
    let integral = if principal {
        (base / (s - 1.0)) * ((1.0 - s) * log_ratio).exp()
    } else if s == 1.0 {
        -base * log_ratio
    } else {
        base * (((1.0 - s) * log_ratio).exp_m1() / (s - 1.0))
    };
    let mut tail = integral + 0.5 * f;
    let mut derivative = f;
    let mut offset = 0.0;
    for coefficient in COEFFICIENTS {
        derivative *= (s + offset) / x;
        tail += coefficient * derivative;
        derivative *= (s + offset + 1.0) / x;
        offset += 2.0;
    }
    tail
}

fn root_of_unity(phase: u32, order: u32) -> (f64, f64) {
    match (4 * u64::from(phase), u64::from(order)) {
        (0, _) => (1.0, 0.0),
        (j, m) if j == m => (0.0, 1.0),
        (j, m) if j == 2 * m => (-1.0, 0.0),
        (j, m) if j == 3 * m => (0.0, -1.0),
        _ => {
            let (sin, cos) = (TAU * f64::from(phase) / f64::from(order)).sin_cos();
            (cos, sin)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l_values_preserve_euler_factors_and_complex_phases() {
        let limits = ModularLimits::default();
        let trivial = DirichletCharacter::principal(1, limits).unwrap();
        for (k, numerator, denominator) in [(1, -1, 2), (2, -1, 12), (4, 1, 120)] {
            let l = trivial.l_one_minus(k, limits).unwrap();
            assert_eq!(
                l.polynomial().coefficient(0),
                BigRational::new(numerator.into(), denominator.into())
            );
        }
        let imprimitive = DirichletCharacter::principal(6, limits).unwrap();
        let l = imprimitive.l_one_minus(2, limits).unwrap();
        assert_eq!(
            l.polynomial().coefficient(0),
            BigRational::new((-1).into(), 6.into())
        );
        let quartic =
            DirichletCharacter::from_phases(4, &[None, Some(0), Some(1), Some(3), Some(2)], limits)
                .unwrap();
        let value = quartic.l_one_minus(1, limits).unwrap();
        assert_eq!(value.root_order(), 4);
        assert_eq!(
            value.polynomial().coefficients(),
            [3, 1].map(|n| BigRational::new(n.into(), 5.into()))
        );
        assert!(
            quartic
                .l_one_minus(2, limits)
                .unwrap()
                .polynomial()
                .coefficients()
                .is_empty()
        );
    }

    #[test]
    fn numeric_l_handles_s_one_and_imprimitive_principal_values() {
        use std::f64::consts::{FRAC_PI_4, PI};
        let limits = ModularLimits::default();
        let beta =
            DirichletCharacter::from_phases(2, &[None, Some(0), None, Some(1)], limits).unwrap();
        for (s, expected) in [
            (1.0, FRAC_PI_4),
            (2.0, 0.915_965_594_177_219),
            (0.5, 0.667_691_457_189_609_2),
        ] {
            let (real, imaginary) = beta.l_numeric(s, 12, limits).unwrap();
            assert!((real - expected).abs() < 5e-14, "{s}: {real} != {expected}");
            assert_eq!(imaginary, 0.0);
        }
        let chi = DirichletCharacter::principal(6, limits).unwrap();
        let (real, imaginary) = chi.l_numeric(2.0, 12, limits).unwrap();
        assert!((real - PI.powi(2) / 9.0).abs() < 5e-14);
        assert_eq!(imaginary, 0.0);
        assert!(chi.l_numeric(1.0, 12, limits).is_err());
        assert!(matches!(
            chi.l_numeric(2.0, 12, limits.with_max_l_terms(71)),
            Err(AntError::ResourceLimit(_))
        ));
    }

    #[test]
    fn euler_product_matches_values_with_complex_and_imprimitive_characters() {
        let limits = ModularLimits::default();
        let quartic =
            DirichletCharacter::from_phases(4, &[None, Some(0), Some(1), Some(3), Some(2)], limits)
                .unwrap();
        let (real, imag) = quartic.l_euler_product(4.0, 1000, limits).unwrap();
        let (expected_re, expected_im) = quartic.l_numeric(4.0, 12, limits).unwrap();
        assert!((real - expected_re).abs() < 5e-10);
        assert!((imag - expected_im).abs() < 5e-10);
        let chi = DirichletCharacter::principal(6, limits).unwrap();
        assert_eq!(chi.l_euler_product(4.0, 3, limits), Ok((1.0, 0.0)));
        let (one_factor, imaginary) = chi.l_euler_product(4.0, 5, limits).unwrap();
        assert!((one_factor - 625.0 / 624.0).abs() < 1e-14);
        assert_eq!(imaginary, 0.0);
        assert!(chi.l_euler_product(1.0, 10, limits).is_err());
        assert!(matches!(
            chi.l_euler_product(4.0, 10, limits.with_max_l_terms(9)),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
