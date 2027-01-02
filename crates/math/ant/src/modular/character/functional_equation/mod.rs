//! High-precision approximate functional equation with theta-function weights.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::high_precision::{
    BinaryPrecision, HighPrecisionComplex as Complex, HighPrecisionReal as Real,
};

use super::DirichletCharacter;
use crate::modular::{ModularLimits, bernoulli_numbers};
use crate::{AntError, Result};

impl DirichletCharacter {
    /// Evaluates `L(s, χ)` by the two theta sums in the approximate functional equation.
    ///
    /// Supports primitive, nonprincipal characters of modulus at most 128 and
    /// real `0 < s < 1` at 16–256 fractional bits. Returns a numerical approximation,
    /// not an enclosure. The output precision is that of `s`.
    pub fn l_primitive_functional_equation(
        &self,
        s: &Real,
        limits: ModularLimits,
    ) -> Result<Complex> {
        let output = s.precision();
        if !s.is_positive() || s.compare(&Real::one(output))? != Ordering::Less {
            return Err(AntError::InvalidInput(
                "Dirichlet functional equation requires real 0 < s < 1",
            ));
        }
        if !self.is_primitive() || self.root_order() == 1 {
            return Err(AntError::Unsupported(
                "Dirichlet functional equation requires a primitive nonprincipal character",
            ));
        }
        if self.modulus() > 128 || !(16..=256).contains(&output.bits()) {
            return Err(AntError::ResourceLimit(
                "Dirichlet functional equation modulus or binary precision",
            ));
        }
        let bits = output.bits() as usize;
        let working = BinaryPrecision::new(4 * output.bits() + 128)?;
        let s = s.with_precision(working)?;
        let odd = !self.is_even();
        let parity = integer(usize::from(odd), working)?;
        let two = integer(2, working)?;
        let h = s.checked_add(&parity)?.checked_div(&two)?;
        let reflected_h = Real::one(working)
            .checked_sub(&s)?
            .checked_add(&parity)?
            .checked_div(&two)?;
        let pi = Real::pi(working)?;
        let modulus = integer(self.modulus(), working)?;
        let rate = pi.checked_div(&modulus)?;
        let table = character_table(self.root_order, &self.phases, &pi)?;
        let root_number = root_number(&table, &pi, &modulus, odd)?;
        let (ln_gamma, reflected_ln_gamma) = log_gammas(&h, &reflected_h, &pi, bits)?;
        let sums = ThetaSums {
            table: &table,
            rate: &rate,
            odd,
            bits,
            gamma_arguments: [(&h, &ln_gamma), (&reflected_h, &reflected_ln_gamma)],
        };
        let (first, reflected) = sums.evaluate(limits.max_l_terms)?;
        let completed = first.checked_add(&root_number.checked_mul(&reflected)?)?;
        let scale = h.checked_mul(&rate.ln()?)?.checked_sub(&ln_gamma)?.exp()?;
        Ok(Complex::new(
            completed
                .real()
                .checked_mul(&scale)?
                .with_precision(output)?,
            completed
                .imaginary()
                .checked_mul(&scale)?
                .with_precision(output)?,
        )?)
    }
}

struct ThetaSums<'a> {
    table: &'a [Option<Complex>],
    rate: &'a Real,
    odd: bool,
    bits: usize,
    gamma_arguments: [(&'a Real, &'a Real); 2],
}

impl ThetaSums<'_> {
    fn evaluate(&self, max_terms: usize) -> Result<(Complex, Complex)> {
        let working = self.rate.precision();
        let cutoff = self.bits + 48;
        let cutoff_real = integer(cutoff, working)?;
        let tolerance = Real::from_rational(
            &BigRational::new(BigInt::one(), BigInt::one() << (self.bits + 40)),
            working,
        )?;
        let mut first = Complex::zero(working);
        let mut reflected = Complex::zero(working);
        for n in 1.. {
            let n_real = integer(n, working)?;
            let x = self.rate.checked_mul(&n_real.checked_mul(&n_real)?)?;
            if x.compare(&cutoff_real)? == Ordering::Greater {
                return Ok((first, reflected));
            }
            if n > max_terms {
                return Err(AntError::ResourceLimit(
                    "Dirichlet functional equation theta terms",
                ));
            }
            let Some(character) = &self.table[n % self.table.len()] else {
                continue;
            };
            let [a, b] = incomplete_gamma_weights(&x, self.gamma_arguments, cutoff, &tolerance)?;
            let (a, b) = if self.odd {
                (a.checked_mul(&n_real)?, b.checked_mul(&n_real)?)
            } else {
                (a, b)
            };
            first = first.checked_add(&scale_complex(character, &a)?)?;
            reflected = reflected.checked_add(&scale_complex(&conjugate(character)?, &b)?)?;
        }
        unreachable!("bounded theta cutoff is reached")
    }
}

fn character_table(order: u32, phases: &[Option<u32>], pi: &Real) -> Result<Vec<Option<Complex>>> {
    let precision = pi.precision();
    let tau = pi.checked_add(pi)?;
    let angle = tau.checked_div(&integer(order as usize, precision)?)?;
    phases
        .iter()
        .map(|phase| {
            phase
                .map(|phase| cis(&angle.checked_mul(&integer(phase as usize, precision)?)?))
                .transpose()
        })
        .collect()
}

fn root_number(table: &[Option<Complex>], pi: &Real, modulus: &Real, odd: bool) -> Result<Complex> {
    let precision = pi.precision();
    let angle = pi.checked_add(pi)?.checked_div(modulus)?;
    let mut gauss = Complex::zero(precision);
    for (r, character) in table.iter().enumerate() {
        if let Some(character) = character {
            let frequency = cis(&angle.checked_mul(&integer(r, precision)?)?)?;
            gauss = gauss.checked_add(&character.checked_mul(&frequency)?)?;
        }
    }
    let norm = modulus.sqrt()?;
    let re = gauss.real().checked_div(&norm)?;
    let im = gauss.imaginary().checked_div(&norm)?;
    Ok(if odd {
        Complex::new(im, re.negated())?
    } else {
        Complex::new(re, im)?
    })
}

fn log_gammas(h: &Real, reflected: &Real, pi: &Real, bits: usize) -> Result<(Real, Real)> {
    let precision = h.precision();
    let shift = bits / 2 + 12;
    let terms = bits / 4 + 8;
    let two = integer(2, precision)?;
    let half = Real::one(precision).checked_div(&two)?;
    let log_scale = pi.checked_mul(&two)?.ln()?.checked_mul(&half)?;
    let bernoulli = bernoulli_numbers((2 * terms) as u32)?;
    let coefficients: Vec<_> = (1..=terms)
        .map(|k| {
            let n = 2 * k;
            let c = &bernoulli[n] / BigInt::from(n * (n - 1));
            Real::from_rational(&c, precision)
        })
        .collect::<std::result::Result<_, _>>()?;
    let evaluate = |h: &Real| -> Result<Real> {
        let z = h.checked_add(&integer(shift, precision)?)?;
        let mut log = z
            .checked_sub(&half)?
            .checked_mul(&z.ln()?)?
            .checked_sub(&z)?
            .checked_add(&log_scale)?;
        let inv = Real::one(precision).checked_div(&z)?;
        let square = inv.checked_mul(&inv)?;
        let mut power = inv;
        for coefficient in &coefficients {
            log = log.checked_add(&coefficient.checked_mul(&power)?)?;
            power = power.checked_mul(&square)?;
        }
        for j in 0..shift {
            log = log.checked_sub(&h.checked_add(&integer(j, precision)?)?.ln()?)?;
        }
        Ok(log)
    };
    Ok((evaluate(h)?, evaluate(reflected)?))
}

fn incomplete_gamma_weights(
    x: &Real,
    arguments: [(&Real, &Real); 2],
    cutoff: usize,
    tolerance: &Real,
) -> Result<[Real; 2]> {
    let precision = x.precision();
    let [h, reflected] = arguments.map(|(h, _)| h);
    let mut lower = [Real::zero(precision), Real::zero(precision)];
    let mut term = Real::one(precision);
    let minus_x = x.negated();
    for j in 0..=6 * cutoff + 128 {
        let j_real = integer(j, precision)?;
        lower[0] = lower[0].checked_add(&term.checked_div(&h.checked_add(&j_real)?)?)?;
        lower[1] = lower[1].checked_add(&term.checked_div(&reflected.checked_add(&j_real)?)?)?;
        if j > cutoff && term.abs().compare(tolerance)? != Ordering::Greater {
            let log_x = x.ln()?;
            // x^(-h) Γ(h,x) = x^(-h) Γ(h) − ∑ (-x)^j / (j! (h+j)).
            let weight = |(h, log_gamma): (&Real, &Real), lower: &Real| -> Result<Real> {
                Ok(log_gamma
                    .checked_sub(&h.checked_mul(&log_x)?)?
                    .exp()?
                    .checked_sub(lower)?)
            };
            return Ok([
                weight(arguments[0], &lower[0])?,
                weight(arguments[1], &lower[1])?,
            ]);
        }
        term = term
            .checked_mul(&minus_x)?
            .checked_div(&integer(j + 1, precision)?)?;
    }
    Err(AntError::ResourceLimit(
        "Dirichlet functional equation incomplete gamma series",
    ))
}

fn cis(angle: &Real) -> Result<Complex> {
    Ok(Complex::new(angle.cos()?, angle.sin()?)?)
}

fn conjugate(value: &Complex) -> Result<Complex> {
    Ok(Complex::new(
        value.real().clone(),
        value.imaginary().negated(),
    )?)
}

fn scale_complex(value: &Complex, scale: &Real) -> Result<Complex> {
    Ok(Complex::new(
        value.real().checked_mul(scale)?,
        value.imaginary().checked_mul(scale)?,
    )?)
}

fn integer(n: usize, precision: BinaryPrecision) -> Result<Real> {
    Ok(Real::from_integer(&n.into(), precision)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::Signed;

    #[test]
    fn beta_at_one_half_matches_euler_transform_beyond_double_precision() {
        let limits = ModularLimits::default();
        let chi =
            DirichletCharacter::from_phases(2, &[None, Some(0), None, Some(1)], limits).unwrap();
        let precision = BinaryPrecision::new(96).unwrap();
        let s = Real::from_rational(&BigRational::new(1.into(), 2.into()), precision).unwrap();
        let value = chi.l_primitive_functional_equation(&s, limits).unwrap();
        // Independent Euler transform of the alternating beta series at s = 1/2.
        let reference = BigRational::new(
            "6676914571896091766586909293002484822515978297429370977497"
                .parse()
                .unwrap(),
            BigInt::from(10).pow(58),
        );
        let error = (value.real().to_rational() - reference).abs();
        let tolerance = BigRational::new(1.into(), BigInt::one() << 86);
        assert!(error < tolerance, "{value}");
        assert!(value.imaginary().to_rational().abs() < tolerance);
    }

    #[test]
    fn functional_equation_rejects_nonprimitive_characters_and_enforces_work_limit() {
        let limits = ModularLimits::default();
        let precision = BinaryPrecision::new(32).unwrap();
        let s = Real::from_f64(0.5, precision).unwrap();
        let principal = DirichletCharacter::principal(5, limits).unwrap();
        assert!(matches!(
            principal.l_primitive_functional_equation(&s, limits),
            Err(AntError::Unsupported(_))
        ));
        let chi =
            DirichletCharacter::from_phases(2, &[None, Some(0), None, Some(1)], limits).unwrap();
        assert!(matches!(
            chi.l_primitive_functional_equation(&s, limits.with_max_l_terms(1)),
            Err(AntError::ResourceLimit(_))
        ));
    }
}
