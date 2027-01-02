use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};
use symrs_algebra::ntheory::divisors;

use super::Gamma0;
use crate::modular::{ModularLimits, QExpansion};
use crate::{AntError, Result};

impl Gamma0 {
    /// Applies Tₙ to the q-expansion of a weight-k form with trivial character.
    ///
    /// At qᵐ the coefficient is Σ `d^(k−1) * a[m*n/d²]`, over d|gcd(m,n) coprime to the level.
    /// Consequently a prime dividing the level acts by Uₚ, and the constant term
    /// uses all divisors of n coprime to the level. This does not certify modularity
    /// of the input. The output precision is ⌊(input_precision−1)/n⌋+1.
    ///
    /// # Errors
    /// Returns an error for index zero or if the index, weight, or output precision
    /// exceeds its limit.
    pub fn hecke(
        &self,
        weight: u32,
        index: u64,
        form: &QExpansion,
        limits: ModularLimits,
    ) -> Result<QExpansion> {
        if index == 0 {
            return Err(AntError::InvalidInput("Hecke index must be positive"));
        }
        if index > limits.max_hecke_index {
            return Err(AntError::ResourceLimit("Hecke index"));
        }
        limits.check_weight(weight)?;
        let precision = ((form.precision() - 1) as u128 / u128::from(index)) as usize + 1;
        limits.check_precision(precision)?;
        let mut coefficients = vec![BigRational::zero(); precision];
        let input = form.coefficients();
        for divisor in divisors(&BigUint::from(index)) {
            let d = divisor.to_u64().expect("divisor fits its Hecke index");
            if self
                .level
                .prime_powers()
                .iter()
                .any(|&(p, _)| d.is_multiple_of(p))
            {
                continue;
            }
            let divisor = BigInt::from(divisor);
            let scalar = if weight == 0 {
                BigRational::new(BigInt::one(), divisor)
            } else {
                BigRational::from_integer(divisor.pow(weight - 1))
            };
            coefficients[0] += &scalar * &input[0];
            if u128::from(d) < precision as u128 {
                let stride = (index / d) as usize;
                for (out, a) in coefficients[d as usize..]
                    .iter_mut()
                    .step_by(d as usize)
                    .zip(input[stride..].iter().step_by(stride))
                {
                    *out += &scalar * a;
                }
            }
        }
        Ok(QExpansion::from_known_coefficients(coefficients))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_hecke_keeps_only_divisors_coprime_to_level() {
        let limits = ModularLimits::default();
        let form = QExpansion::from_coefficients((1..=37).map(rational).collect(), limits).unwrap();
        let level_two = Gamma0::new(2, limits).unwrap();
        let level_one = Gamma0::new(1, limits).unwrap();
        let at_level_two = level_two.hecke(4, 12, &form, limits).unwrap();
        let at_level_one = level_one.hecke(4, 12, &form, limits).unwrap();
        assert_eq!(at_level_two.coefficients(), [28, 13, 25, 172].map(rational));
        assert_eq!(
            at_level_one.coefficients(),
            [2044, 13, 81, 172].map(rational)
        );
        assert_eq!(level_one.hecke(4, 1, &form, limits).unwrap(), form);
        assert!(matches!(
            level_two.hecke(4, 0, &form, limits),
            Err(AntError::InvalidInput(_))
        ));
        assert!(matches!(
            level_two.hecke(4, 12, &form, limits.with_max_hecke_index(11)),
            Err(AntError::ResourceLimit(_))
        ));
    }

    fn rational(n: i32) -> BigRational {
        BigRational::from_integer(n.into())
    }
}
