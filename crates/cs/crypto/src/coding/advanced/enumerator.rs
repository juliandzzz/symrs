//! Exact homogeneous Hamming weight enumerators and MacWilliams transforms.

use num_bigint::{BigInt, BigUint};
use num_traits::{One, Zero};

use super::AdvancedCodeError;
use crate::coding::LinearCode;

/// Coefficient i multiplies `x^(n-i) y^i`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightEnumerator {
    alphabet_size: u64,
    counts: Vec<BigUint>,
}

impl WeightEnumerator {
    pub fn from_code(code: &LinearCode, max_codewords: u64) -> Result<Self, AdvancedCodeError> {
        let alphabet_size = code.field().characteristic();
        let size = alphabet_size
            .checked_pow(code.dimension() as u32)
            .filter(|&size| size <= max_codewords)
            .ok_or(AdvancedCodeError::Budget)?;
        let mut counts = vec![BigUint::zero(); code.length() + 1];
        let mut message = vec![0; code.dimension()];
        for mut index in 0..size {
            for symbol in &mut message {
                *symbol = index % alphabet_size;
                index /= alphabet_size;
            }
            let word = code.encode(&message)?;
            counts[word.iter().filter(|&&value| value != 0).count()] += 1_u8;
        }
        Ok(Self {
            alphabet_size,
            counts,
        })
    }

    pub fn coefficients(&self) -> &[BigUint] {
        &self.counts
    }

    /// Computes `W(x+(q-1)y, x-y)/|C|` using the Krawtchouk recurrence.
    pub fn macwilliams_dual(&self) -> Self {
        let n = self.counts.len() - 1;
        let q = BigInt::from(self.alphabet_size);
        let q_minus_one = &q - 1_u8;
        let q_minus_two = &q - 2_u8;
        let mut dual = vec![BigInt::zero(); n + 1];
        let size: BigInt = BigInt::from(self.counts.iter().sum::<BigUint>());
        for (i, coefficient) in self.counts.iter().enumerate().filter(|(_, c)| !c.is_zero()) {
            let coefficient = BigInt::from(coefficient.clone());
            let b = &q_minus_one * n - &q * i;
            let mut last = BigInt::zero();
            let mut current = BigInt::one();
            for (j, weight) in dual.iter_mut().enumerate() {
                *weight += &coefficient * &current;
                let next = ((&b - &q_minus_two * j) * &current
                    - &q_minus_one * (n - j + 1) * &last)
                    / (j + 1);
                last = std::mem::replace(&mut current, next);
            }
        }
        let counts = dual
            .into_iter()
            .map(|count| {
                debug_assert!((&count % &size).is_zero());
                (count / &size)
                    .to_biguint()
                    .expect("a dual weight count is nonnegative")
            })
            .collect();
        Self {
            alphabet_size: self.alphabet_size,
            counts,
        }
    }

    pub fn verifies_duality(&self, dual: &Self) -> bool {
        self.macwilliams_dual() == *dual
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_algebra::modular::finite_field::PrimeField;

    #[test]
    fn ternary_repetition_and_single_parity_check_are_macwilliams_duals() {
        let code =
            LinearCode::from_generator(PrimeField::new(3).unwrap(), 3, &[vec![1, 1, 1]]).unwrap();
        let w = WeightEnumerator::from_code(&code, 9).unwrap();
        let dual = WeightEnumerator::from_code(&code.dual().unwrap(), 9).unwrap();
        assert_eq!(w.coefficients(), &[1_u32, 0, 0, 2].map(BigUint::from));
        assert_eq!(dual.coefficients(), &[1_u32, 0, 6, 2].map(BigUint::from));
        assert!(w.verifies_duality(&dual));
        assert!(dual.verifies_duality(&w));
        assert!(!w.verifies_duality(&w));
    }
}
