//! Murnaghan–Nakayama evaluation on arbitrary-width beta numbers.

use super::{SpechtError, YoungShape, validate_cycle_type};
use num_bigint::BigInt;
use num_traits::{One, Zero};
use std::collections::HashMap;

/// Workspace for exact irreducible symmetric-group characters. Equal diagrams
/// at each depth share one coefficient, including cancellation of opposite signs.
#[derive(Debug, Default)]
pub struct SymmetricCharacters {
    layer: HashMap<Vec<usize>, BigInt>,
    next: HashMap<Vec<usize>, BigInt>,
}

impl SymmetricCharacters {
    /// Evaluates χ^shape at any ordering of the cycle lengths.
    pub fn value(&mut self, shape: &[usize], cycles: &[usize]) -> Result<BigInt, SpechtError> {
        self.value_with(shape, cycles, crate::check_cancelled)
    }

    /// As [`Self::value`], with caller-provided interruption checks for each diagram.
    pub fn value_with(
        &mut self,
        shape: &[usize],
        cycles: &[usize],
        mut check: impl FnMut() -> Result<(), crate::Cancelled>,
    ) -> Result<BigInt, SpechtError> {
        let degree = YoungShape::new(shape)?.degree();
        validate_cycle_type(cycles, degree)?;
        self.layer.clear();
        self.next.clear();
        // Increasing beta numbers. Each part plus its offset is bounded by the degree.
        let beads = shape
            .iter()
            .rev()
            .enumerate()
            .map(|(i, part)| part + i)
            .collect();
        self.layer.insert(beads, BigInt::one());
        for &length in cycles {
            for (beads, coefficient) in self.layer.drain() {
                check()?;
                if coefficient.is_zero() {
                    continue;
                }
                for (i, &start) in beads.iter().enumerate() {
                    let Some(end) = start.checked_sub(length) else {
                        continue;
                    };
                    let Err(j) = beads[..i].binary_search(&end) else {
                        continue;
                    };
                    // Moving a bead down k empty-or-crossed positions removes a
                    // k-rim hook. The crossed beads give its leg length.
                    let mut moved = beads.clone();
                    moved.copy_within(j..i, j + 1);
                    moved[j] = end;
                    let total = self.next.entry(moved).or_default();
                    if (i - j).is_multiple_of(2) {
                        *total += &coefficient;
                    } else {
                        *total -= &coefficient;
                    }
                }
            }
            std::mem::swap(&mut self.layer, &mut self.next);
            if self.layer.is_empty() {
                return Ok(BigInt::zero());
            }
        }
        // The only degree-zero diagram has all beads packed at the origin.
        Ok(self.layer.drain().map(|(_, value)| value).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{combinatorics::partition_shapes, group_theory::SpechtModule};

    #[test]
    fn rim_hooks_match_independent_seminormal_traces() {
        let mut characters = SymmetricCharacters::default();
        for degree in 0..=6 {
            for shape in partition_shapes(degree) {
                let module = SpechtModule::new(&shape).unwrap();
                for cycles in partition_shapes(degree) {
                    assert_eq!(
                        characters.value(&shape, &cycles),
                        module.character_of_cycle_type(&cycles)
                    );
                }
            }
        }
    }

    #[test]
    fn bead_positions_are_not_machine_word_bits() {
        let mut characters = SymmetricCharacters::default();
        assert_eq!(characters.value(&[128, 1], &[129]).unwrap(), (-1).into());
        assert_eq!(characters.value(&[128, 1], &[1, 128]).unwrap(), 0.into());
        assert!(matches!(
            characters.value(&[1], &[2]),
            Err(SpechtError::CycleTypeMismatch { .. })
        ));
        assert!(matches!(
            characters.value(&[1], &[0, 1]),
            Err(SpechtError::ZeroCycleLength { .. })
        ));
    }
}
