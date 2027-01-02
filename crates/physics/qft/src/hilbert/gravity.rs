//! SO(5) vacuum jets and their symmetric powers, graded by curvature count.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One, Zero};

use super::character::{Laurent, so5_character, so5_multiplicity};
use super::{HilbertError, HilbertSeries, OperatorClass};

/// Count connected SO(5) scalars of the on-shell Weyl tensor modulo IBP.
/// Each class has one field power, counting Weyl tensors of dimension two.
/// Includes the identity, the quadratic invariant and parity-odd operators.
///
/// # Errors
///
/// Rejects truncations above mass dimension 24 to bound the number of jet
/// convolutions, and propagates errors from Lie character generation.
pub fn vacuum_gravity_5d(max_dimension_twice: u16) -> Result<HilbertSeries, HilbertError> {
    const MAX_DIMENSION: u16 = 24;
    let max_dimension = max_dimension_twice / 2;
    if max_dimension > MAX_DIMENSION {
        return Err(HilbertError::GravityDimensionLimit {
            maximum: MAX_DIMENSION,
        });
    }
    let mut terms = vec![(0, OperatorClass::new(vec![0], 0), BigInt::one())];
    if max_dimension >= 4 {
        // IBP moves all derivatives of a bilinear onto one factor. The
        // resulting (2+d,2) jet pairs with (2,2) only at d=0. This also
        // avoids the spurious negative Euler term at C²D.
        let jets = (0..=max_dimension.saturating_sub(6))
            .map(|d| so5_character([2 + d, 2]))
            .collect::<Result<Vec<_>, _>>()?;
        let mut powers = SymmetricPowers {
            jets: &jets,
            weights: BTreeMap::new(),
        };
        for n in 2..=max_dimension / 2 {
            let max_derivatives = if n == 2 { 0 } else { max_dimension - 2 * n };
            for d in 0..=max_derivatives {
                let count = powers.ibp_coefficient(n, d);
                if !count.is_zero() {
                    terms.push((2 * (2 * n + d), OperatorClass::new(vec![n], d), count));
                }
            }
        }
    }
    Ok(HilbertSeries::from_terms(max_dimension_twice, terms))
}

struct SymmetricPowers<'a> {
    jets: &'a [Laurent<2>],
    weights: BTreeMap<(u16, u16, [i64; 2]), BigInt>,
}

impl SymmetricPowers<'_> {
    fn ibp_coefficient(&mut self, n: u16, d: u16) -> BigInt {
        // Exterior powers of translations in degrees 0,1,2 and their Hodge duals.
        let forms = [[0, 0], [1, 0], [1, 1], [1, 1], [1, 0], [0, 0]];
        let mut count = BigInt::ZERO;
        for degree in 0..=d.min(5) {
            let multiplicity = so5_multiplicity(forms[usize::from(degree)], |weight| {
                self.weight(n, d - degree, weight)
            });
            if degree % 2 == 0 {
                count += multiplicity;
            } else {
                count -= multiplicity;
            }
        }
        count
    }

    // Newton identity n Symⁿ(J) = Σᵣ ψᵣ(J) Symⁿ⁻ʳ(J). Compute only weights
    // requested by the Weyl projection, memoizing one per signed permutation orbit.
    fn weight(&mut self, n: u16, d: u16, [x, y]: [i64; 2]) -> BigInt {
        let [a, b] = [x.abs().max(y.abs()), x.abs().min(y.abs())];
        if a > i64::from(2 * n + d) {
            return BigInt::ZERO;
        }
        if n == 0 {
            return BigInt::from(d == 0 && a == 0);
        }
        if n == 1 {
            return self.jets[usize::from(d)].coefficient(&[a, b]);
        }
        let key = (n, d, [a, b]);
        if let Some(value) = self.weights.get(&key) {
            return value.clone();
        }
        let mut sum = BigInt::ZERO;
        for r in 1..=n {
            let scale = i64::from(r);
            for k in 0..=d / r {
                for (&[u, v], coefficient) in self.jets[usize::from(k)].terms() {
                    sum +=
                        coefficient * self.weight(n - r, d - r * k, [a - scale * u, b - scale * v]);
                }
            }
        }
        debug_assert!((&sum % n).is_zero());
        sum /= n;
        self.weights.insert(key, sum.clone());
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vacuum_gravity_separates_derivatives_and_parity_odd_invariants() {
        let series = vacuum_gravity_5d(22).expect("dimension eleven");
        let sectors: Vec<_> = series
            .terms()
            .map(|(twice, class, count)| {
                (
                    twice / 2,
                    class.field_powers()[0],
                    class.derivatives(),
                    count.clone(),
                )
            })
            .collect();
        assert_eq!(
            sectors,
            [
                (0, 0, 0, 1.into()),
                (4, 2, 0, 1.into()),
                (6, 3, 0, 1.into()),
                (8, 4, 0, 4.into()),
                (10, 4, 2, 7.into()),
                (10, 5, 0, 5.into()),
                (11, 5, 1, 5.into()),
            ]
        );
        assert_eq!(series.total_at_dimension_twice(20), Some(12.into()));
        assert_eq!(series.total_at_dimension_twice(24), None);
    }

    #[test]
    fn vacuum_gravity_respects_truncation_and_work_limit() {
        let series = vacuum_gravity_5d(7).expect("below the first quadratic invariant");
        assert_eq!(series.terms().count(), 1);
        assert_eq!(series.total_at_dimension_twice(8), None);
        assert!(matches!(
            vacuum_gravity_5d(u16::MAX),
            Err(HilbertError::GravityDimensionLimit { .. })
        ));
    }
}
