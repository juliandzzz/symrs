use std::collections::BTreeMap;

use num_bigint::BigUint;
use num_traits::pow;

/// The separate exponents `[occupied, virtual]` of a bivariate monomial.
pub type OrbitalPowers = [usize; 2];

/// A polynomial in the occupied and virtual dimensions with nonnegative integer coefficients.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct OrbitalPolynomial(BTreeMap<OrbitalPowers, usize>);

impl OrbitalPolynomial {
    /// Sparse coefficients keyed by the two orbital exponents.
    #[must_use]
    pub fn terms(&self) -> &BTreeMap<OrbitalPowers, usize> {
        &self.0
    }

    /// Evaluate exactly, including at a zero orbital dimension.
    #[must_use]
    pub fn evaluate(&self, n_occupied: usize, n_virtual: usize) -> BigUint {
        let occupied = BigUint::from(n_occupied);
        let virtuals = BigUint::from(n_virtual);
        self.0.iter().fold(BigUint::ZERO, |sum, (&[o, v], &count)| {
            sum + count * pow(occupied.clone(), o) * pow(virtuals.clone(), v)
        })
    }

    pub(super) fn monomial(power: OrbitalPowers, count: usize) -> Self {
        if count == 0 {
            Self::default()
        } else {
            Self(BTreeMap::from([(power, count)]))
        }
    }

    pub(super) fn add(mut self, other: &Self) -> Self {
        for (&power, &count) in &other.0 {
            *self.0.entry(power).or_default() += count;
        }
        self
    }

    pub(super) fn balanced_coefficients(&self) -> Vec<(usize, usize)> {
        let mut totals = BTreeMap::<_, usize>::new();
        for (&[o, v], &count) in &self.0 {
            *totals.entry(o + v).or_default() += count;
        }
        totals.into_iter().rev().collect()
    }

    pub(super) fn bounded_by(&self, other: &Self) -> bool {
        self.0
            .iter()
            .all(|(power, count)| other.0.get(power).is_some_and(|rhs| count <= rhs))
    }
}

pub(super) fn envelope_bounded_by(left: &[OrbitalPolynomial], right: &[OrbitalPolynomial]) -> bool {
    left.iter().all(|p| right.iter().any(|q| p.bounded_by(q)))
}

pub(super) fn insert_envelope(envelope: &mut Vec<OrbitalPolynomial>, point: OrbitalPolynomial) {
    if point.terms().is_empty() || envelope.iter().any(|p| point.bounded_by(p)) {
        return;
    }
    envelope.retain(|p| !p.bounded_by(&point));
    envelope.push(point);
}
