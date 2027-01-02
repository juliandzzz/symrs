//! Exact truncated cycle indices of combinatorial species.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::ntheory::factor::totient;
use symrs_algebra::series::TruncatedPowerSeries;
use thiserror::Error;

use super::{CombinatoricsError, Egf, OrdinaryGeneratingFunction, integer_partitions};

/// Maximum weighted degree retained in a species cycle index.
pub const MAX_SPECIES_ORDER: usize = 20;
const MAX_PRODUCT_UPDATES: usize = 500_000;
const MAX_COEFFICIENT_BITS: u64 = 4_096;

/// Primitive combinatorial species.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Species {
    /// No structures, including on the empty label set.
    Zero,
    /// One structure on the empty label set only.
    One,
    /// One structure on a singleton only.
    X,
    /// Sets (one structure on each label set).
    E,
    /// Nonempty sets.
    EPlus,
    /// Nonempty cyclic orders.
    Cyc,
    /// Linear orders, including the empty list.
    L,
    /// Sets of exactly `k` labels.
    Ek(usize),
}

/// Boundary and resource errors from truncated species operations.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum SpeciesError {
    /// The active cancellation scope interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The order exceeds the explicit cycle-index ceiling.
    #[error("cycle index order {requested} exceeds limit {MAX_SPECIES_ORDER}")]
    OrderLimitExceeded { requested: usize },
    /// Binary operations require matching truncation orders.
    #[error("cycle index orders differ: {left} and {right}")]
    PrecisionMismatch { left: usize, right: usize },
    /// The requested operation needs more coefficients than are available.
    #[error("cycle index order {available} cannot supply order {requested}")]
    InsufficientPrecision { requested: usize, available: usize },
    /// Composition requires the inner species to have no structures on zero labels.
    #[error("the inner species has an empty-label structure")]
    NonemptyInnerSpecies,
    /// Product or composition would exceed the per-operation term-product budget.
    #[error("cycle index operation exceeds {MAX_PRODUCT_UPDATES} term products")]
    ProductLimitExceeded,
    /// An exact intermediate coefficient exceeded the bit budget.
    #[error("cycle index coefficient exceeds {MAX_COEFFICIENT_BITS} bits")]
    CoefficientLimitExceeded,
    /// Exact partition enumeration or series construction failed.
    #[error(transparent)]
    Combinatorics(#[from] CombinatoricsError),
}

/// The cycle index of a species through a specified weighted degree.
///
/// A monomial is a nonincreasing list of cycle lengths, including fixed points.
/// The coefficient for type `lambda` is its number of fixed structures divided by
/// the permutation centralizer order `z_lambda`. The weight of `s_k` is `k`.
/// Binary constructions require matched truncation orders. Derivation lowers the
/// order by one; all other operations preserve it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpeciesCycleIndex {
    by_degree: Vec<CycleTerms>,
}

impl Species {
    /// Constructs the exact cycle index through weighted degree `order`.
    pub fn cycle_index(self, order: usize) -> Result<SpeciesCycleIndex, SpeciesError> {
        crate::check_cancelled()?;
        if order > MAX_SPECIES_ORDER {
            return Err(SpeciesError::OrderLimitExceeded { requested: order });
        }
        let mut index = SpeciesCycleIndex::empty(order);
        match self {
            Self::Zero => {}
            Self::One => {
                index.by_degree[0].insert(Vec::new(), BigRational::one());
            }
            Self::X => {
                if order >= 1 {
                    index.by_degree[1].insert(vec![1], BigRational::one());
                }
            }
            Self::E => index.fill_sets(0..=order)?,
            Self::EPlus => index.fill_sets(1..=order)?,
            Self::Ek(k) => {
                if k <= order {
                    index.fill_sets(k..=k)?;
                }
            }
            Self::Cyc => {
                for (n, terms) in index.by_degree.iter_mut().enumerate().skip(1) {
                    for d in (1..=n).filter(|d| n.is_multiple_of(*d)) {
                        let coefficient = BigRational::new(totient(&d.into()).into(), n.into());
                        terms.insert(vec![d; n / d], coefficient);
                    }
                }
            }
            Self::L => {
                for (n, terms) in index.by_degree.iter_mut().enumerate() {
                    terms.insert(vec![1; n], BigRational::one());
                }
            }
        }
        Ok(index)
    }
}

impl SpeciesCycleIndex {
    /// Returns the largest known weighted degree, even if its coefficients vanish.
    pub fn order(&self) -> usize {
        self.by_degree.len() - 1
    }

    /// Iterates over the nonzero terms, ordered by weight then cycle type.
    pub fn terms(&self) -> impl Iterator<Item = (usize, &[usize], &BigRational)> {
        self.by_degree
            .iter()
            .enumerate()
            .flat_map(|(degree, terms)| {
                terms
                    .iter()
                    .map(move |(cycles, coefficient)| (degree, cycles.as_slice(), coefficient))
            })
    }

    /// Retains only terms of weighted degree at most `order`.
    pub fn truncate(&self, order: usize) -> Result<Self, SpeciesError> {
        if order > self.order() {
            return Err(SpeciesError::InsufficientPrecision {
                requested: order,
                available: self.order(),
            });
        }
        Ok(Self {
            by_degree: self.by_degree[..=order].to_vec(),
        })
    }

    /// Disjoint sum of species: add their cycle indices.
    pub fn plus(&self, rhs: &Self) -> Result<Self, SpeciesError> {
        self.common_order(rhs)?;
        let mut result = self.clone();
        result.add_terms(rhs)?;
        Ok(result)
    }

    /// Product of structures on disjoint label sets: multiply their cycle indices.
    pub fn times(&self, rhs: &Self) -> Result<Self, SpeciesError> {
        self.common_order(rhs)?;
        let mut remaining = MAX_PRODUCT_UPDATES;
        self.multiply(rhs, &mut remaining)
    }

    /// Forms an outer structure on a partition of the labels into inner structures.
    ///
    /// Computes plethysm: each `s_k` in the outer index receives the inner index
    /// with all cycle lengths multiplied by `k`. The inner index must have zero
    /// constant term; the identically zero species is a valid inner species.
    pub fn compose(&self, inner: &Self) -> Result<Self, SpeciesError> {
        let order = self.common_order(inner)?;
        if !inner.by_degree[0].is_empty() {
            return Err(SpeciesError::NonemptyInnerSpecies);
        }
        let stretches: Vec<_> = (1..=order).map(|k| inner.stretch(k)).collect();
        let mut result = Self::empty(order);
        let mut remaining = MAX_PRODUCT_UPDATES;
        for (_, cycles, coefficient) in self.terms() {
            crate::check_cancelled()?;
            let mut image = Self::empty(order);
            image.by_degree[0].insert(Vec::new(), coefficient.clone());
            for &k in cycles {
                image = image.multiply(&stretches[k - 1], &mut remaining)?;
            }
            result.add_terms(&image)?;
        }
        Ok(result)
    }

    /// Cartesian product: pair two structures on the same label set.
    pub fn cartesian(&self, rhs: &Self) -> Result<Self, SpeciesError> {
        let order = self.common_order(rhs)?;
        let mut result = Self::empty(order);
        for (degree, cycles, coefficient) in self.terms() {
            crate::check_cancelled()?;
            if let Some(other) = rhs.by_degree[degree].get(cycles) {
                let product = coefficient * other * centralizer_order(cycles);
                add_term(&mut result.by_degree[degree], cycles.to_vec(), product)?;
            }
        }
        Ok(result)
    }

    /// Distinguishes one label already present; the cycle index is `s_1 dZ/ds_1`.
    pub fn point(&self) -> Result<Self, SpeciesError> {
        let mut result = Self::empty(self.order());
        for (degree, cycles, coefficient) in self.fixed_point_terms() {
            crate::check_cancelled()?;
            add_term(&mut result.by_degree[degree], cycles.to_vec(), coefficient)?;
        }
        Ok(result)
    }

    /// Adds one external distinguished label; the cycle index is `dZ/ds_1`.
    ///
    /// The result is known one degree less than the input. Order zero is insufficient.
    pub fn derivative(&self) -> Result<Self, SpeciesError> {
        let order = self
            .order()
            .checked_sub(1)
            .ok_or(SpeciesError::InsufficientPrecision {
                requested: 1,
                available: 0,
            })?;
        let mut result = Self::empty(order);
        for (degree, cycles, coefficient) in self.fixed_point_terms() {
            crate::check_cancelled()?;
            add_term(
                &mut result.by_degree[degree - 1],
                cycles[..cycles.len() - 1].to_vec(),
                coefficient,
            )?;
        }
        Ok(result)
    }

    /// Unlabeled series, obtained by substituting `s_k = x^k` for every `k`.
    pub fn ogf(&self) -> Result<OrdinaryGeneratingFunction, SpeciesError> {
        let coefficients = self
            .by_degree
            .iter()
            .map(|terms| terms.values().sum())
            .collect();
        Ok(OrdinaryGeneratingFunction::from_coefficients(coefficients)?)
    }

    /// Labeled series, obtained by setting `s_1 = x` and the other `s_k = 0`.
    /// Values stored in the returned [`Egf`] are the labeled counts, i.e. `n! [x^n]`.
    pub fn egf(&self) -> Result<Egf, SpeciesError> {
        let coefficients = self
            .by_degree
            .iter()
            .enumerate()
            .map(|(degree, terms)| {
                terms
                    .get(vec![1; degree].as_slice())
                    .cloned()
                    .unwrap_or_else(BigRational::zero)
            })
            .collect();
        Ok(Egf::from_taylor(TruncatedPowerSeries::new(coefficients))?)
    }

    fn empty(order: usize) -> Self {
        Self {
            by_degree: vec![BTreeMap::new(); order + 1],
        }
    }

    fn fill_sets(&mut self, sizes: std::ops::RangeInclusive<usize>) -> Result<(), SpeciesError> {
        for size in sizes {
            let terms = integer_partitions(size)?.into_iter().map(|cycles| {
                let coefficient = BigRational::new(BigInt::one(), centralizer_order(&cycles));
                (cycles, coefficient)
            });
            self.by_degree[size].extend(terms);
        }
        Ok(())
    }

    fn common_order(&self, rhs: &Self) -> Result<usize, SpeciesError> {
        let (left, right) = (self.order(), rhs.order());
        if left != right {
            return Err(SpeciesError::PrecisionMismatch { left, right });
        }
        Ok(left)
    }

    fn add_terms(&mut self, other: &Self) -> Result<(), SpeciesError> {
        for (degree, cycles, coefficient) in other.terms() {
            crate::check_cancelled()?;
            add_term(
                &mut self.by_degree[degree],
                cycles.to_vec(),
                coefficient.clone(),
            )?;
        }
        Ok(())
    }

    fn multiply(&self, rhs: &Self, remaining: &mut usize) -> Result<Self, SpeciesError> {
        let order = self.order();
        let mut result = Self::empty(order);
        for (l, left) in self
            .by_degree
            .iter()
            .enumerate()
            .filter(|(_, row)| !row.is_empty())
        {
            for (r, right) in rhs.by_degree[..=order - l].iter().enumerate() {
                *remaining = left
                    .len()
                    .checked_mul(right.len())
                    .and_then(|work| remaining.checked_sub(work))
                    .ok_or(SpeciesError::ProductLimitExceeded)?;
                for (a, c) in left {
                    crate::check_cancelled()?;
                    for (b, d) in right {
                        let mut cycles = a.clone();
                        cycles.extend_from_slice(b);
                        cycles.sort_unstable_by(|a, b| b.cmp(a));
                        add_term(&mut result.by_degree[l + r], cycles, c * d)?;
                    }
                }
            }
        }
        Ok(result)
    }

    fn stretch(&self, factor: usize) -> Self {
        let order = self.order();
        let mut result = Self::empty(order);
        for (degree, terms) in self.by_degree[..=order / factor].iter().enumerate() {
            result.by_degree[degree * factor] = terms
                .iter()
                .map(|(cycles, c)| (cycles.iter().map(|k| k * factor).collect(), c.clone()))
                .collect();
        }
        result
    }

    fn fixed_point_terms(&self) -> impl Iterator<Item = (usize, &[usize], BigRational)> {
        self.terms().filter_map(|(degree, cycles, coefficient)| {
            let fixed = cycles.iter().rev().take_while(|&&k| k == 1).count();
            (fixed > 0).then(|| (degree, cycles, coefficient * BigInt::from(fixed)))
        })
    }
}

type CycleTerms = BTreeMap<Vec<usize>, BigRational>;

fn add_term(
    terms: &mut CycleTerms,
    cycles: Vec<usize>,
    value: BigRational,
) -> Result<(), SpeciesError> {
    let coefficient = terms.entry(cycles).or_default();
    *coefficient += value;
    if coefficient.numer().bits().max(coefficient.denom().bits()) > MAX_COEFFICIENT_BITS {
        return Err(SpeciesError::CoefficientLimitExceeded);
    }
    Ok(())
}

fn centralizer_order(cycles: &[usize]) -> BigInt {
    cycles
        .chunk_by(|a, b| a == b)
        .flat_map(|equal_lengths| {
            (1..=equal_lengths.len()).map(|i| BigInt::from(equal_lengths[0] * i))
        })
        .product()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_are_sets_of_cycles() {
        let permutations = Species::E
            .cycle_index(7)
            .unwrap()
            .compose(&Species::Cyc.cycle_index(7).unwrap())
            .unwrap();
        let labeled = permutations.egf().unwrap();
        let unlabeled = permutations.ogf().unwrap();
        assert_eq!(
            labeled.coefficients(),
            rational_counts([1, 1, 2, 6, 24, 120, 720, 5040])
        );
        assert_eq!(
            unlabeled.coefficients(),
            rational_counts([1, 1, 2, 3, 5, 7, 11, 15])
        );
    }

    #[test]
    fn bell_and_fubini_from_distinct_outer_species() {
        let blocks = Species::EPlus.cycle_index(7).unwrap();
        let unordered = Species::E.cycle_index(7).unwrap().compose(&blocks).unwrap();
        let ordered = Species::L.cycle_index(7).unwrap().compose(&blocks).unwrap();
        assert_eq!(
            unordered.egf().unwrap().coefficients(),
            rational_counts([1, 1, 2, 5, 15, 52, 203, 877])
        );
        assert_eq!(
            ordered.egf().unwrap().coefficients(),
            rational_counts([1, 1, 3, 13, 75, 541, 4683, 47293])
        );
        assert_eq!(
            ordered.ogf().unwrap().coefficients(),
            rational_counts([1, 1, 2, 4, 8, 16, 32, 64])
        );
    }

    #[test]
    fn cartesian_points_derivatives_and_truncation() {
        let sets = Species::E.cycle_index(4).unwrap();
        let pairs = Species::Ek(2).cycle_index(4).unwrap();
        let atom = Species::X.cycle_index(4).unwrap();
        let cycles = Species::Cyc.cycle_index(4).unwrap();
        let lists = Species::L.cycle_index(4).unwrap();
        assert_eq!(pairs.cartesian(&sets).unwrap(), pairs);
        assert_eq!(
            lists
                .cartesian(&lists)
                .unwrap()
                .egf()
                .unwrap()
                .coefficients(),
            rational_counts([1, 1, 4, 36, 576])
        );
        assert_eq!(sets.derivative().unwrap(), sets.truncate(3).unwrap());
        assert_eq!(cycles.derivative().unwrap(), lists.truncate(3).unwrap());
        assert_eq!(cycles.point().unwrap(), atom.times(&lists).unwrap());
        assert_eq!(
            pairs.egf().unwrap().coefficients(),
            rational_counts([0, 0, 1, 0, 0])
        );
        assert!(matches!(
            lists.plus(&sets.truncate(3).unwrap()),
            Err(SpeciesError::PrecisionMismatch { .. })
        ));
        assert_eq!(
            Species::Ek(usize::MAX).cycle_index(4).unwrap(),
            Species::Zero.cycle_index(4).unwrap()
        );
    }

    #[test]
    fn composition_rejects_empty_label_structures_not_the_zero_species() {
        let sets = Species::E.cycle_index(3).unwrap();
        let one = Species::One.cycle_index(3).unwrap();
        let zero = Species::Zero.cycle_index(3).unwrap();
        assert_eq!(sets.compose(&one), Err(SpeciesError::NonemptyInnerSpecies));
        assert_eq!(sets.compose(&zero).unwrap(), one);
        assert_eq!(
            Species::EPlus.cycle_index(3).unwrap().plus(&one).unwrap(),
            sets
        );
        assert_eq!(Species::Ek(0).cycle_index(3).unwrap(), one);
        assert!(matches!(
            Species::One.cycle_index(0).unwrap().derivative(),
            Err(SpeciesError::InsufficientPrecision { .. })
        ));
        assert!(matches!(
            Species::E.cycle_index(MAX_SPECIES_ORDER + 1),
            Err(SpeciesError::OrderLimitExceeded { .. })
        ));
    }

    #[test]
    fn exact_cycle_index_arithmetic_checks_both_resource_budgets() {
        let sets = Species::E.cycle_index(1).unwrap();
        assert_eq!(
            sets.multiply(&sets, &mut 1),
            Err(SpeciesError::ProductLimitExceeded)
        );

        let one = Species::One.cycle_index(0).unwrap();
        let mut power = one.plus(&one).unwrap();
        for _ in 0..11 {
            power = power.times(&power).unwrap();
        }
        assert_eq!(
            power.times(&power),
            Err(SpeciesError::CoefficientLimitExceeded)
        );
    }

    fn rational_counts<const N: usize>(counts: [i64; N]) -> [BigRational; N] {
        counts.map(|count| BigRational::from_integer(count.into()))
    }
}
