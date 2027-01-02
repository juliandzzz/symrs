//! Convergent multiple zeta values and exact reduction in the ascending convention.
//!
//! The indices of `ζ(k₁, …, kᵣ)` correspond to `0 < n₁ < … < nᵣ`, with
//! `kᵣ ≥ 2`. The empty index is the unit. Shuffle words are built by writing a
//! `1` followed by `kᵢ − 1` zeroes for each index in order.

use std::collections::{BTreeMap, btree_map::Entry};
use std::convert::Infallible;
use std::sync::Mutex;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::linear::CanonicalField;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use thiserror::Error;

pub mod motivic;

/// An admissible multiple zeta value in ascending summation order.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Mzv {
    indices: Vec<u32>,
    weight: u32,
}

/// A finite integer linear combination of admissible multiple zeta values.
pub type MzvExpansion = BTreeMap<Mzv, BigInt>;

/// Generators in the chosen rational MZV coordinates.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MzvGenerator {
    Z2,
    Z3,
    Z5,
    Z7,
    Z9,
    /// Ascending `ζ(3,5)`, with `5` the exponent of the larger summation index.
    Z35,
    /// Ascending `ζ(3,7)`, with `7` the exponent of the larger summation index.
    Z37,
}

/// A commutative monomial in the chosen MZV generators.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MzvMonomial([u32; MzvGenerator::ALL.len()]);

/// A sparse rational polynomial in the MZV generators.
///
/// Products are formal outside the supported reduction range; no independence
/// of arbitrary monomials as real periods is assumed.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MzvPolynomial(BTreeMap<MzvMonomial, BigRational>);

/// Errors in MZV construction and reduction.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum MzvError {
    #[error(transparent)]
    Elimination(#[from] FieldError<Infallible>),
    #[error("MZV indices must be positive")]
    ZeroIndex,
    #[error("a nonempty ascending MZV must end in an index of at least two")]
    Divergent,
    #[error("MZV weight exceeds u32")]
    WeightOverflow,
    #[error("cannot reduce an MZV of weight {weight} and depth {depth}")]
    UnsupportedReduction { weight: u32, depth: usize },
    #[error("expected an even zeta weight of at least two, got {0}")]
    InvalidEvenWeight(u32),
}

impl Mzv {
    /// Constructs an admissible index, or the unit when the index is empty.
    ///
    /// # Errors
    /// Rejects zero indices, a trailing one, and weights exceeding `u32`.
    pub fn new(indices: impl Into<Vec<u32>>) -> Result<Self, MzvError> {
        let indices = indices.into();
        let weight = indices.iter().try_fold(0_u32, |sum, &index| {
            if index == 0 {
                return Err(MzvError::ZeroIndex);
            }
            sum.checked_add(index).ok_or(MzvError::WeightOverflow)
        })?;
        if indices.last() == Some(&1) {
            return Err(MzvError::Divergent);
        }
        Ok(Self { indices, weight })
    }

    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    pub fn weight(&self) -> u32 {
        self.weight
    }

    /// Expands the product by shuffling iterated-integral words.
    ///
    /// # Errors
    /// Returns [`MzvError::WeightOverflow`] if the combined weight exceeds `u32`.
    pub fn shuffle(&self, rhs: &Self) -> Result<MzvExpansion, MzvError> {
        self.expand(rhs, shuffle)
    }

    /// Expands the product by merging ascending summation indices.
    ///
    /// # Errors
    /// Returns [`MzvError::WeightOverflow`] if the combined weight exceeds `u32`.
    pub fn stuffle(&self, rhs: &Self) -> Result<MzvExpansion, MzvError> {
        self.expand(rhs, stuffle)
    }

    /// Returns the convergent relation `shuffle(self, rhs) − stuffle(self, rhs)`.
    ///
    /// # Errors
    /// Returns [`MzvError::WeightOverflow`] if the combined weight exceeds `u32`.
    pub fn double_shuffle(&self, rhs: &Self) -> Result<MzvExpansion, MzvError> {
        self.expand(rhs, double_shuffle)
    }

    fn expand(
        &self,
        rhs: &Self,
        product: fn(&[u32], &[u32]) -> WordExpansion<u32>,
    ) -> Result<MzvExpansion, MzvError> {
        let weight = self
            .weight
            .checked_add(rhs.weight)
            .ok_or(MzvError::WeightOverflow)?;
        Ok(product(&self.indices, &rhs.indices)
            .into_iter()
            .map(|(indices, count)| (Self { indices, weight }, count))
            .collect())
    }

    /// Reduces the value to fixed rational polynomial coordinates.
    ///
    /// All depths are supported through weight eight, depth two at weights nine
    /// and ten, the strictly repeated `ζ(2, …, 2)` family through weight ten,
    /// depth one at odd weights through nine, and depth one at any positive even
    /// weight. The empty index reduces to `1`.
    ///
    /// # Errors
    /// Returns [`MzvError::UnsupportedReduction`] outside this range or
    /// [`MzvError::Elimination`] if table construction is interrupted.
    pub fn reduce(&self) -> Result<MzvPolynomial, MzvError> {
        match self.indices() {
            [] => Ok(MzvPolynomial::one()),
            &[weight] if weight.is_multiple_of(2) => MzvPolynomial::even_zeta(weight),
            &[weight] if let Some(generator) = odd_zeta(weight) => {
                Ok(MzvPolynomial::generator(generator))
            }
            indices if self.weight() <= MAX_DOUBLE && indices.iter().all(|&index| index == 2) => {
                Ok(repeated_two(indices.len()))
            }
            indices
                if self.weight() <= MAX_ALL_DEPTHS
                    || (self.weight() <= MAX_DOUBLE && indices.len() == 2) =>
            {
                let mut table = REDUCTIONS.lock().expect("MZV reduction table");
                let reductions = match table.as_ref() {
                    Some(reductions) => reductions,
                    None => table.insert(build_table()?),
                };
                Ok(reductions[indices].clone())
            }
            indices => Err(MzvError::UnsupportedReduction {
                weight: self.weight(),
                depth: indices.len(),
            }),
        }
    }
}

impl MzvGenerator {
    const ALL: [Self; 7] = [
        Self::Z2,
        Self::Z3,
        Self::Z5,
        Self::Z7,
        Self::Z9,
        Self::Z35,
        Self::Z37,
    ];

    pub const fn weight(self) -> u32 {
        match self {
            Self::Z2 => 2,
            Self::Z3 => 3,
            Self::Z5 => 5,
            Self::Z7 => 7,
            Self::Z9 => 9,
            Self::Z35 => 8,
            Self::Z37 => 10,
        }
    }
}

impl MzvMonomial {
    /// Forms the monomial represented by a sequence of factors.
    ///
    /// # Panics
    /// Panics if one generator occurs more than `u32::MAX` times.
    #[must_use]
    pub fn from_factors(factors: impl IntoIterator<Item = MzvGenerator>) -> Self {
        let mut monomial = Self::default();
        for factor in factors {
            let exponent = &mut monomial.0[factor as usize];
            *exponent = exponent.checked_add(1).expect("MZV exponent exceeds u32");
        }
        monomial
    }

    pub const fn exponent(&self, generator: MzvGenerator) -> u32 {
        self.0[generator as usize]
    }

    /// Returns the generators with positive exponent, in generator order.
    pub fn powers(&self) -> impl Iterator<Item = (MzvGenerator, u32)> + '_ {
        MzvGenerator::ALL
            .into_iter()
            .zip(self.0)
            .filter(|&(_, exponent)| exponent != 0)
    }

    pub fn weight(&self) -> u64 {
        self.powers()
            .map(|(generator, exponent)| u64::from(generator.weight()) * u64::from(exponent))
            .sum()
    }

    fn times(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| {
            self.0[i]
                .checked_add(rhs.0[i])
                .expect("MZV exponent exceeds u32")
        }))
    }
}

impl MzvPolynomial {
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn one() -> Self {
        Self(BTreeMap::from([(
            MzvMonomial::default(),
            BigRational::one(),
        )]))
    }

    #[must_use]
    pub fn generator(generator: MzvGenerator) -> Self {
        Self(BTreeMap::from([(
            MzvMonomial::from_factors([generator]),
            BigRational::one(),
        )]))
    }

    pub fn terms(&self) -> &BTreeMap<MzvMonomial, BigRational> {
        &self.0
    }

    /// Adds a term, combining coefficients and removing zeros.
    pub fn add_term(&mut self, monomial: MzvMonomial, coefficient: BigRational) {
        if coefficient.is_zero() {
            return;
        }
        match self.0.entry(monomial) {
            Entry::Vacant(entry) => {
                entry.insert(coefficient);
            }
            Entry::Occupied(mut entry) => {
                *entry.get_mut() += coefficient;
                if entry.get().is_zero() {
                    entry.remove();
                }
            }
        }
    }

    /// Computes the formal polynomial product.
    ///
    /// # Panics
    /// Panics if a resulting exponent exceeds `u32::MAX`.
    #[must_use]
    pub fn times(&self, rhs: &Self) -> Self {
        let mut product = Self::zero();
        for (&left, lcoeff) in &self.0 {
            for (&right, rcoeff) in &rhs.0 {
                product.add_term(left.times(right), lcoeff * rcoeff);
            }
        }
        product
    }

    #[must_use]
    pub fn scaled(&self, factor: &BigRational) -> Self {
        let mut result = Self::zero();
        result.add_scaled(self, factor);
        result
    }

    /// Computes `ζ(2k)` as a rational multiple of `ζ(2)^k` via Bernoulli numbers.
    ///
    /// # Errors
    /// Returns [`MzvError::InvalidEvenWeight`] for weights below two or odd weights.
    pub fn even_zeta(weight: u32) -> Result<Self, MzvError> {
        if weight < 2 || !weight.is_multiple_of(2) {
            return Err(MzvError::InvalidEvenWeight(weight));
        }
        Ok(Self::positive_even_zeta(weight))
    }

    fn add_scaled(&mut self, rhs: &Self, factor: &BigRational) {
        if !factor.is_zero() {
            for (&monomial, coefficient) in &rhs.0 {
                self.add_term(monomial, coefficient * factor);
            }
        }
    }

    fn positive_even_zeta(weight: u32) -> Self {
        let k = weight / 2;
        // Euler: ζ(2k)/ζ(2)^k = (−1)^(k+1) B_(2k) 24^k / (2 (2k)!).
        let scale = BigInt::from(24).pow(k);
        let scale = if k.is_multiple_of(2) { -scale } else { scale };
        let factorial: BigInt = (1..=weight).map(BigInt::from).product();
        let coefficient = bernoulli(weight) * BigRational::new(scale, 2 * factorial);
        let mut result = Self::zero();
        let monomial = MzvMonomial::from_factors((0..k).map(|_| MzvGenerator::Z2));
        result.add_term(monomial, coefficient);
        result
    }
}

fn bernoulli(n: u32) -> BigRational {
    // Akiyama–Tanigawa triangle, retaining only the current row.
    let mut row = Vec::new();
    for m in 0..=n {
        row.push(BigRational::new(BigInt::one(), BigInt::from(m) + 1));
        for j in (1..row.len()).rev() {
            row[j - 1] = (&row[j - 1] - &row[j]) * BigInt::from(j);
        }
    }
    row.swap_remove(0)
}

fn shuffle(left: &[u32], right: &[u32]) -> WordExpansion<u32> {
    word_product(&to_word(left), &to_word(right), None)
        .into_iter()
        .map(|(word, coefficient)| (from_word(&word), coefficient))
        .collect()
}

fn stuffle(left: &[u32], right: &[u32]) -> WordExpansion<u32> {
    word_product(left, right, Some(|a, b| a + b))
}

fn double_shuffle(left: &[u32], right: &[u32]) -> WordExpansion<u32> {
    let mut relation = shuffle(left, right);
    for (indices, coefficient) in stuffle(left, right) {
        *relation.entry(indices).or_default() -= coefficient;
    }
    relation.retain(|_, coefficient| !coefficient.is_zero());
    relation
}

fn to_word(indices: &[u32]) -> Vec<bool> {
    indices
        .iter()
        .flat_map(|&index| std::iter::once(true).chain((1..index).map(|_| false)))
        .collect()
}

fn from_word(word: &[bool]) -> Vec<u32> {
    word.split(|&letter| letter)
        .skip(1)
        .map(|zeroes| u32::try_from(zeroes.len() + 1).expect("word weight fits u32"))
        .collect()
}

// The rolling row stores products of suffixes; a merge uses the old diagonal.
fn word_product<T: Copy + Ord>(
    left: &[T],
    right: &[T],
    merge: Option<fn(T, T) -> T>,
) -> WordExpansion<T> {
    let (left, right) = if left.len() >= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    if right.is_empty() {
        return unit_product(left);
    }
    let mut row: Vec<_> = (0..=right.len())
        .map(|j| unit_product(&right[j..]))
        .collect();
    for i in (0..left.len()).rev() {
        let mut diagonal = std::mem::replace(&mut row[right.len()], unit_product(&left[i..]));
        for j in (0..right.len()).rev() {
            let mut terms = BTreeMap::new();
            prepend(&mut terms, left[i], &row[j]);
            prepend(&mut terms, right[j], &row[j + 1]);
            if let Some(merge) = merge {
                prepend(&mut terms, merge(left[i], right[j]), &diagonal);
            }
            diagonal = std::mem::replace(&mut row[j], terms);
        }
    }
    row.swap_remove(0)
}

fn prepend<T: Copy + Ord>(result: &mut WordExpansion<T>, first: T, tails: &WordExpansion<T>) {
    for (word, multiplicity) in tails {
        let word = std::iter::once(first).chain(word.iter().copied()).collect();
        *result.entry(word).or_default() += multiplicity;
    }
}

fn unit_product<T: Copy + Ord>(word: &[T]) -> WordExpansion<T> {
    BTreeMap::from([(word.to_vec(), BigInt::one())])
}

type WordExpansion<T> = BTreeMap<Vec<T>, BigInt>;

const MAX_ALL_DEPTHS: u32 = 8;
const MAX_DOUBLE: u32 = 10;
type Reductions = BTreeMap<Vec<u32>, MzvPolynomial>;
// Publish only completed tables so cancellation leaves initialization retryable.
static REDUCTIONS: Mutex<Option<Reductions>> = Mutex::new(None);

fn repeated_two(depth: usize) -> MzvPolynomial {
    // Euler's product gives ζ(2, …, 2) = 6^depth / (2·depth + 1)! · ζ(2)^depth.
    let factorial: BigInt = (1..=2 * depth + 1).map(BigInt::from).product();
    let scale = BigInt::from(6).pow(u32::try_from(depth).expect("MZV depth fits u32"));
    let mut result = MzvPolynomial::zero();
    result.add_term(
        MzvMonomial::from_factors(std::iter::repeat_n(MzvGenerator::Z2, depth)),
        BigRational::new(scale, factorial),
    );
    result
}

fn build_table() -> Result<Reductions, MzvError> {
    let mut by_weight = BTreeMap::from([(2, vec![vec![2]])]);
    for weight in 3..=MAX_DOUBLE {
        let indices = if weight <= MAX_ALL_DEPTHS {
            next_admissible(&by_weight[&(weight - 1)])
        } else {
            std::iter::once(vec![weight])
                .chain((1..weight - 1).map(|first| vec![first, weight - first]))
                .collect()
        };
        by_weight.insert(weight, indices);
    }

    let mut reductions = BTreeMap::new();
    for (&weight, indices) in &by_weight {
        let mut equations = Equations::new(indices);
        let previous = by_weight.get(&(weight - 1)).map(Vec::as_slice);
        add_linear_relations(&mut equations, weight, indices, previous)?;
        add_product_relations(&mut equations, weight, &by_weight, &reductions)?;
        reductions.extend(indices.iter().cloned().zip(equations.solve()?));
    }
    Ok(reductions)
}

fn next_admissible(previous: &[Vec<u32>]) -> Vec<Vec<u32>> {
    previous
        .iter()
        .flat_map(|indices| {
            let mut increased = indices.clone();
            increased[0] += 1;
            let prefixed = std::iter::once(1).chain(indices.iter().copied()).collect();
            [increased, prefixed]
        })
        .collect()
}

fn add_linear_relations(
    equations: &mut Equations<'_>,
    weight: u32,
    indices: &[Vec<u32>],
    previous: Option<&[Vec<u32>]>,
) -> Result<(), MzvError> {
    let single = if let Some(generator) = odd_zeta(weight) {
        MzvPolynomial::generator(generator)
    } else {
        MzvPolynomial::positive_even_zeta(weight)
    };
    equations.add([(vec![weight], BigInt::one())], single)?;
    if let Some((index, generator)) = match weight {
        8 => Some((vec![3, 5], MzvGenerator::Z35)),
        10 => Some((vec![3, 7], MzvGenerator::Z37)),
        _ => None,
    } {
        equations.add(
            [(index, BigInt::one())],
            MzvPolynomial::generator(generator),
        )?;
    }
    if weight <= MAX_ALL_DEPTHS {
        for index in indices {
            let mut dual = to_word(index);
            dual.reverse();
            for letter in &mut dual {
                *letter = !*letter;
            }
            equations.add(
                [
                    (index.clone(), BigInt::one()),
                    (from_word(&dual), -BigInt::one()),
                ],
                MzvPolynomial::zero(),
            )?;
        }
    }
    // The IKZ regularization operator fixes polynomials of degree at most one.
    // Hence the single trailing-one divergence cancels in this difference.
    for index in previous.into_iter().flatten() {
        if weight <= MAX_ALL_DEPTHS || index.len() == 1 {
            equations.add(double_shuffle(&[1], index), MzvPolynomial::zero())?;
        }
    }
    Ok(())
}

fn add_product_relations(
    equations: &mut Equations<'_>,
    weight: u32,
    by_weight: &BTreeMap<u32, Vec<Vec<u32>>>,
    reductions: &Reductions,
) -> Result<(), MzvError> {
    for left_weight in 2..=weight / 2 {
        for a in &by_weight[&left_weight] {
            for b in &by_weight[&(weight - left_weight)] {
                if (weight > MAX_ALL_DEPTHS && (a.len() != 1 || b.len() != 1))
                    || (2 * left_weight == weight && a > b)
                {
                    continue;
                }
                let product = reductions[a].times(&reductions[b]);
                equations.add(shuffle(a, b), product.clone())?;
                equations.add(stuffle(a, b), product)?;
            }
        }
    }
    Ok(())
}

fn odd_zeta(weight: u32) -> Option<MzvGenerator> {
    match weight {
        3 => Some(MzvGenerator::Z3),
        5 => Some(MzvGenerator::Z5),
        7 => Some(MzvGenerator::Z7),
        9 => Some(MzvGenerator::Z9),
        _ => None,
    }
}

struct Equations<'a> {
    columns: BTreeMap<&'a [u32], usize>,
    basis: OnlineBasis<BigRational, CanonicalField<BigRational>>,
    values: Vec<MzvPolynomial>,
}

impl<'a> Equations<'a> {
    fn new(indices: &'a [Vec<u32>]) -> Self {
        Self {
            columns: indices
                .iter()
                .enumerate()
                .map(|(i, index)| (index.as_slice(), i))
                .collect(),
            basis: OnlineBasis::new(CanonicalField::new(), PivotDirection::Ascending),
            values: Vec::new(),
        }
    }

    fn add(
        &mut self,
        terms: impl IntoIterator<Item = (Vec<u32>, BigInt)>,
        rhs: MzvPolynomial,
    ) -> Result<(), MzvError> {
        let mut lhs = BTreeMap::new();
        for (index, coefficient) in terms {
            *lhs.entry(self.columns[index.as_slice()])
                .or_insert_with(BigRational::zero) += coefficient;
        }
        if let Some(coordinates) = self.basis.insert_with_coordinates(lhs)? {
            assert_eq!(
                self.evaluate(coordinates),
                rhs,
                "inconsistent MZV relations"
            );
        } else {
            self.values.push(rhs);
        }
        Ok(())
    }

    fn evaluate(&self, coordinates: BTreeMap<usize, BigRational>) -> MzvPolynomial {
        let mut value = MzvPolynomial::zero();
        for (index, scale) in coordinates {
            value.add_scaled(&self.values[index], &scale);
        }
        value
    }

    fn solve(self) -> Result<Vec<MzvPolynomial>, MzvError> {
        (0..self.columns.len())
            .map(|column| {
                let unit = BTreeMap::from([(column, BigRational::one())]);
                let coordinates = self
                    .basis
                    .coordinates(unit)?
                    .expect("MZV relations have full rank");
                Ok(self.evaluate(coordinates))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Signed, Zero};

    use super::{Mzv, MzvError, MzvGenerator, MzvMonomial, MzvPolynomial};
    use MzvGenerator::{Z2, Z3, Z5, Z7, Z9, Z35, Z37};

    #[test]
    fn admissibility_and_reduction_boundaries() {
        assert_eq!(Mzv::new([2, 0, 3]), Err(MzvError::ZeroIndex));
        assert_eq!(Mzv::new([3, 1]), Err(MzvError::Divergent));
        assert_eq!(Mzv::new([u32::MAX, 2]), Err(MzvError::WeightOverflow));
        assert_eq!(
            mzv([u32::MAX]).stuffle(&mzv([2])),
            Err(MzvError::WeightOverflow)
        );
        assert_eq!(mzv([]).reduce(), Ok(MzvPolynomial::one()));
        assert_eq!(
            mzv([1, 1, 7]).reduce(),
            Err(MzvError::UnsupportedReduction {
                weight: 9,
                depth: 3
            }),
        );
        assert_eq!(
            mzv([5, 6]).reduce(),
            Err(MzvError::UnsupportedReduction {
                weight: 11,
                depth: 2
            }),
        );
    }

    #[test]
    fn zeta_two_squared_has_distinct_shuffle_and_stuffle_expansions() {
        let z2 = mzv([2]);
        assert_eq!(
            z2.shuffle(&z2).unwrap(),
            BTreeMap::from([(mzv([1, 3]), 4.into()), (mzv([2, 2]), 2.into())]),
        );
        assert_eq!(
            z2.stuffle(&z2).unwrap(),
            BTreeMap::from([(mzv([2, 2]), 2.into()), (mzv([4]), 1.into())]),
        );
        assert_eq!(
            z2.double_shuffle(&z2).unwrap(),
            BTreeMap::from([(mzv([1, 3]), 4.into()), (mzv([4]), (-1).into())]),
        );
        assert!(z2.double_shuffle(&mzv([])).unwrap().is_empty());
    }

    #[test]
    fn shuffle_counts_use_unbounded_integers() {
        let z35 = mzv([35]);
        let multiplicities: BigInt = z35.shuffle(&z35).unwrap().into_values().sum();
        assert_eq!(
            multiplicities,
            BigInt::from(112_186_277_816_662_845_432_u128)
        );
    }

    #[test]
    fn classical_reductions_use_ascending_indices() {
        assert_eq!(mzv([1, 2]).reduce().unwrap(), MzvPolynomial::generator(Z3));
        assert_eq!(mzv([1, 3]).reduce().unwrap(), term([Z2, Z2], 1, 10));
        assert_eq!(mzv([2, 2]).reduce().unwrap(), term([Z2, Z2], 3, 10));

        // Euler: descending ζ(3,2) = 3 ζ(2)ζ(3) − 11 ζ(5)/2.
        let mut expected = term([Z2, Z3], 3, 1);
        expected.add_term(MzvMonomial::from_factors([Z5]), rational(-11, 2));
        assert_eq!(mzv([2, 3]).reduce().unwrap(), expected);
        assert_eq!(mzv([3, 5]).reduce().unwrap(), MzvPolynomial::generator(Z35));
        assert_eq!(mzv([3, 7]).reduce().unwrap(), MzvPolynomial::generator(Z37));
    }

    #[test]
    fn even_zeta_uses_eulers_formula_beyond_the_reduction_table() {
        assert_eq!(mzv([6]).reduce().unwrap(), term([Z2; 3], 8, 35));
        assert_eq!(mzv([8]).reduce().unwrap(), term([Z2; 4], 24, 175));
        assert_eq!(mzv([10]).reduce().unwrap(), term([Z2; 5], 32, 385));
        assert_eq!(
            mzv([12]).reduce().unwrap(),
            term([Z2; 6], 691 * 46_656, 638_512_875),
        );
        assert_eq!(
            MzvPolynomial::even_zeta(0),
            Err(MzvError::InvalidEvenWeight(0))
        );
        assert_eq!(
            MzvPolynomial::even_zeta(9),
            Err(MzvError::InvalidEvenWeight(9))
        );
    }

    #[test]
    fn repeated_two_family_uses_eulers_product_through_weight_ten() {
        assert_eq!(mzv([2, 2, 2]).reduce().unwrap(), term([Z2; 3], 3, 70));
        assert_eq!(mzv([2, 2, 2, 2]).reduce().unwrap(), term([Z2; 4], 1, 280));
        assert_eq!(
            mzv([2, 2, 2, 2, 2]).reduce().unwrap(),
            term([Z2; 5], 3, 15_400)
        );
        assert_eq!(
            mzv([2, 2, 2, 2, 2, 2]).reduce(),
            Err(MzvError::UnsupportedReduction {
                weight: 12,
                depth: 6,
            })
        );
    }

    #[test]
    fn every_supported_low_weight_value_agrees_with_an_independent_period_sum() {
        let scale = BigInt::from(10).pow(75);
        let tolerance = BigRational::new(BigInt::one(), BigInt::from(10).pow(45));
        let mut halves = BTreeMap::new();
        let generators = [
            (Z2, [2].as_slice()),
            (Z3, [3].as_slice()),
            (Z5, [5].as_slice()),
            (Z7, [7].as_slice()),
            (Z9, [9].as_slice()),
            (Z35, [3, 5].as_slice()),
            (Z37, [3, 7].as_slice()),
        ]
        .map(|(generator, indices)| (generator, period(indices, &scale, &mut halves)));

        let mut check = |indices: &[u32]| {
            let value = mzv(indices.to_vec());
            let polynomial = value.reduce().unwrap();
            let mut reduced = BigRational::zero();
            for (monomial, coefficient) in polynomial.terms() {
                assert_eq!(monomial.weight(), u64::from(value.weight()));
                let term =
                    generators
                        .iter()
                        .fold(coefficient.clone(), |acc, (generator, value)| {
                            acc * value.pow(i32::try_from(monomial.exponent(*generator)).unwrap())
                        });
                reduced += term;
            }
            let direct = period(indices, &scale, &mut halves);
            assert!(
                (reduced - direct).abs() < tolerance,
                "wrong reduction of {indices:?}"
            );
        };

        for weight in 2..=8 {
            visit_admissible(weight, &mut Vec::new(), &mut check);
        }
        for weight in 9..=10 {
            check(&[weight]);
            for first in 1..weight - 1 {
                check(&[first, weight - first]);
            }
        }
    }

    fn mzv(indices: impl Into<Vec<u32>>) -> Mzv {
        Mzv::new(indices).unwrap()
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn term<const N: usize>(generators: [MzvGenerator; N], p: i64, q: i64) -> MzvPolynomial {
        let mut result = MzvPolynomial::zero();
        result.add_term(MzvMonomial::from_factors(generators), rational(p, q));
        result
    }

    fn visit_admissible(weight: u32, prefix: &mut Vec<u32>, check: &mut impl FnMut(&[u32])) {
        prefix.push(weight);
        check(prefix);
        prefix.pop();
        for first in 1..weight - 1 {
            prefix.push(first);
            visit_admissible(weight - first, prefix, check);
            prefix.pop();
        }
    }

    fn period(
        indices: &[u32],
        scale: &BigInt,
        halves: &mut BTreeMap<Vec<bool>, BigInt>,
    ) -> BigRational {
        let mut word = Vec::new();
        for &index in indices {
            word.push(true);
            word.extend((1..index).map(|_| false));
        }
        // Split the path at 1/2. Reflect the upper half to turn both factors
        // into power series with the exponentially decaying factor 2⁻ⁿ.
        let mut sum = BigInt::zero();
        for cut in 0..=word.len() {
            let (prefix, suffix) = word.split_at(cut);
            let reflected: Vec<_> = suffix.iter().rev().map(|&bit| !bit).collect();
            let low = halves
                .entry(prefix.to_vec())
                .or_insert_with_key(|w| half_period(w, scale))
                .clone();
            let high = halves
                .entry(reflected)
                .or_insert_with_key(|w| half_period(w, scale));
            sum += low * &*high;
        }
        BigRational::new(sum, scale * scale)
    }

    fn half_period(word: &[bool], scale: &BigInt) -> BigInt {
        if word.is_empty() {
            return scale.clone();
        }
        let mut indices = Vec::new();
        let mut exponent = 0;
        for &bit in word {
            if bit && exponent > 0 {
                indices.push(exponent);
                exponent = 0;
            }
            exponent += 1;
        }
        let mut partials = vec![BigInt::zero(); indices.len() + 1];
        partials[0] = scale.clone();
        let mut sum = BigInt::zero();
        // The omitted tail is bounded by Σ_(n>256) n^8 / 2^n; fixed-point
        // truncation at 75 decimal places also leaves margin for 45-place checks.
        for n in 1..=256_usize {
            let denominator = BigInt::from(n);
            sum += (&partials[indices.len()] / denominator.pow(exponent)) >> n;
            for j in (0..indices.len()).rev() {
                let increment = &partials[j] / denominator.pow(indices[j]);
                partials[j + 1] += increment;
            }
        }
        sum
    }
}
