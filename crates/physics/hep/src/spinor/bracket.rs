//! Exact massless spinor brackets with independent Schouten straightening in each chirality.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::ops::{Add, AddAssign, Mul, Neg, Sub};

use num_rational::BigRational;
use num_traits::{One, Zero};
use thiserror::Error;

/// An oriented angle bracket `⟨ij⟩` of two zero-based leg IDs.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct AngleBracket(usize, usize);

/// An oriented square bracket `[ij]` of two zero-based leg IDs.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SquareBracket(usize, usize);

/// A polynomial over the rationals modulo the angle and square Schouten relations.
///
/// Terms use two independent standard tableaux: every bracket has increasing
/// leg IDs, and, within each chirality, both rows of leg IDs are nondecreasing.
/// The resulting standard monomials form a basis, so equality is structural.
/// Momentum conservation is not implicit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BracketPolynomial {
    terms: Terms,
}

/// Exact Parke–Taylor amplitude `i * numerator / denominator` (unit coupling).
///
/// Denominator factors are not canceled, so every excluded zero of the supplied
/// denominator remains explicit. Equality compares this representation, not
/// rational functions modulo all algebraic identities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParkeTaylorAmplitude {
    numerator: BracketPolynomial,
    denominator: Vec<AngleBracket>,
}

/// Invalid external leg lists for symbolic spinor formulas.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum BracketError {
    /// A leg occurs more than once in a list that should contain distinct legs.
    #[error("duplicate leg {0}")]
    DuplicateLeg(usize),
    /// The chosen momentum pivot is absent from the conserved leg list.
    #[error("momentum pivot {0} is not in the conserved leg list")]
    MissingMomentumPivot(usize),
    /// Parke–Taylor requires at least three external legs.
    #[error("Parke–Taylor requires at least three legs, got {0}")]
    TooFewLegs(usize),
    /// Both negative helicities were assigned to the same leg.
    #[error("both negative helicities were assigned to leg {0}")]
    RepeatedNegativeHelicity(usize),
    /// A negative-helicity leg is not in the cyclic ordering.
    #[error("negative-helicity leg {0} is not in the cyclic ordering")]
    MissingNegativeHelicity(usize),
}

impl AngleBracket {
    /// Creates an oriented angle bracket in the supplied order.
    pub const fn new(i: usize, j: usize) -> Self {
        Self(i, j)
    }

    /// Returns the ordered leg IDs.
    pub const fn legs(self) -> (usize, usize) {
        (self.0, self.1)
    }

    /// Complex conjugation exchanges angle and square and reverses the legs.
    pub const fn conjugate(self) -> SquareBracket {
        SquareBracket(self.1, self.0)
    }
}

impl SquareBracket {
    /// Creates an oriented square bracket in the supplied order.
    pub const fn new(i: usize, j: usize) -> Self {
        Self(i, j)
    }

    /// Returns the ordered leg IDs.
    pub const fn legs(self) -> (usize, usize) {
        (self.0, self.1)
    }

    /// Complex conjugation exchanges square and angle and reverses the legs.
    pub const fn conjugate(self) -> AngleBracket {
        AngleBracket(self.1, self.0)
    }
}

impl BracketPolynomial {
    /// Returns the zero polynomial.
    pub fn zero() -> Self {
        Self::default()
    }

    /// Returns the constant polynomial one.
    pub fn one() -> Self {
        Self::constant(BigRational::one())
    }

    /// Creates a constant polynomial from an exact rational coefficient.
    ///
    /// # Panics
    /// Panics if supplied a raw rational with a zero denominator.
    pub fn constant(value: BigRational) -> Self {
        let (numerator, denominator) = value.into_raw();
        let mut terms = Terms::new();
        accumulate(
            &mut terms,
            Monomial::default(),
            BigRational::new(numerator, denominator),
        );
        Self { terms }
    }

    /// Reports whether the polynomial has no nonzero terms.
    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Iterates over coefficients and angle/square factors in deterministic order.
    pub fn terms(
        &self,
    ) -> impl ExactSizeIterator<Item = (&BigRational, &[AngleBracket], &[SquareBracket])> {
        self.terms.iter().map(|(monomial, coefficient)| {
            (
                coefficient,
                monomial.angle.as_slice(),
                monomial.square.as_slice(),
            )
        })
    }

    /// Raises the polynomial to a nonnegative integer power.
    pub fn pow(&self, mut exponent: u32) -> Self {
        let mut result = Self::one();
        let mut base = self.clone();
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = result * base.clone();
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base.clone() * base;
            }
        }
        result
    }

    /// Eliminates every mixed pair `⟨a p⟩[p b]`, where `p` is `pivot`.
    ///
    /// Assumes all momenta are outgoing and `Σ_{k in legs} p_k = 0`. A pair is
    /// replaced by `-Σ_{k != p} ⟨a k⟩[k b]`, with bracket orientation accounted
    /// for. Every output monomial can contain `p` in at most one chirality.
    ///
    /// This is a deterministic elimination followed by Schouten straightening,
    /// not a canonical quotient by the combined Schouten and momentum ideals.
    /// In particular it need not annihilate every multiple of a conservation sum.
    ///
    /// # Errors
    /// Returns an error if `legs` contains a duplicate or omits `pivot`.
    pub fn reduce_momentum_conservation(
        &self,
        legs: &[usize],
        pivot: usize,
    ) -> Result<Self, BracketError> {
        let mut rest = distinct_legs(legs)?;
        if !rest.remove(&pivot) {
            return Err(BracketError::MissingMomentumPivot(pivot));
        }
        Ok(Self {
            terms: straighten(eliminate_pivot(&self.terms, pivot, &rest)),
        })
    }
}

impl ParkeTaylorAmplitude {
    /// Returns the signed numerator.
    pub fn numerator(&self) -> &BracketPolynomial {
        &self.numerator
    }

    /// Returns the increasing-oriented factors of the denominator, sorted by leg IDs.
    pub fn denominator(&self) -> &[AngleBracket] {
        &self.denominator
    }
}

impl From<AngleBracket> for BracketPolynomial {
    fn from(bracket: AngleBracket) -> Self {
        signed_monomial(Some(bracket), None)
    }
}

impl From<SquareBracket> for BracketPolynomial {
    fn from(bracket: SquareBracket) -> Self {
        signed_monomial(None, Some(bracket))
    }
}

impl Add for BracketPolynomial {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

impl AddAssign for BracketPolynomial {
    fn add_assign(&mut self, rhs: Self) {
        for (monomial, coefficient) in rhs.terms {
            accumulate(&mut self.terms, monomial, coefficient);
        }
    }
}

impl Neg for BracketPolynomial {
    type Output = Self;

    fn neg(mut self) -> Self {
        for coefficient in self.terms.values_mut() {
            *coefficient = -std::mem::take(coefficient);
        }
        self
    }
}

impl Sub for BracketPolynomial {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for BracketPolynomial {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let mut terms = Terms::new();
        for (left, left_coefficient) in self.terms {
            for (right, right_coefficient) in &rhs.terms {
                accumulate(
                    &mut terms,
                    left.product(right),
                    &left_coefficient * right_coefficient,
                );
            }
        }
        Self {
            terms: straighten(terms),
        }
    }
}

/// Returns the massless Mandelstam invariant `s_ij = ⟨ij⟩[ji]`.
pub fn mandelstam(i: usize, j: usize) -> BracketPolynomial {
    signed_monomial(Some(AngleBracket(i, j)), Some(SquareBracket(j, i)))
}

/// Expands `⟨left|P|right] = Σ_k ⟨left k⟩[k right]` for `P = Σ_k p_k`.
pub fn angle_square_chain(left: usize, momentum_legs: &[usize], right: usize) -> BracketPolynomial {
    let mut result = BracketPolynomial::zero();
    for &k in momentum_legs {
        result += signed_monomial(Some(AngleBracket(left, k)), Some(SquareBracket(k, right)));
    }
    result
}

/// Expands `[left|P|right⟩ = Σ_k [left k]⟨k right⟩` for `P = Σ_k p_k`.
pub fn square_angle_chain(left: usize, momentum_legs: &[usize], right: usize) -> BracketPolynomial {
    angle_square_chain(right, momentum_legs, left)
}

/// Builds the exact color-ordered tree MHV Parke–Taylor amplitude at unit
/// coupling: `i ⟨rs⟩^4 / ∏_k ⟨order[k] order[k+1]⟩`.
///
/// The last edge wraps to the first leg. The zero-based labels need not be
/// contiguous; the two negative-helicity labels `r, s` refer to the ordering’s
/// labels, not its positions. At three points the angle formula is for the
/// complex MHV kinematic branch.
///
/// # Errors
/// Returns an error for fewer than three legs, duplicate ordering labels, or
/// negative-helicity labels that coincide or do not occur in the ordering.
pub fn parke_taylor(
    order: &[usize],
    negative_helicity: [usize; 2],
) -> Result<ParkeTaylorAmplitude, BracketError> {
    if order.len() < 3 {
        return Err(BracketError::TooFewLegs(order.len()));
    }
    let legs = distinct_legs(order)?;
    let [r, s] = negative_helicity;
    if r == s {
        return Err(BracketError::RepeatedNegativeHelicity(r));
    }
    for leg in [r, s] {
        if !legs.contains(&leg) {
            return Err(BracketError::MissingNegativeHelicity(leg));
        }
    }

    let (denominator, reversed) = oriented_factors(
        order
            .iter()
            .copied()
            .zip(order.iter().copied().cycle().skip(1)),
        AngleBracket,
    )
    .expect("distinct cyclic legs cannot produce a vanishing bracket");
    let numerator = BracketPolynomial::from(AngleBracket(r, s)).pow(4);
    Ok(ParkeTaylorAmplitude {
        numerator: if reversed { -numerator } else { numerator },
        denominator,
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Monomial {
    angle: Vec<AngleBracket>,
    square: Vec<SquareBracket>,
}

impl Monomial {
    fn product(&self, rhs: &Self) -> Self {
        let mut angle = self.angle.clone();
        angle.extend_from_slice(&rhs.angle);
        angle.sort_unstable();
        let mut square = self.square.clone();
        square.extend_from_slice(&rhs.square);
        square.sort_unstable();
        Self { angle, square }
    }

    fn schouten(&self) -> Option<(Self, Self)> {
        if let Some((positive, negative)) =
            straighten_chirality(&self.angle, AngleBracket::legs, AngleBracket)
        {
            return Some((
                Self {
                    angle: positive,
                    square: self.square.clone(),
                },
                Self {
                    angle: negative,
                    square: self.square.clone(),
                },
            ));
        }
        let (positive, negative) =
            straighten_chirality(&self.square, SquareBracket::legs, SquareBracket)?;
        Some((
            Self {
                angle: self.angle.clone(),
                square: positive,
            },
            Self {
                angle: self.angle.clone(),
                square: negative,
            },
        ))
    }
}

fn distinct_legs(legs: &[usize]) -> Result<BTreeSet<usize>, BracketError> {
    let mut result = BTreeSet::new();
    for &leg in legs {
        if !result.insert(leg) {
            return Err(BracketError::DuplicateLeg(leg));
        }
    }
    Ok(result)
}

fn signed_monomial(
    angle: Option<AngleBracket>,
    square: Option<SquareBracket>,
) -> BracketPolynomial {
    let Some((angle, angle_reversed)) =
        oriented_factors(angle.into_iter().map(AngleBracket::legs), AngleBracket)
    else {
        return BracketPolynomial::zero();
    };
    let Some((square, square_reversed)) =
        oriented_factors(square.into_iter().map(SquareBracket::legs), SquareBracket)
    else {
        return BracketPolynomial::zero();
    };
    let sign = BigRational::one();
    BracketPolynomial {
        terms: BTreeMap::from([(
            Monomial { angle, square },
            if angle_reversed ^ square_reversed {
                -sign
            } else {
                sign
            },
        )]),
    }
}

fn oriented_factors<B: Ord>(
    pairs: impl Iterator<Item = (usize, usize)>,
    make: impl Fn(usize, usize) -> B,
) -> Option<(Vec<B>, bool)> {
    let mut factors = Vec::with_capacity(pairs.size_hint().0);
    let mut reversed = false;
    for (i, j) in pairs {
        let (a, b, flip) = oriented_pair(i, j)?;
        factors.push(make(a, b));
        reversed ^= flip;
    }
    factors.sort_unstable();
    Some((factors, reversed))
}

fn oriented_pair(i: usize, j: usize) -> Option<(usize, usize, bool)> {
    match i.cmp(&j) {
        Ordering::Less => Some((i, j, false)),
        Ordering::Greater => Some((j, i, true)),
        Ordering::Equal => None,
    }
}

fn straighten(mut pending: Terms) -> Terms {
    let mut straight = Terms::new();
    // The Schouten split strictly decreases lexicographic monomial order.
    while let Some((monomial, coefficient)) = pending.pop_last() {
        if let Some((positive, negative)) = monomial.schouten() {
            accumulate(&mut pending, positive, coefficient.clone());
            accumulate(&mut pending, negative, -coefficient);
        } else {
            straight.insert(monomial, coefficient);
        }
    }
    straight
}

fn straighten_chirality<B: Copy + Ord>(
    factors: &[B],
    legs: impl Fn(B) -> (usize, usize),
    make: impl Fn(usize, usize) -> B,
) -> Option<(Vec<B>, Vec<B>)> {
    for (index, pair) in factors.windows(2).enumerate() {
        let ((a, d), (b, c)) = (legs(pair[0]), legs(pair[1]));
        if d > c {
            // Adjacent bottom-row inversion: (ad)(bc) = (ac)(bd) - (ab)(cd).
            let split = |first, second| {
                let mut next = factors.to_vec();
                next[index] = first;
                next[index + 1] = second;
                next.sort_unstable();
                next
            };
            return Some((split(make(a, c), make(b, d)), split(make(a, b), make(c, d))));
        }
    }
    None
}

fn eliminate_pivot(terms: &Terms, pivot: usize, rest: &BTreeSet<usize>) -> Terms {
    let mut pending: BTreeMap<_, _> = terms
        .iter()
        .map(|(monomial, coefficient)| {
            let angle_count = monomial
                .angle
                .iter()
                .filter(|b| b.0 == pivot || b.1 == pivot)
                .count();
            let square_count = monomial
                .square
                .iter()
                .filter(|b| b.0 == pivot || b.1 == pivot)
                .count();
            (
                (angle_count.min(square_count), monomial.clone()),
                coefficient.clone(),
            )
        })
        .collect();
    let mut reduced = Terms::new();
    while let Some(((pairs, monomial), coefficient)) = pending.pop_last() {
        if pairs == 0 {
            reduced.insert(monomial, coefficient);
            continue;
        }
        for (replacement, negate) in pivot_replacements(&monomial, pivot, rest) {
            let coefficient = if negate {
                -&coefficient
            } else {
                coefficient.clone()
            };
            accumulate(&mut pending, (pairs - 1, replacement), coefficient);
        }
    }
    reduced
}

fn pivot_replacements(
    monomial: &Monomial,
    pivot: usize,
    rest: &BTreeSet<usize>,
) -> impl Iterator<Item = (Monomial, bool)> {
    let angle = monomial
        .angle
        .iter()
        .position(|b| b.0 == pivot || b.1 == pivot)
        .expect("mixed pivot pair has an angle bracket");
    let square = monomial
        .square
        .iter()
        .position(|b| b.0 == pivot || b.1 == pivot)
        .expect("mixed pivot pair has a square bracket");
    let AngleBracket(a, b) = monomial.angle[angle];
    let (left, angle_reversed) = if a == pivot { (b, true) } else { (a, false) };
    let SquareBracket(a, b) = monomial.square[square];
    let (right, square_reversed) = if b == pivot { (a, true) } else { (b, false) };

    rest.iter().filter_map(move |&leg| {
        let (a, b, new_angle_reversed) = oriented_pair(left, leg)?;
        let (c, d, new_square_reversed) = oriented_pair(leg, right)?;
        let mut next = monomial.clone();
        next.angle[angle] = AngleBracket(a, b);
        next.angle.sort_unstable();
        next.square[square] = SquareBracket(c, d);
        next.square.sort_unstable();
        let negate = !(angle_reversed ^ square_reversed ^ new_angle_reversed ^ new_square_reversed);
        Some((next, negate))
    })
}

type Terms = BTreeMap<Monomial, BigRational>;

fn accumulate<K: Ord>(terms: &mut BTreeMap<K, BigRational>, key: K, coefficient: BigRational) {
    if coefficient.is_zero() {
        return;
    }
    match terms.entry(key) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_and_coefficients_are_canonical() {
        assert_eq!(a(3, 0), -a(0, 3));
        assert_eq!(s(3, 0), -s(0, 3));
        assert!(a(1, 1).is_zero());
        assert!(s(1, 1).is_zero());
        assert!(mandelstam(1, 1).is_zero());
        assert_eq!(mandelstam(0, 3), a(0, 3) * s(3, 0));
        assert_eq!(mandelstam(0, 3), mandelstam(3, 0));

        let half = BracketPolynomial::constant(BigRational::new_raw((-2).into(), (-4).into()));
        assert_eq!(half.clone() * a(0, 3) - half * a(3, 0), a(0, 3));
        assert_eq!(a(0, 3).pow(0), BracketPolynomial::one());
        assert!((a(0, 3) + a(3, 0)).is_zero());
    }

    #[test]
    fn schouten_straightens_both_chiralities() {
        assert_eq!(a(0, 3) * a(1, 2), a(0, 2) * a(1, 3) - a(0, 1) * a(2, 3));
        assert_eq!(s(0, 3) * s(1, 2), s(0, 2) * s(1, 3) - s(0, 1) * s(2, 3));
        assert_ne!(a(0, 3) * s(1, 2), a(0, 2) * s(1, 3) - a(0, 1) * s(2, 3));
    }

    #[test]
    fn overlapping_straightening_paths_agree_and_are_standard() {
        let left_first = (a(0, 5) * a(1, 4)) * a(2, 3);
        let right_first = a(0, 5) * (a(1, 4) * a(2, 3));
        assert_eq!(left_first, right_first);
        assert!(left_first.terms().len() > 1);
        for (_, angle, square) in left_first.terms() {
            assert!(square.is_empty());
            assert!(angle.iter().all(|b| b.0 < b.1));
            assert!(
                angle
                    .windows(2)
                    .all(|p| p[0].0 <= p[1].0 && p[0].1 <= p[1].1)
            );
        }
    }

    #[test]
    fn momentum_eliminates_each_mixed_pivot_pair() {
        let legs = [4, 1, 2, 3, 0];
        for pivot in [0, 2, 4] {
            let pair = a(1, pivot) * s(pivot, 3);
            let remaining: Vec<_> = legs.into_iter().filter(|&leg| leg != pivot).collect();
            assert_eq!(
                pair.pow(2)
                    .reduce_momentum_conservation(&legs, pivot)
                    .unwrap(),
                angle_square_chain(1, &remaining, 3).pow(2),
            );
            assert_eq!(
                pair.reduce_momentum_conservation(&legs, pivot).unwrap(),
                -angle_square_chain(1, &remaining, 3),
            );
            assert!(
                angle_square_chain(1, &legs, 3)
                    .reduce_momentum_conservation(&legs, pivot)
                    .unwrap()
                    .is_zero()
            );
            assert!(
                square_angle_chain(1, &legs, 3)
                    .reduce_momentum_conservation(&legs, pivot)
                    .unwrap()
                    .is_zero()
            );
        }
        let remaining_pivot = (a(1, 4).pow(2) * s(4, 3))
            .reduce_momentum_conservation(&legs, 4)
            .unwrap();
        assert!(!remaining_pivot.is_zero());
        assert!(
            remaining_pivot
                .terms()
                .all(|(_, a, s)| a.iter().any(|b| b.0 == 4 || b.1 == 4)
                    && s.iter().all(|b| b.0 != 4 && b.1 != 4))
        );
        assert_eq!(
            remaining_pivot
                .reduce_momentum_conservation(&legs, 4)
                .unwrap(),
            remaining_pivot
        );
    }

    #[test]
    fn momentum_basis_is_checked_even_for_zero() {
        assert_eq!(
            BracketPolynomial::zero().reduce_momentum_conservation(&[0, 0, 1], 0),
            Err(BracketError::DuplicateLeg(0)),
        );
        assert_eq!(
            BracketPolynomial::zero().reduce_momentum_conservation(&[0, 1], 2),
            Err(BracketError::MissingMomentumPivot(2)),
        );
    }

    #[test]
    fn parke_taylor_keeps_cyclic_factors_and_orientation() {
        let amplitude = parke_taylor(&[0, 3, 8, 9], [0, 3]).unwrap();
        assert_eq!(amplitude.numerator(), &-a(0, 3).pow(4));
        assert_eq!(
            amplitude.denominator(),
            &[
                AngleBracket(0, 3),
                AngleBracket(0, 9),
                AngleBracket(3, 8),
                AngleBracket(8, 9)
            ]
        );
        assert_eq!(amplitude, parke_taylor(&[8, 9, 0, 3], [3, 0]).unwrap());
        assert_eq!(amplitude, parke_taylor(&[9, 8, 3, 0], [3, 0]).unwrap());

        let forward = parke_taylor(&[0, 1, 2], [0, 1]).unwrap();
        let backward = parke_taylor(&[2, 1, 0], [0, 1]).unwrap();
        assert_eq!(backward.numerator(), &-forward.numerator().clone());
        assert_eq!(backward.denominator(), forward.denominator());
    }

    #[test]
    fn parke_taylor_validates_external_leg_lists() {
        assert_eq!(
            parke_taylor(&[1, 2], [1, 2]),
            Err(BracketError::TooFewLegs(2))
        );
        assert_eq!(
            parke_taylor(&[1, 2, 2], [1, 2]),
            Err(BracketError::DuplicateLeg(2))
        );
        assert_eq!(
            parke_taylor(&[1, 2, 3], [1, 1]),
            Err(BracketError::RepeatedNegativeHelicity(1))
        );
        assert_eq!(
            parke_taylor(&[1, 2, 3], [1, 4]),
            Err(BracketError::MissingNegativeHelicity(4))
        );
    }

    fn a(i: usize, j: usize) -> BracketPolynomial {
        AngleBracket::new(i, j).into()
    }

    fn s(i: usize, j: usize) -> BracketPolynomial {
        SquareBracket::new(i, j).into()
    }
}
