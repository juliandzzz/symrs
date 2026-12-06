use std::collections::{BTreeMap, btree_map::Entry};
use std::ops::{Add, Mul, Sub};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::AnomalyError;

/// Power of the normalized gauge curvature in a trace. Each curvature has form degree two.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TracePower {
    One = 1,
    Two = 2,
    Three = 3,
    Four = 4,
    Five = 5,
    Six = 6,
}

/// Rank of an orthogonal factor whose Euler invariant can enter a six-dimensional anomaly.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum EulerRank {
    Two = 2,
    Three = 3,
    Four = 4,
}

/// A formal generator. Gauge factor indices are zero-based, including for isomorphic factors.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Invariant {
    P1,
    P2,
    P3,
    GaugeTrace {
        factor: usize,
        power: TracePower,
    },
    /// Pfaffian, normalized to the product of the oriented Cartan curvature roots.
    GaugeEuler {
        factor: usize,
        rank: EulerRank,
    },
}

impl Invariant {
    pub const fn degree(self) -> u8 {
        match self {
            Self::P1 => 4,
            Self::P2 => 8,
            Self::P3 => 12,
            Self::GaugeTrace { power, .. } => 2 * power as u8,
            Self::GaugeEuler { rank, .. } => 2 * rank as u8,
        }
    }
}

/// Sparse polynomial over the rationals, truncated above form degree twelve.
///
/// Generators in this ring are algebraically independent. In particular, constructing
/// a formal trace variable does not reduce it for a specific Lie algebra. Use the
/// factor-dependent trace basis when constructing a spectrum.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CharacteristicPolynomial(BTreeMap<Vec<Invariant>, BigRational>);

impl CharacteristicPolynomial {
    pub fn constant(value: BigRational) -> Self {
        let mut polynomial = Self::default();
        polynomial.accumulate(Vec::new(), value);
        polynomial
    }

    pub fn invariant(invariant: Invariant) -> Self {
        Self(BTreeMap::from([(vec![invariant], BigRational::one())]))
    }

    /// Nonzero terms in canonical monomial order, with repeated generators encoding powers.
    pub fn terms(&self) -> impl Iterator<Item = (&[Invariant], &BigRational)> {
        self.0
            .iter()
            .map(|(monomial, coefficient)| (monomial.as_slice(), coefficient))
    }

    /// Looks up a coefficient independently of the order of the supplied generators.
    pub fn coefficient(&self, monomial: &[Invariant]) -> BigRational {
        let mut key = monomial.to_vec();
        key.sort_unstable();
        self.0.get(&key).cloned().unwrap_or_else(BigRational::zero)
    }

    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }

    pub fn homogeneous_part(&self, degree: u8) -> Self {
        Self(
            self.0
                .iter()
                .filter(|(monomial, _)| form_degree(monomial) == degree)
                .map(|(monomial, coefficient)| (monomial.clone(), coefficient.clone()))
                .collect(),
        )
    }

    pub fn scale(&self, scalar: &BigRational) -> Self {
        if scalar.is_zero() {
            return Self::default();
        }
        Self(
            self.0
                .iter()
                .map(|(monomial, coefficient)| (monomial.clone(), coefficient * scalar))
                .collect(),
        )
    }

    pub(super) fn is_homogeneous(&self, degree: u8) -> bool {
        self.0
            .keys()
            .all(|monomial| form_degree(monomial) == degree)
    }

    fn accumulate(&mut self, monomial: Vec<Invariant>, value: BigRational) {
        if value.is_zero() {
            return;
        }
        match self.0.entry(monomial) {
            Entry::Vacant(slot) => {
                slot.insert(value);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += value;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }
}

impl Add for &CharacteristicPolynomial {
    type Output = CharacteristicPolynomial;

    fn add(self, rhs: Self) -> Self::Output {
        let mut result = self.clone();
        for (monomial, coefficient) in &rhs.0 {
            result.accumulate(monomial.clone(), coefficient.clone());
        }
        result
    }
}

impl Sub for &CharacteristicPolynomial {
    type Output = CharacteristicPolynomial;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut result = self.clone();
        for (monomial, coefficient) in &rhs.0 {
            result.accumulate(monomial.clone(), -coefficient);
        }
        result
    }
}

impl Mul for &CharacteristicPolynomial {
    type Output = CharacteristicPolynomial;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut result = CharacteristicPolynomial::default();
        for (left, a) in &self.0 {
            for (right, b) in &rhs.0 {
                if form_degree(left) + form_degree(right) <= 12 {
                    let mut monomial = left.clone();
                    monomial.extend(right);
                    monomial.sort_unstable();
                    result.accumulate(monomial, a * b);
                }
            }
        }
        result
    }
}

/// The A-hat genus through form degree 12, for tangent Pontryagin classes `p_i`.
pub fn a_hat() -> CharacteristicPolynomial {
    let (p1, p2, p3) = pontryagin_classes();
    let p1_sq = &p1 * &p1;
    let four = p1.scale(&q(-1, 24));
    let eight = &p1_sq.scale(&q(7, 5760)) + &p2.scale(&q(-4, 5760));
    let twelve = &(&(&p1_sq * &p1).scale(&q(-31, 967_680)) + &(&p1 * &p2).scale(&q(44, 967_680)))
        + &p3.scale(&q(-16, 967_680));
    &(&(&CharacteristicPolynomial::constant(BigRational::one()) + &four) + &eight) + &twelve
}

/// The Hirzebruch L genus through form degree 12, for tangent Pontryagin classes `p_i`.
pub fn l_genus() -> CharacteristicPolynomial {
    let (p1, p2, p3) = pontryagin_classes();
    let p1_sq = &p1 * &p1;
    let four = p1.scale(&q(1, 3));
    let eight = &p1_sq.scale(&q(-1, 45)) + &p2.scale(&q(7, 45));
    let twelve = &(&(&p1_sq * &p1).scale(&q(2, 945)) + &(&p1 * &p2).scale(&q(-13, 945)))
        + &p3.scale(&q(62, 945));
    &(&(&CharacteristicPolynomial::constant(BigRational::one()) + &four) + &eight) + &twelve
}

/// The tangent-vector trace `Tr((iR/2π)^k)` in normalized Pontryagin classes.
/// Odd powers vanish because the complexified real bundle has roots `±x_j`.
pub fn curvature_trace(power: TracePower) -> CharacteristicPolynomial {
    let (p1, p2, p3) = pontryagin_classes();
    match power {
        TracePower::One | TracePower::Three | TracePower::Five => {
            CharacteristicPolynomial::default()
        }
        TracePower::Two => p1.scale(&q(2, 1)),
        TracePower::Four => &(&p1 * &p1).scale(&q(2, 1)) - &p2.scale(&q(4, 1)),
        TracePower::Six => {
            &(&(&(&p1 * &p1) * &p1).scale(&q(2, 1)) - &(&p1 * &p2).scale(&q(6, 1)))
                + &p3.scale(&q(6, 1))
        }
    }
}

/// The Chern character `rank + sum_k Tr((iF/2π)^k)/k!` through form degree 12.
/// For real bundles with normalized roots `±x_j`, `p_i` is elementary symmetric in `x_j²`.
/// The rank may be signed for a virtual bundle. A missing power at the end of `traces` is zero.
///
/// # Errors
/// Returns an error for more than six traces or a trace with the wrong form degree.
pub fn ch(
    dimension: &BigInt,
    traces: &[CharacteristicPolynomial],
) -> Result<CharacteristicPolynomial, AnomalyError> {
    if traces.len() > 6 {
        return Err(AnomalyError::TooManyTraces {
            supplied: traces.len(),
        });
    }
    for (degree, trace) in (1..=6).map(|k| 2 * k).zip(traces) {
        if !trace.is_homogeneous(degree) {
            return Err(AnomalyError::WrongFormDegree { expected: degree });
        }
    }
    Ok(ch_from_traces(dimension, traces))
}

pub(super) fn ch_from_traces(
    dimension: &BigInt,
    traces: &[CharacteristicPolynomial],
) -> CharacteristicPolynomial {
    let mut result =
        CharacteristicPolynomial::constant(BigRational::from_integer(dimension.clone()));
    for (factorial, trace) in [1, 2, 6, 24, 120, 720].into_iter().zip(traces) {
        result = &result + &trace.scale(&q(1, factorial));
    }
    result
}

pub(super) fn tangent_ch(dimension: i64) -> CharacteristicPolynomial {
    use TracePower::{Five, Four, One, Six, Three, Two};
    ch_from_traces(
        &dimension.into(),
        &[One, Two, Three, Four, Five, Six].map(curvature_trace),
    )
}

pub(super) fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn pontryagin_classes() -> (
    CharacteristicPolynomial,
    CharacteristicPolynomial,
    CharacteristicPolynomial,
) {
    (
        CharacteristicPolynomial::invariant(Invariant::P1),
        CharacteristicPolynomial::invariant(Invariant::P2),
        CharacteristicPolynomial::invariant(Invariant::P3),
    )
}

fn form_degree(monomial: &[Invariant]) -> u8 {
    monomial.iter().map(|invariant| invariant.degree()).sum()
}
