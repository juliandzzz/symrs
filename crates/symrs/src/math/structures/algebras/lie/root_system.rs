//! Based root systems in Bourbaki node order, with long roots of squared length two.

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use super::{LieError, LieLimits};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimpleLieType {
    A(usize),
    B(usize),
    C(usize),
    D(usize),
    G2,
    F4,
    E6,
    E7,
    E8,
}

/// A validated Cartan type with shared, precomputed root data.
#[derive(Clone, Debug)]
pub struct SimpleLieAlgebra(Arc<RootSystem>);

/// A signed root. Coefficients in the simple-root basis and Dynkin labels use
/// the same node order, but are generally different.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    simple: Vec<i64>,
    labels: Vec<i64>,
    height: i64,
}

impl SimpleLieType {
    pub const fn rank(self) -> usize {
        match self {
            Self::A(n) | Self::B(n) | Self::C(n) | Self::D(n) => n,
            Self::G2 => 2,
            Self::F4 => 4,
            Self::E6 => 6,
            Self::E7 => 7,
            Self::E8 => 8,
        }
    }

    /// B₂ and C₂ are supported (the two node orders of the same Lie type).
    pub fn validate(self) -> Result<(), LieError> {
        let minimum = match self {
            Self::A(_) => 1,
            Self::B(_) | Self::C(_) => 2,
            Self::D(_) => 4,
            _ => 1,
        };
        if self.rank() < minimum {
            return Err(LieError::InvalidRank {
                actual: self.rank(),
                minimum,
            });
        }
        Ok(())
    }
}

impl SimpleLieAlgebra {
    /// Bounds root enumeration and exact matrix inversion; larger types are
    /// mathematically valid but outside this implementation’s resource ceiling.
    pub const MAX_RANK: usize = 32;

    pub fn new(kind: SimpleLieType) -> Result<Self, LieError> {
        kind.validate()?;
        if kind.rank() > Self::MAX_RANK {
            return Err(LieError::LimitExceeded("rank"));
        }
        Ok(Self(Arc::new(RootSystem::build(kind))))
    }

    pub fn kind(&self) -> SimpleLieType {
        self.0.kind
    }
    pub fn rank(&self) -> usize {
        self.kind().rank()
    }

    /// Row i, column j is ⟨αᵢ∨, αⱼ⟩.
    pub fn cartan_matrix(&self) -> &[Vec<i64>] {
        &self.0.cartan
    }

    pub fn inverse_cartan_matrix(&self) -> &[Vec<BigRational>] {
        &self.0.inverse
    }

    /// Squared lengths of simple roots, normalized to 2 on long roots.
    pub fn symmetrizer(&self) -> Vec<BigRational> {
        self.0
            .lengths
            .iter()
            .map(|&d| BigRational::new((2 * d).into(), self.0.long_length.into()))
            .collect()
    }

    /// Edges `(i, j, bond_count)` with `i < j`; the arrow points to the shorter root.
    pub fn dynkin_adjacencies(&self) -> impl Iterator<Item = (usize, usize, i64)> + '_ {
        self.0.cartan.iter().enumerate().flat_map(move |(i, row)| {
            row.iter()
                .enumerate()
                .skip(i + 1)
                .filter(|&(_, &a)| a != 0)
                .map(move |(j, &a)| (i, j, a * self.0.cartan[j][i]))
        })
    }

    pub fn coxeter_number(&self) -> usize {
        usize::try_from(self.highest_root().height + 1).expect("positive root height")
    }

    pub fn dual_coxeter_number(&self) -> usize {
        let weighted_height: i64 = self
            .highest_root()
            .simple
            .iter()
            .zip(&self.0.lengths)
            .map(|(&coefficient, &d)| coefficient * d)
            .sum();
        usize::try_from(1 + weighted_height / self.0.long_length).expect("positive coroot height")
    }

    pub fn dimension(&self) -> usize {
        self.rank() + 2 * self.positive_roots().len()
    }
    pub fn positive_roots(&self) -> &[Root] {
        &self.0.positive
    }
    pub fn negative_roots(&self) -> impl Iterator<Item = Root> + '_ {
        self.positive_roots().iter().map(Root::opposite)
    }
    pub fn highest_root(&self) -> &Root {
        self.0.positive.last().expect("nonempty root system")
    }
    pub fn weyl_vector(&self) -> Vec<i64> {
        vec![1; self.rank()]
    }

    pub fn simple_reflection(&self, weight: &[i64], node: usize) -> Result<Vec<i64>, LieError> {
        self.check_coordinates(weight)?;
        let mut reflected = weight.to_vec();
        self.reflect_in_place(&mut reflected, node)?;
        Ok(reflected)
    }

    /// Invariant weight pairing in Dynkin coordinates; long roots have norm 2.
    pub fn inner_product(&self, left: &[i64], right: &[i64]) -> Result<BigRational, LieError> {
        self.check_coordinates(left)?;
        self.check_coordinates(right)?;
        Ok(self.pair_weights(left, right.iter().copied()))
    }

    pub(super) fn pair_weights<T: Into<BigInt>>(
        &self,
        left: &[i64],
        right: impl IntoIterator<Item = T>,
    ) -> BigRational {
        let right: Vec<BigInt> = right.into_iter().map(Into::into).collect();
        let scaled = self
            .0
            .inverse
            .iter()
            .zip(&self.0.lengths)
            .zip(left)
            .map(|((row, &d), &a)| {
                let coordinate: BigRational =
                    row.iter().zip(&right).map(|(entry, b)| entry * b).sum();
                coordinate * (BigInt::from(a) * d)
            })
            .sum::<BigRational>();
        scaled / BigInt::from(self.0.long_length)
    }

    /// Pairing on weights induced by the unnormalized Killing form on the algebra.
    pub fn killing_inner_product(
        &self,
        left: &[i64],
        right: &[i64],
    ) -> Result<BigRational, LieError> {
        Ok(self.inner_product(left, right)? / BigInt::from(2 * self.dual_coxeter_number()))
    }

    pub fn weyl_orbit(
        &self,
        weight: &[i64],
        mut limits: LieLimits,
    ) -> Result<Vec<Vec<i64>>, LieError> {
        self.compute_weyl_orbit(weight, &mut limits)
    }

    pub(super) fn compute_weyl_orbit(
        &self,
        weight: &[i64],
        limits: &mut LieLimits,
    ) -> Result<Vec<Vec<i64>>, LieError> {
        self.check_coordinates(weight)?;
        limits.step()?;
        limits.check_weights(1)?;
        let mut queue = VecDeque::from([weight.to_vec()]);
        let mut orbit = BTreeSet::from([weight.to_vec()]);
        while let Some(current) = queue.pop_front() {
            for (node, &label) in current.iter().enumerate() {
                limits.step()?;
                if label == 0 {
                    continue;
                }
                let mut reflected = current.clone();
                self.reflect_in_place(&mut reflected, node)?;
                if orbit.insert(reflected.clone()) {
                    limits.check_weights(orbit.len())?;
                    queue.push_back(reflected);
                }
            }
        }
        Ok(orbit.into_iter().collect())
    }

    pub(super) fn check_coordinates(&self, coordinates: &[i64]) -> Result<(), LieError> {
        if self.rank() != coordinates.len() {
            return Err(LieError::CoordinateCount {
                expected: self.rank(),
                actual: coordinates.len(),
            });
        }
        Ok(())
    }

    pub(super) fn reflect_in_place(&self, weight: &mut [i64], node: usize) -> Result<(), LieError> {
        let label = i128::from(*weight.get(node).ok_or(LieError::InvalidNode(node))?);
        for (coordinate, row) in weight.iter_mut().zip(&self.0.cartan) {
            *coordinate = i64::try_from(i128::from(*coordinate) - label * i128::from(row[node]))
                .map_err(|_| LieError::CoordinateOverflow)?;
        }
        Ok(())
    }

    pub(super) fn coroot_coordinates(&self, root: &Root) -> Vec<i64> {
        let norm: i64 = root
            .simple
            .iter()
            .zip(&root.labels)
            .zip(&self.0.lengths)
            .map(|((&a, &b), &d)| a * b * d)
            .sum();
        root.simple
            .iter()
            .zip(&self.0.lengths)
            .map(|(&a, &d)| 2 * a * d / norm)
            .collect()
    }

    pub(super) fn scaled_pairing<T: Into<BigInt>>(
        &self,
        simple: &[i64],
        weight: impl IntoIterator<Item = T>,
    ) -> BigInt {
        simple
            .iter()
            .zip(weight)
            .zip(&self.0.lengths)
            .map(|((&a, b), &d)| BigInt::from(a) * b.into() * d)
            .sum()
    }
}

impl PartialEq for SimpleLieAlgebra {
    fn eq(&self, other: &Self) -> bool {
        self.kind() == other.kind()
    }
}
impl Eq for SimpleLieAlgebra {}

impl Root {
    pub fn simple_coordinates(&self) -> &[i64] {
        &self.simple
    }
    pub fn dynkin_labels(&self) -> &[i64] {
        &self.labels
    }
    pub fn height(&self) -> i64 {
        self.height
    }

    fn opposite(&self) -> Self {
        Self {
            simple: self.simple.iter().map(|&x| -x).collect(),
            labels: self.labels.iter().map(|&x| -x).collect(),
            height: -self.height,
        }
    }
}

#[derive(Debug)]
struct RootSystem {
    kind: SimpleLieType,
    cartan: Vec<Vec<i64>>,
    inverse: Vec<Vec<BigRational>>,
    lengths: Vec<i64>,
    long_length: i64,
    positive: Vec<Root>,
}

impl RootSystem {
    fn build(kind: SimpleLieType) -> Self {
        let (cartan, lengths) = cartan_data(kind);
        let long_length = *lengths.iter().max().expect("positive rank");
        let inverse = invert_cartan(&cartan);
        let positive = enumerate_positive_roots(&cartan);
        Self {
            kind,
            cartan,
            inverse,
            lengths,
            long_length,
            positive,
        }
    }
}

fn cartan_data(kind: SimpleLieType) -> (Vec<Vec<i64>>, Vec<i64>) {
    use SimpleLieType::*;
    let rank = kind.rank();
    let mut cartan = vec![vec![0; rank]; rank];
    for (i, row) in cartan.iter_mut().enumerate() {
        row[i] = 2;
    }
    let mut edge = |i: usize, j: usize, a, b| {
        cartan[i][j] = a;
        cartan[j][i] = b;
    };
    let mut lengths = vec![1; rank];
    match kind {
        D(_) => {
            for i in 0..rank - 2 {
                edge(i, i + 1, -1, -1);
            }
            edge(rank - 3, rank - 1, -1, -1);
        }
        E6 | E7 | E8 => {
            edge(0, 2, -1, -1);
            edge(1, 3, -1, -1);
            for i in 2..rank - 1 {
                edge(i, i + 1, -1, -1);
            }
        }
        A(_) | B(_) | C(_) | F4 | G2 => {
            for i in 0..rank - 1 {
                edge(i, i + 1, -1, -1);
            }
            match kind {
                B(_) => {
                    edge(rank - 2, rank - 1, -1, -2);
                    lengths[..rank - 1].fill(2);
                }
                C(_) => {
                    edge(rank - 2, rank - 1, -2, -1);
                    lengths[rank - 1] = 2;
                }
                F4 => {
                    edge(1, 2, -1, -2);
                    lengths[..2].fill(2);
                }
                G2 => {
                    edge(0, 1, -3, -1);
                    lengths[1] = 3;
                }
                _ => {}
            }
        }
    }
    (cartan, lengths)
}

fn invert_cartan(cartan: &[Vec<i64>]) -> Vec<Vec<BigRational>> {
    let n = cartan.len();
    let mut augmented: Vec<Vec<_>> = cartan
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .copied()
                .chain((0..n).map(|j| i64::from(i == j)))
                .map(|x| BigRational::from_integer(x.into()))
                .collect()
        })
        .collect();
    // All principal Cartan minors are positive (diagonal similarity to an SPD matrix).
    for i in 0..n {
        let pivot = augmented[i][i].clone();
        for x in &mut augmented[i][i..] {
            *x /= &pivot;
        }
        let normalized = augmented[i].clone();
        for (j, row) in augmented.iter_mut().enumerate() {
            if j == i || row[i].is_zero() {
                continue;
            }
            let coefficient = row[i].clone();
            for (x, y) in row[i..].iter_mut().zip(&normalized[i..]) {
                *x -= &coefficient * y;
            }
        }
        debug_assert!(augmented[i][i].is_one());
    }
    augmented
        .into_iter()
        .map(|mut row| row.split_off(n))
        .collect()
}

fn enumerate_positive_roots(cartan: &[Vec<i64>]) -> Vec<Root> {
    let n = cartan.len();
    let mut queue: VecDeque<Vec<i64>> = (0..n)
        .map(|i| (0..n).map(|j| i64::from(i == j)).collect())
        .collect();
    let mut seen: BTreeSet<_> = queue.iter().cloned().collect();
    let mut positive = Vec::new();
    while let Some(simple) = queue.pop_front() {
        let labels: Vec<_> = cartan
            .iter()
            .map(|row| row.iter().zip(&simple).map(|(&a, &b)| a * b).sum::<i64>())
            .collect();
        for (node, &label) in labels.iter().enumerate() {
            let mut reflected = simple.clone();
            reflected[node] -= label;
            if reflected[node] >= 0 && seen.insert(reflected.clone()) {
                queue.push_back(reflected);
            }
        }
        positive.push(Root {
            height: simple.iter().sum(),
            simple,
            labels,
        });
    }
    positive.sort_unstable_by(|a, b| (a.height, &a.simple).cmp(&(b.height, &b.simple)));
    positive
}
