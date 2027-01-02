//! Exact Cartan data and finite-dimensional representations of complex simple Lie algebras.

mod representation;
mod root_system;

use std::convert::Infallible;
use symrs_algebra::linear::exact_field::FieldError;
use symrs_core::WorkGuard;
use thiserror::Error;

pub use representation::{Branch, Irrep, RegularEmbedding, WeightSystem, tensor_product};
pub use root_system::{Root, SimpleLieAlgebra, SimpleLieType};

/// Resource ceilings for Weyl orbits and character operations. A decomposition
/// shares its step ceiling across all of its character computations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LieLimits {
    max_weights: usize,
    max_steps: usize,
}

impl LieLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_weights: usize::MAX,
            max_steps: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_weights(mut self, value: usize) -> Self {
        self.max_weights = value;
        self
    }

    #[must_use]
    pub const fn with_max_steps(mut self, value: usize) -> Self {
        self.max_steps = value;
        self
    }

    pub const fn new(max_weights: usize, max_steps: usize) -> Self {
        Self {
            max_weights,
            max_steps,
        }
    }

    fn start(self) -> LieWork {
        LieWork {
            max_weights: self.max_weights,
            steps: WorkGuard::with_limit(Some(self.max_steps)),
        }
    }
}

struct LieWork {
    max_weights: usize,
    steps: WorkGuard,
}

impl LieWork {
    fn check_weights(&self, count: usize) -> Result<(), LieError> {
        if count > self.max_weights {
            return Err(LieError::LimitExceeded("distinct weights"));
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), LieError> {
        self.steps
            .tick()
            .map_err(|error| error.into_error(|_| LieError::LimitExceeded("steps")))
    }
}

impl Default for LieLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum LieError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Linear(FieldError<Infallible>),
    #[error("rank {actual} is below the minimum {minimum} for this Lie family")]
    InvalidRank { actual: usize, minimum: usize },
    #[error("expected {expected} coordinates, got {actual}")]
    CoordinateCount { expected: usize, actual: usize },
    #[error("simple-root index {0} is out of range")]
    InvalidNode(usize),
    #[error("weight arithmetic exceeds the coordinate range")]
    CoordinateOverflow,
    #[error("highest weights require nonnegative Dynkin labels")]
    NonDominantWeight,
    #[error("representations have different source Lie algebras")]
    AlgebraMismatch,
    #[error("invalid regular embedding: {0}")]
    InvalidEmbedding(&'static str),
    #[error("Lie computation exceeded its limit for {0}")]
    LimitExceeded(&'static str),
    #[error("character consistency check failed: {0}")]
    InconsistentCharacter(&'static str),
}

impl From<FieldError<Infallible>> for LieError {
    fn from(error: FieldError<Infallible>) -> Self {
        match error {
            FieldError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Linear(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, ToPrimitive};

    use super::*;
    use SimpleLieType::*;

    #[test]
    fn cancellation_reaches_fixed_embeddings() {
        let token = crate::CancellationToken::new();
        token.cancel();
        let result = crate::with_cancellation(&token, RegularEmbedding::su5_to_sm);
        assert_eq!(
            result.unwrap_err(),
            LieError::Cancelled(crate::Cancelled::requested())
        );
    }

    #[test]
    fn cartan_data_and_adjoint_in_all_families() {
        for (kind, dim, h, dual_h) in [
            (A(1), 3, 2, 2),
            (A(4), 24, 5, 5),
            (B(3), 21, 6, 5),
            (C(3), 21, 6, 4),
            (D(5), 45, 8, 8),
            (G2, 14, 6, 4),
            (F4, 52, 12, 9),
            (E6, 78, 12, 12),
            (E7, 133, 18, 18),
            (E8, 248, 30, 30),
        ] {
            let algebra = SimpleLieAlgebra::new(kind).unwrap();
            assert_eq!(algebra.dimension(), dim, "{kind:?}");
            assert_eq!(algebra.coxeter_number(), h, "{kind:?}");
            assert_eq!(algebra.dual_coxeter_number(), dual_h, "{kind:?}");
            let adjoint = Irrep::adjoint(&algebra);
            assert_eq!(adjoint.dimension(), BigInt::from(dim), "{kind:?}");
            assert_eq!(
                adjoint.dynkin_index(),
                BigRational::from_integer((2 * dual_h).into())
            );
            let character = adjoint.weight_system(LieLimits::default()).unwrap();
            assert_eq!(
                character[&vec![0; algebra.rank()]],
                BigInt::from(algebra.rank())
            );
            for root in algebra
                .positive_roots()
                .iter()
                .cloned()
                .chain(algebra.negative_roots())
            {
                assert_eq!(character[root.dynkin_labels()], BigInt::one());
            }
        }
        assert!(matches!(
            SimpleLieAlgebra::new(A(0)),
            Err(LieError::InvalidRank {
                actual: 0,
                minimum: 1
            })
        ));
        assert!(matches!(
            SimpleLieAlgebra::new(D(3)),
            Err(LieError::InvalidRank {
                actual: 3,
                minimum: 4
            })
        ));
        assert!(SimpleLieAlgebra::new(A(usize::MAX)).is_err());
    }

    #[test]
    fn root_pairings_and_weyl_orbit() {
        let g2 = SimpleLieAlgebra::new(G2).unwrap();
        assert_eq!(g2.cartan_matrix(), &[vec![2, -3], vec![-1, 2]]);
        assert_eq!(g2.dynkin_adjacencies().collect::<Vec<_>>(), vec![(0, 1, 3)]);
        assert_eq!(
            g2.symmetrizer(),
            vec![
                BigRational::new(2.into(), 3.into()),
                BigRational::from_integer(2.into())
            ]
        );
        assert_eq!(
            g2.weyl_orbit(g2.highest_root().dynkin_labels(), LieLimits::default())
                .unwrap()
                .len(),
            6
        );
        let v = [1, 2];
        let s = g2.simple_reflection(&v, 0).unwrap();
        assert_eq!(g2.simple_reflection(&s, 0).unwrap(), v);
        assert_eq!(
            g2.inner_product(&s, &s).unwrap(),
            g2.inner_product(&v, &v).unwrap()
        );
        let e8 = SimpleLieAlgebra::new(E8).unwrap();
        assert_eq!(e8.positive_roots().len() + e8.negative_roots().count(), 240);
        assert_eq!(
            e8.weyl_orbit(e8.highest_root().dynkin_labels(), LieLimits::default())
                .unwrap()
                .len(),
            240
        );
    }

    #[test]
    fn f4_short_root_orbit_has_the_expected_invariant_norm() {
        let algebra = SimpleLieAlgebra::new(F4).unwrap();
        let highest = Irrep::fundamental(&algebra, 3).unwrap();
        let orbit = algebra
            .weyl_orbit(highest.highest_weight(), LieLimits::default())
            .unwrap();
        assert_eq!(orbit.len(), 24);
        let roots: BTreeSet<_> = algebra
            .positive_roots()
            .iter()
            .cloned()
            .chain(algebra.negative_roots())
            .filter_map(|root| {
                let weight = root.dynkin_labels();
                algebra
                    .inner_product(weight, weight)
                    .unwrap()
                    .is_one()
                    .then(|| weight.to_vec())
            })
            .collect();
        assert_eq!(orbit.into_iter().collect::<BTreeSet<_>>(), roots);
    }

    #[test]
    fn b2_fundamental_pairing_is_a_symmetric_gram_matrix() {
        let algebra = SimpleLieAlgebra::new(B(2)).unwrap();
        let basis = [[1, 0], [0, 1]];
        let gram =
            basis.map(|left| basis.map(|right| algebra.inner_product(&left, &right).unwrap()));
        let half = BigRational::new(1.into(), 2.into());
        assert_eq!(
            gram,
            [[BigRational::one(), half.clone()], [half.clone(), half]]
        );
    }

    #[test]
    fn su3_tensor_products() {
        let algebra = SimpleLieAlgebra::new(A(2)).unwrap();
        let three = Irrep::fundamental(&algebra, 0).unwrap();
        let conjugate = Irrep::fundamental(&algebra, 1).unwrap();
        let octet = Irrep::adjoint(&algebra);
        assert_eq!(three.dimension(), BigInt::from(3));
        assert_eq!(
            three.quadratic_casimir(),
            BigRational::new(8.into(), 3.into())
        );
        assert_eq!(
            product(&three, &conjugate),
            BTreeMap::from([(vec![0, 0], 1), (vec![1, 1], 1)])
        );
        assert_eq!(
            product(&octet, &octet),
            BTreeMap::from([
                (vec![2, 2], 1),
                (vec![3, 0], 1),
                (vec![0, 3], 1),
                (vec![1, 1], 2),
                (vec![0, 0], 1),
            ])
        );
    }

    #[test]
    fn spinor_and_g2_tensor_products() {
        let algebra = SimpleLieAlgebra::new(D(5)).unwrap();
        let spinor = Irrep::fundamental(&algebra, 4).unwrap();
        assert_eq!(spinor.dimension(), BigInt::from(16));
        assert_eq!(
            product(&spinor, &spinor),
            BTreeMap::from([
                (vec![1, 0, 0, 0, 0], 1),
                (vec![0, 0, 1, 0, 0], 1),
                (vec![0, 0, 0, 0, 2], 1),
            ])
        );
        let g2 = SimpleLieAlgebra::new(G2).unwrap();
        let seven = Irrep::fundamental(&g2, 0).unwrap();
        assert_eq!(seven.dimension(), BigInt::from(7));
        assert_eq!(
            product(&seven, &seven),
            BTreeMap::from([
                (vec![0, 0], 1),
                (vec![1, 0], 1),
                (vec![0, 1], 1),
                (vec![2, 0], 1),
            ])
        );
    }

    #[test]
    fn regular_branching_preserves_irreps_and_charges() {
        let sm = RegularEmbedding::su5_to_sm().unwrap();
        let five = Irrep::fundamental(sm.source(), 0).unwrap();
        let adjoint = Irrep::adjoint(sm.source());
        assert_eq!(branch_dimensions(&sm, &five), vec![(2, -3), (3, 2)]);
        let branches = sm.branch(&adjoint, LieLimits::default()).unwrap();
        assert_eq!(adjoint.branch(&sm).unwrap(), branches);
        assert_eq!(
            adjoint.tensor_product(&adjoint).unwrap(),
            tensor_product(&adjoint, &adjoint, LieLimits::default()).unwrap()
        );
        assert_eq!(branches.len(), 5);
        assert!(
            branches
                .iter()
                .any(|b| b.charges() == [-5] && b.factors()[0].highest_weight() == [0, 1])
        );
        assert!(
            branches
                .iter()
                .any(|b| b.charges() == [5] && b.factors()[0].highest_weight() == [1, 0])
        );
        let su5 = RegularEmbedding::so10_to_su5().unwrap();
        assert_eq!(
            branch_dimensions(&su5, &Irrep::fundamental(su5.source(), 0).unwrap()),
            vec![(5, -2), (5, 2)]
        );
        let e6 = RegularEmbedding::e6_to_so10().unwrap();
        let twenty_seven = Irrep::fundamental(e6.source(), 0).unwrap();
        assert_eq!(twenty_seven.dimension(), BigInt::from(27));
        assert_eq!(
            branch_dimensions(&e6, &twenty_seven),
            vec![(1, 4), (10, -2), (16, 1)]
        );
    }

    #[test]
    fn weyl_orbit_preserves_cancellation_before_exhaustion() {
        let algebra = SimpleLieAlgebra::new(A(2)).unwrap();
        let limits = LieLimits::unbounded().with_max_steps(0);
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            algebra.weyl_orbit(&[1, 2], limits)
        });
        assert_eq!(
            result,
            Err(LieError::Cancelled(crate::Cancelled::timeout()))
        );
    }

    #[test]
    fn limits_and_invalid_projections_are_errors() {
        let algebra = SimpleLieAlgebra::new(A(2)).unwrap();
        let irrep = Irrep::adjoint(&algebra);
        assert!(matches!(
            irrep.weight_system(LieLimits::new(2, 1000)),
            Err(LieError::LimitExceeded("distinct weights"))
        ));
        assert!(matches!(
            irrep.weight_system(LieLimits::new(1000, 0)),
            Err(LieError::LimitExceeded("steps"))
        ));
        assert!(matches!(
            algebra.weyl_orbit(&[1, 2], LieLimits::new(1000, 3)),
            Err(LieError::LimitExceeded("steps"))
        ));
        assert!(algebra.simple_reflection(&[i64::MIN, 0], 0).is_err());
        assert!(RegularEmbedding::from_projection(&algebra, &[A(1)], vec![vec![2, 0]]).is_err());
        assert!(
            RegularEmbedding::from_projection(&algebra, &[A(1)], vec![vec![1, 0], vec![0, 1]])
                .is_err()
        );
        let nonstandard =
            RegularEmbedding::from_projection(&algebra, &[A(1)], vec![vec![1, 1], vec![1, -1]])
                .unwrap();
        assert_eq!(
            branch_dimensions(&nonstandard, &Irrep::fundamental(&algebra, 0).unwrap()),
            vec![(1, -2), (2, 1)]
        );
    }

    #[test]
    fn orthogonal_stabilizer_restricts_adjoint_and_spinor() {
        let source = SimpleLieAlgebra::new(D(4)).unwrap();
        let target = SimpleLieAlgebra::new(B(3)).unwrap();
        assert!(
            RegularEmbedding::from_projection(
                &source,
                &[B(3)],
                vec![vec![1, 0, 0, 0], vec![0, 1, 0, 0], vec![0, 0, 1, 1]]
            )
            .is_err()
        );
        let restrict = |irrep: Irrep| {
            irrep
                .branch_orthogonal_stabilizer(LieLimits::default())
                .unwrap()
                .into_iter()
                .map(|branch| {
                    assert!(branch.charges().is_empty());
                    assert!(branch.multiplicity().is_one());
                    assert_eq!(branch.factors()[0].algebra(), &target);
                    (
                        branch.factors()[0].highest_weight().to_vec(),
                        branch.dimension().to_usize().unwrap(),
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        assert_eq!(
            restrict(Irrep::adjoint(&source)),
            BTreeMap::from([(vec![0, 1, 0], 21), (vec![1, 0, 0], 7)])
        );
        for node in [2, 3] {
            assert_eq!(
                restrict(Irrep::fundamental(&source, node).unwrap()),
                BTreeMap::from([(vec![0, 0, 1], 8)])
            );
        }
    }

    #[test]
    fn minuscule_half_spin_character_is_its_weyl_orbit() {
        let algebra = SimpleLieAlgebra::new(D(17)).unwrap();
        let spinor = Irrep::fundamental(&algebra, 16).unwrap();
        let weights = spinor.weight_system(LieLimits::default()).unwrap();
        assert_eq!(weights.len(), 65_536);
        for signs in 0u32..1 << 17 {
            if signs.count_ones() % 2 != 0 {
                continue;
            }
            let coordinates: Vec<_> = (0..17)
                .map(|i| 1 - 2 * i64::from((signs >> i) & 1))
                .collect();
            let mut labels: Vec<_> = coordinates.windows(2).map(|w| (w[0] - w[1]) / 2).collect();
            labels.push((coordinates[15] + coordinates[16]) / 2);
            assert!(weights[&labels].is_one());
        }
        assert_eq!(
            spinor.weight_system(LieLimits::new(100, 10_000)),
            Err(LieError::LimitExceeded("distinct weights"))
        );
    }

    #[test]
    fn rank_one_tensor_product_widens_highest_labels() {
        let algebra = SimpleLieAlgebra::new(A(1)).unwrap();
        let n = i64::from(u32::MAX);
        let big = Irrep::new(&algebra, vec![n]).unwrap();
        let small = Irrep::fundamental(&algebra, 0).unwrap();
        assert_eq!(
            product(&big, &small),
            BTreeMap::from([(vec![n - 1], 1), (vec![n + 1], 1)])
        );
        let max = Irrep::new(&algebra, vec![i64::MAX]).unwrap();
        assert_eq!(max.dimension(), BigInt::from(i64::MAX) + 1);
        assert_eq!(
            max.tensor_product(&small),
            Err(LieError::CoordinateOverflow)
        );
        assert_eq!(
            Irrep::new(&algebra, vec![-1]),
            Err(LieError::NonDominantWeight)
        );
    }

    #[test]
    fn square_decompositions_respect_exchange_symmetry() {
        let algebra = SimpleLieAlgebra::new(G2).unwrap();
        let vector = Irrep::fundamental(&algebra, 0).unwrap();
        let dimensions = |terms: Vec<(Irrep, usize)>| {
            terms
                .into_iter()
                .map(|(irrep, copies)| {
                    assert_eq!(copies, 1);
                    irrep.dimension().to_usize().unwrap()
                })
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(
            dimensions(vector.symmetric_square(LieLimits::default()).unwrap()),
            BTreeSet::from([1, 27])
        );
        assert_eq!(
            dimensions(vector.exterior_square(LieLimits::default()).unwrap()),
            BTreeSet::from([7, 14])
        );
        let trivial = Irrep::new(&algebra, vec![0; 2]).unwrap();
        assert!(
            trivial
                .exterior_square(LieLimits::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn opposition_exchanges_e6_fundamentals() {
        let algebra = SimpleLieAlgebra::new(E6).unwrap();
        let irrep = Irrep::fundamental(&algebra, 0).unwrap();
        let dual = irrep.dual(LieLimits::default()).unwrap();
        assert_eq!(dual, Irrep::fundamental(&algebra, 5).unwrap());
        assert_eq!(dual.dual(LieLimits::default()).unwrap(), irrep);
    }

    fn product(a: &Irrep, b: &Irrep) -> BTreeMap<Vec<i64>, usize> {
        tensor_product(a, b, LieLimits::default())
            .unwrap()
            .into_iter()
            .map(|(irrep, copies)| (irrep.highest_weight().to_vec(), copies))
            .collect()
    }

    fn branch_dimensions(embedding: &RegularEmbedding, irrep: &Irrep) -> Vec<(usize, i64)> {
        let mut signatures: Vec<_> = embedding
            .branch(irrep, LieLimits::default())
            .unwrap()
            .iter()
            .map(|branch| {
                assert!(branch.multiplicity().is_one());
                (branch.dimension().to_usize().unwrap(), branch.charges()[0])
            })
            .collect();
        signatures.sort_unstable();
        signatures
    }
}
