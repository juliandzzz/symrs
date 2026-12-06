//! Exact free probability and random matrix theory.
//!
//! [`NonCrossingPartition`] provides the refinement lattice, Kreweras
//! complement and incidence Möbius function. [`Moments`] handles exact symbolic
//! moment prefixes, R/S-transforms and convolution for free inputs.
//! [`spectral`] gives the algebraic Cauchy-transform equations; [`risk`]
//! states the ensembles for its ridge and random-feature calculations.

mod lattice;
pub mod risk;
pub mod spectral;
mod transforms;

pub use lattice::{NonCrossingPartition, PartitionError};
pub use transforms::{FormalSeries, Moments, STransformError};

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};
    use symrs::{DomainCondition, Expr};

    use super::{Moments, NonCrossingPartition, PartitionError, STransformError};

    #[test]
    fn enumeration_is_catalan_and_canonical() {
        for (n, expected) in [1, 1, 2, 5, 14, 42, 132, 429, 1430].into_iter().enumerate() {
            let partitions: Vec<_> = NonCrossingPartition::enumerate(n).collect();
            assert_eq!(partitions.len(), expected, "NC({n})");
            assert_eq!(partitions.iter().collect::<HashSet<_>>().len(), expected);
            for partition in partitions {
                let blocks = partition
                    .blocks()
                    .into_iter()
                    .rev()
                    .map(|mut block| {
                        block.reverse();
                        block
                    })
                    .collect::<Vec<_>>();
                assert_eq!(NonCrossingPartition::from_blocks(n, &blocks), Ok(partition));
            }
        }
    }

    #[test]
    fn invalid_inputs_distinguish_bad_covers_from_crossings() {
        let nc = NonCrossingPartition::from_blocks;
        assert_eq!(
            nc(4, &[vec![0, 2], vec![1, 3]]),
            Err(PartitionError::Crossing)
        );
        assert_eq!(
            nc(3, &[vec![0, 2], vec![0, 1]]),
            Err(PartitionError::RepeatedVertex(0))
        );
        assert_eq!(
            nc(3, &[vec![0, 3], vec![1]]),
            Err(PartitionError::VertexOutOfRange(3))
        );
        assert_eq!(nc(3, &[vec![0, 2]]), Err(PartitionError::MissingVertex(1)));
        assert_eq!(nc(1, &[vec![0], vec![]]), Err(PartitionError::EmptyBlock));
        assert_ne!(
            nc(4, &[vec![0, 3], vec![1, 2]]),
            Err(PartitionError::Crossing)
        );
    }

    #[test]
    fn lattice_bounds_and_mobius_recurrence_hold_exhaustively() {
        for n in 0..=5 {
            let partitions = NonCrossingPartition::enumerate(n).collect::<Vec<_>>();
            for p in &partitions {
                let complement = p.kreweras_complement();
                if n > 0 {
                    assert_eq!(p.blocks().len() + complement.blocks().len(), n + 1);
                } else {
                    assert_eq!(&complement, p);
                }
                for q in &partitions {
                    let meet = p.meet(q).unwrap();
                    let join = p.join(q).unwrap();
                    assert!(meet.refines(p) && meet.refines(q));
                    assert!(p.refines(&join) && q.refines(&join));
                    let mut mobius_sum = BigInt::zero();
                    for r in &partitions {
                        if r.refines(p) && r.refines(q) {
                            assert!(r.refines(&meet));
                        }
                        if p.refines(r) && q.refines(r) {
                            assert!(join.refines(r));
                        }
                        if p.refines(r) && r.refines(q) {
                            mobius_sum += p.mobius_to(r);
                        }
                    }
                    assert_eq!(
                        mobius_sum,
                        if p == q {
                            BigInt::one()
                        } else {
                            BigInt::zero()
                        }
                    );
                    if !p.refines(q) {
                        assert!(p.mobius_to(q).is_zero());
                    }
                }
            }
        }
        let empty = NonCrossingPartition::enumerate(0).next().unwrap();
        let singleton = NonCrossingPartition::enumerate(1).next().unwrap();
        assert!(empty.meet(&singleton).is_none());
        assert!(empty.join(&singleton).is_none());
        assert!(empty.mobius_to(&singleton).is_zero());
    }

    #[test]
    fn inversion_matches_direct_incidence_algebra_and_round_trips() {
        let input = [
            rat(1, 2),
            rat(5, 3),
            rat(-4, 7),
            rat(3, 5),
            rat(17, 8),
            rat(1, 12),
        ];
        let moments = Moments::from_coefficients(input.to_vec());
        let cumulants = moments.free_cumulants();
        for n in 1..=input.len() {
            let top = NonCrossingPartition::from_blocks(n, &[(0..n).collect()]).unwrap();
            let expected =
                Expr::add(NonCrossingPartition::enumerate(n).map(|p| {
                    Expr::mul([Expr::integer(p.mobius_to(&top)), block_product(&p, &input)])
                }));
            assert_eq!(cumulants[n - 1], expected, "order {n}");
        }
        assert_eq!(Moments::from_free_cumulants(&cumulants), moments);
        assert_eq!(moments.r_transform().coefficients(), cumulants);
    }

    #[test]
    fn symbolic_transforms_have_correct_coefficients_and_nonzero_conditions() {
        let a = Expr::symbol("a");
        let b = Expr::symbol("b");
        let moments = Moments::from_coefficients(vec![a.clone(), b.clone()]);
        let second_cumulant = Expr::add([
            b.clone(),
            Expr::mul([Expr::integer(-1), a.clone(), a.clone()]),
        ]);
        let r = moments.r_transform();
        assert_eq!(r.coefficients(), &[a.clone(), second_cumulant.clone()]);
        let z = Expr::symbol("z");
        assert_eq!(
            r.truncation_polynomial(&z),
            Expr::add([a.clone(), Expr::mul([z, second_cumulant])])
        );

        let inv_a = Expr::pow(a.clone(), -1).unwrap();
        let s = moments.s_transform().unwrap();
        assert_eq!(s.coefficients()[0], inv_a);
        let second = Expr::add([
            Expr::pow(a.clone(), -1).unwrap(),
            Expr::mul([Expr::integer(-1), b, Expr::pow(a.clone(), -3).unwrap()]),
        ]);
        assert_eq!(s.coefficients()[1], second);
        assert!(
            s.coefficients()[1]
                .domain_conditions()
                .contains(&DomainCondition::NonZero(a))
        );
        assert_eq!(
            Moments::from_coefficients(vec![]).s_transform(),
            Err(STransformError::MissingFirstMoment)
        );
        assert_eq!(
            Moments::from_coefficients(ints(&[0, 1])).s_transform(),
            Err(STransformError::ZeroFirstMoment)
        );
    }

    #[test]
    fn semicircle_and_marchenko_pastur_check_convolution_and_series() {
        let semicircle = Moments::from_free_cumulants(&ints(&[0, 1, 0, 0, 0, 0]));
        let double = semicircle.free_additive_convolution(&semicircle);
        assert_eq!(double.free_cumulants(), ints(&[0, 2, 0, 0, 0, 0]));
        assert_eq!(double.coefficients(), ints(&[0, 2, 0, 8, 0, 40]));

        let aspect = rat(2, 3).as_rational().unwrap().clone();
        let unit_mean_mp = Moments::from_free_cumulants(
            &(0..6)
                .map(|i| Expr::from_normalized_rational(aspect.pow(i)))
                .collect::<Vec<_>>(),
        );
        let s = unit_mean_mp.s_transform().unwrap();
        assert_eq!(
            s.coefficients(),
            (0..6)
                .map(|i| { Expr::from_normalized_rational((-&aspect).pow(i)) })
                .collect::<Vec<_>>()
        );

        let mp_one = Moments::from_free_cumulants(&ints(&[1, 1, 1, 1, 1]));
        let product = mp_one.free_multiplicative_convolution(&mp_one);
        assert_eq!(product.coefficients(), ints(&[1, 3, 12, 55, 273]));
        assert_eq!(
            product.s_transform().unwrap().coefficients(),
            ints(&[1, -2, 3, -4, 5])
        );
        assert_eq!(
            semicircle
                .free_multiplicative_convolution(&mp_one)
                .coefficients(),
            ints(&[0, 1, 0, 4, 0])
        );
    }

    #[test]
    fn polynomial_time_product_matches_kreweras_enumeration() {
        let cumulants = [
            rat(3, 2),
            rat(2, 3),
            rat(-2, 5),
            rat(7, 6),
            rat(5, 3),
            rat(1, 3),
        ];
        let left = Moments::from_free_cumulants(&cumulants);
        let right = Moments::from_coefficients(ints(&[2, 3, 5, 7, 11, 13, 17]));
        let product = left.free_multiplicative_convolution(&right);
        let expected = (1..=cumulants.len())
            .map(|n| {
                Expr::add(NonCrossingPartition::enumerate(n).map(|p| {
                    Expr::mul([
                        block_product(&p, &cumulants),
                        block_product(&p.kreweras_complement(), right.coefficients()),
                    ])
                }))
            })
            .collect::<Vec<_>>();
        assert_eq!(product.coefficients(), expected);
        assert_eq!(right.free_multiplicative_convolution(&left), product);
        let empty = Moments::from_coefficients(vec![]);
        assert_eq!(left.free_multiplicative_convolution(&empty), empty);
    }

    #[test]
    fn ridge_and_spectral_agree_on_marchenko_pastur_normalization() {
        let gamma = Expr::integer(2);
        let penalty = rat(3, 2);
        let one = Expr::integer(1);
        let ridge = super::risk::isotropic_ridge_limit(&gamma, &penalty, &one, &one).unwrap();
        let mp =
            super::spectral::SpectralLaw::marchenko_pastur(BigRational::from_integer(2.into()))
                .unwrap();
        assert_eq!(ridge.stieltjes, rat(1, 2));
        assert_eq!(ridge.stieltjes_derivative, rat(2, 7));
        assert!(
            mp.stieltjes_residual(&(-penalty), &(-ridge.stieltjes))
                .is_zero()
        );
        assert_eq!(ridge.risk.squared_bias, rat(9, 14));
        assert_eq!(ridge.risk.variance, rat(1, 7));
    }

    fn block_product(partition: &NonCrossingPartition, coefficients: &[Expr]) -> Expr {
        Expr::mul(
            partition
                .blocks()
                .into_iter()
                .map(|block| coefficients[block.len() - 1].clone()),
        )
    }

    fn ints(values: &[i64]) -> Vec<Expr> {
        values.iter().copied().map(Expr::integer).collect()
    }

    fn rat(numerator: i64, denominator: i64) -> Expr {
        Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
    }
}
