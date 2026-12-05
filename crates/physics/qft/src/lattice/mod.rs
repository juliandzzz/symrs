//! Exact Haar integration and strong-coupling series on the hypercubic lattice.

use thiserror::Error;

mod combinatorics;
mod orthogonal;
mod rational_function;
mod unitary;
mod wilson;

pub use orthogonal::{
    orthogonal_haar_moment, orthogonal_weingarten, orthogonal_weingarten_at,
    orthogonal_zonal_spherical,
};
pub use rational_function::DimensionRational;
pub use unitary::{
    BalancedLink, independent_link_moment, unitary_weingarten, unitary_weingarten_at,
};
pub use wilson::{CreutzSeries, WilsonLattice, WilsonSeries};

/// Highest supported order: number of unitary entries of each orientation, or half the
/// number of orthogonal entries.
pub const MAX_WEINGARTEN_ORDER: usize = 6;

/// Zero-based `(row, column)` indices of a fundamental matrix entry.
pub type MatrixEntry = (usize, usize);

/// Invalid input or an expansion outside this module's supported range.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LatticeError {
    #[error("group dimension must be positive")]
    ZeroDimension,
    #[error("group index {index} is out of bounds for dimension {dimension}")]
    IndexOutOfBounds { index: usize, dimension: usize },
    #[error("cycle lengths and partition parts must be positive")]
    ZeroPart,
    #[error("Weingarten order exceeds {MAX_WEINGARTEN_ORDER}")]
    WeingartenOrder,
    #[error("partition size {partition} differs from coset size {coset}")]
    MismatchedPartition { partition: usize, coset: usize },
    #[error(
        "balanced integration requires equal counts, got {entries} entries and {conjugates} conjugates"
    )]
    Unbalanced { entries: usize, conjugates: usize },
    #[error("Wilson action requires SU(N) with N at least two")]
    WilsonColors,
    #[error("a planar Wilson loop needs at least two lattice dimensions")]
    WilsonLatticeDimension,
    #[error("Wilson series relative order {requested} exceeds {limit} in this lattice dimension")]
    WilsonOrder { requested: usize, limit: usize },
    #[error("rectangular area does not fit in usize")]
    AreaOverflow,
    #[error("Creutz ratio requires positive side lengths")]
    CreutzDimensions,
}

fn checked_cycle_type(lengths: &[usize]) -> Result<Vec<usize>, LatticeError> {
    let mut total = 0usize;
    for &length in lengths {
        if length == 0 {
            return Err(LatticeError::ZeroPart);
        }
        total = total
            .checked_add(length)
            .ok_or(LatticeError::WeingartenOrder)?;
        check_order(total)?;
    }
    let mut sorted = lengths.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    Ok(sorted)
}

fn check_order(order: usize) -> Result<(), LatticeError> {
    if order > MAX_WEINGARTEN_ORDER {
        return Err(LatticeError::WeingartenOrder);
    }
    Ok(())
}

fn check_dimension(dimension: usize) -> Result<(), LatticeError> {
    if dimension == 0 {
        return Err(LatticeError::ZeroDimension);
    }
    Ok(())
}

fn check_entries<'a>(
    dimension: usize,
    entries: impl IntoIterator<Item = &'a MatrixEntry>,
) -> Result<(), LatticeError> {
    for &(row, col) in entries {
        let index = row.max(col);
        if index >= dimension {
            return Err(LatticeError::IndexOutOfBounds { index, dimension });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::*;

    #[test]
    fn symbolic_unitary_entry_benchmarks() {
        let one = BalancedLink::new(&[(0, 0)], &[(0, 0)])
            .unwrap()
            .symbolic_moment();
        let fourth = BalancedLink::new(&[(0, 0), (0, 0)], &[(0, 0), (0, 0)])
            .unwrap()
            .symbolic_moment();
        let row = BalancedLink::new(&[(0, 0), (0, 1)], &[(0, 0), (0, 1)])
            .unwrap()
            .symbolic_moment();
        let exchange = BalancedLink::new(&[(0, 0), (1, 1)], &[(0, 1), (1, 0)])
            .unwrap()
            .symbolic_moment();
        assert_eq!(one.numerator(), &[q(1, 1)]);
        assert_eq!(one.denominator(), &[q(0, 1), q(1, 1)]);
        assert_eq!(fourth.numerator(), &[q(2, 1)]);
        assert_eq!(row.numerator(), &[q(1, 1)]);
        assert_eq!(fourth.denominator(), &[q(0, 1), q(1, 1), q(1, 1)]);
        assert_eq!(row.denominator(), fourth.denominator());
        assert_eq!(exchange.numerator(), &[q(-1, 1)]);
        assert_eq!(
            exchange.denominator(),
            &[q(0, 1), q(-1, 1), q(0, 1), q(1, 1)]
        );
        assert_eq!(fourth.evaluate(1), Some(q(1, 1)));
        assert_eq!(exchange.evaluate(1), None);
    }

    #[test]
    fn balanced_unitary_row_contractions_hold_in_singular_dimensions() {
        for n in 1..=5 {
            for i in 0..n {
                let row_norm = (0..n)
                    .map(|j| {
                        BalancedLink::new(&[(i, j)], &[(i, j)])
                            .unwrap()
                            .moment(n)
                            .unwrap()
                    })
                    .sum::<BigRational>();
                assert_eq!(row_norm, q(1, 1));
            }
            for i in 0..n {
                // E|U00|^4 (U_i U_0†) = δ_i0 E|U00|^4.
                let contraction = (0..n)
                    .map(|j| {
                        BalancedLink::new(&[(0, 0), (0, 0), (i, j)], &[(0, 0), (0, 0), (0, j)])
                            .unwrap()
                            .moment(n)
                            .unwrap()
                    })
                    .sum::<BigRational>();
                let d = i64::try_from(n).unwrap();
                assert_eq!(
                    contraction,
                    if i == 0 { q(2, d * (d + 1)) } else { q(0, 1) }
                );
            }
        }
        assert_eq!(unitary_weingarten_at(&[3], 1).unwrap(), q(1, 36));
        assert_eq!(unitary_weingarten_at(&[1, 1, 1], 1).unwrap(), q(1, 36));
    }

    #[test]
    fn leading_large_dimension_factorization_is_not_finite_dimension_independence() {
        let moment = BalancedLink::new(&[(0, 0), (1, 1)], &[(0, 0), (1, 1)])
            .unwrap()
            .symbolic_moment();
        // 1/(N²−1) has the same leading coefficient as (1/N)(1/N) but a nonzero covariance.
        assert_eq!(moment.numerator(), &[q(1, 1)]);
        assert_eq!(moment.denominator(), &[q(-1, 1), q(0, 1), q(1, 1)]);
        for n in [2, 3, 10, 100] {
            assert_eq!(
                moment.evaluate(n).unwrap() - q(1, n * n),
                q(1, n * n * (n * n - 1))
            );
        }
        let a = [(0, 0)];
        let b = [(1, 1)];
        let links = [
            BalancedLink::new(&a, &a).unwrap(),
            BalancedLink::new(&b, &b).unwrap(),
        ];
        assert_eq!(independent_link_moment(3, &links).unwrap(), q(1, 9));
        assert_eq!(independent_link_moment(3, &[]).unwrap(), q(1, 1));
    }

    #[test]
    fn unitary_weingarten_inverts_the_order_six_gram_algebra() {
        use super::combinatorics::{cycle_type, partitions, permutations};
        let n = 6;
        let d = 7;
        let permutations = permutations(n);
        let partitions = partitions(n);
        let values = partitions
            .iter()
            .map(|class| {
                let symbolic = unitary_weingarten(class).unwrap().evaluate(d).unwrap();
                assert_eq!(symbolic, unitary_weingarten_at(class, d).unwrap());
                (class.clone(), symbolic)
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        for cycle in partitions {
            let representative = permutations
                .iter()
                .find(|p| cycle_type(n, |i| p[i]) == cycle)
                .unwrap();
            let result = permutations
                .iter()
                .map(|p| {
                    // Homogeneity reduces checking the S_n Gram inverse to one row, one output per conjugacy class.
                    let gram = (0..cycle_type(n, |i| p[i]).len())
                        .map(|_| BigInt::from(d))
                        .product::<BigInt>();
                    // Summing over p or its inverse gives the same Gram coefficient.
                    &values[&cycle_type(n, |i| p[representative[i]])] * gram
                })
                .sum::<BigRational>();
            assert_eq!(
                result,
                BigRational::from_integer(i64::from(cycle.len() == n).into())
            );
        }
    }

    #[test]
    fn orthogonal_pairing_and_spherical_normalizations() {
        let same = orthogonal_weingarten(&[1, 1]).unwrap();
        let different = orthogonal_weingarten(&[2]).unwrap();
        for n in [2, 3, 5, 10] {
            let den = n * (n - 1) * (n + 2);
            assert_eq!(same.evaluate(n), Some(q(n + 1, den)));
            assert_eq!(different.evaluate(n), Some(q(-1, den)));
        }
        assert_eq!(orthogonal_zonal_spherical(&[2], &[2]).unwrap(), q(1, 1));
        assert_eq!(
            orthogonal_zonal_spherical(&[1, 1], &[1, 1]).unwrap(),
            q(1, 1)
        );
        assert_eq!(orthogonal_zonal_spherical(&[1, 1], &[2]).unwrap(), q(-1, 2));
        assert_eq!(orthogonal_weingarten_at(&[2], 1).unwrap(), q(1, 9));
        assert_eq!(orthogonal_weingarten_at(&[1, 1], 1).unwrap(), q(1, 9));
        assert_eq!(orthogonal_haar_moment(1, &[(0, 0); 6]).unwrap(), q(1, 1));
        assert_eq!(orthogonal_haar_moment(1, &[(0, 0); 3]).unwrap(), q(0, 1));
        assert_eq!(
            orthogonal_haar_moment(2, &[(0, 0), (0, 1)]).unwrap(),
            q(0, 1)
        );
        assert_eq!(
            orthogonal_haar_moment(3, &[(0, 0), (1, 1), (0, 1), (1, 0)]).unwrap(),
            q(-1, 30)
        );
    }

    #[test]
    fn orthogonal_pairing_gram_inverse_and_pseudoinverse_agree_with_definition() {
        use std::collections::{BTreeMap, BTreeSet};

        let pairings = super::combinatorics::permutations(6)
            .iter()
            .map(|perm| {
                let mut pairs = [(0, 0); 3];
                for (pair, chunk) in pairs.iter_mut().zip(perm.as_chunks::<2>().0) {
                    *pair = (chunk[0].min(chunk[1]), chunk[0].max(chunk[1]));
                }
                pairs.sort_unstable();
                pairs
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let class = |left: &[(usize, usize); 3], right: &[(usize, usize); 3]| {
            let mut component = [0, 1, 2, 3, 4, 5];
            for &(i, j) in left.iter().chain(right) {
                let (source, target) = (component[i], component[j]);
                component
                    .iter_mut()
                    .filter(|label| **label == source)
                    .for_each(|label| *label = target);
            }
            let mut sizes = [0; 6];
            for label in component {
                sizes[label] += 1;
            }
            let mut coset = sizes
                .into_iter()
                .filter(|&size| size != 0)
                .map(|size| size / 2)
                .collect::<Vec<_>>();
            coset.sort_unstable_by(|a, b| b.cmp(a));
            coset
        };
        let size = pairings.len();
        let product = |a: &[Vec<BigRational>], b: &[Vec<BigRational>]| {
            (0..size)
                .map(|i| {
                    (0..size)
                        .map(|j| (0..size).map(|k| &a[i][k] * &b[k][j]).sum())
                        .collect()
                })
                .collect::<Vec<Vec<BigRational>>>()
        };
        for dimension in [2, 3] {
            let weights = [vec![3], vec![2, 1], vec![1, 1, 1]]
                .into_iter()
                .map(|coset| {
                    let coefficient = orthogonal_weingarten_at(&coset, dimension).unwrap();
                    (coset, coefficient)
                })
                .collect::<BTreeMap<_, _>>();
            let gram = pairings
                .iter()
                .map(|left| {
                    pairings
                        .iter()
                        .map(|right| {
                            let value = (0..class(left, right).len())
                                .map(|_| BigInt::from(dimension))
                                .product();
                            BigRational::from_integer(value)
                        })
                        .collect()
                })
                .collect::<Vec<Vec<_>>>();
            let wg = pairings
                .iter()
                .map(|left| {
                    pairings
                        .iter()
                        .map(|right| weights[&class(left, right)].clone())
                        .collect()
                })
                .collect::<Vec<Vec<_>>>();
            let gw = product(&gram, &wg);
            if dimension == 3 {
                for (i, row) in gw.iter().enumerate() {
                    for (j, value) in row.iter().enumerate() {
                        assert_eq!(*value, q(i64::from(i == j), 1));
                    }
                }
            } else {
                assert_eq!(product(&gw, &gram), gram);
                assert_eq!(product(&product(&wg, &gram), &wg), wg);
                for i in 0..size {
                    for j in 0..size {
                        assert_eq!(gw[i][j], gw[j][i]);
                    }
                }
            }
        }
    }

    #[test]
    fn high_order_orthogonal_haar_matches_unit_sphere_moment() {
        // O(N) row is a point on the sphere; normalized Gaussian coordinates give this moment.
        for n in [1, 3, 7] {
            let denominator = (0..6).map(|k| n + 2 * k).product::<i64>();
            let numerator = (0..6).map(|k| 1 + 2 * k).product::<i64>();
            assert_eq!(
                orthogonal_haar_moment(n.try_into().unwrap(), &[(0, 0); 12]).unwrap(),
                q(numerator, denominator)
            );
        }
    }

    #[test]
    fn wilson_and_creutz_apply_su2_self_duality_and_su3_baryons() {
        let su2 = WilsonLattice::new(2, 4).unwrap();
        let su3 = WilsonLattice::new(3, 4).unwrap();
        let su4 = WilsonLattice::new(4, 4).unwrap();
        let su5 = WilsonLattice::new(5, 4).unwrap();
        let r = su2.rectangle(2, 2, 2).unwrap();
        assert_eq!(r.valuation(), 4);
        assert_eq!(r.coefficients(), &[q(1, 256), q(0, 1), q(-1, 1536)]);
        let s = su2.string_tension(2).unwrap();
        assert_eq!(s.leading_scale(), &q(1, 4));
        assert_eq!(s.analytic_coefficients(), &[q(0, 1), q(0, 1), q(1, 24)]);
        assert_eq!(
            su3.rectangle(1, 1, 2).unwrap().coefficients(),
            &[q(1, 18), q(1, 216), q(0, 1)]
        );
        let s = su3.creutz_ratio(2, 1, 2).unwrap();
        assert_eq!(s.leading_scale(), &q(1, 18));
        assert_eq!(s.analytic_coefficients(), &[q(0, 1), q(-1, 12), q(1, 288)]);
        assert_eq!(
            su4.string_tension(2).unwrap().analytic_coefficients(),
            &[q(0, 1), q(0, 1), q(-1, 384)]
        );
        assert_eq!(
            su5.string_tension(2).unwrap().analytic_coefficients(),
            &[q(0, 1), q(0, 1), q(0, 1)]
        );
    }

    #[test]
    fn two_dimensional_area_series_and_creutz_match_exact_su2_single_plaquette_bessel_series() {
        let model = WilsonLattice::new(2, 2).unwrap();
        // With β/N Re Tr, u(β)=I₂(β)/I₁(β) for a single SU(2) plaquette.
        let plaquette = model.rectangle(1, 1, 6).unwrap();
        assert_eq!(
            plaquette.coefficients(),
            &[
                q(1, 4),
                q(0, 1),
                q(-1, 96),
                q(0, 1),
                q(1, 1536),
                q(0, 1),
                q(-1, 23040)
            ]
        );
        let square = model.rectangle(2, 2, 6).unwrap();
        let strip = model.rectangle(2, 1, 6).unwrap();
        assert_eq!(
            square.valuation() + plaquette.valuation() - 2 * strip.valuation(),
            1
        );
        for k in 0..=6 {
            let coefficient = |lhs: &WilsonSeries, rhs: &WilsonSeries| {
                (0..=k)
                    .map(|j| &lhs.coefficients()[j] * &rhs.coefficients()[k - j])
                    .sum::<BigRational>()
            };
            assert_eq!(
                coefficient(&square, &plaquette),
                coefficient(&strip, &model.rectangle(3, 1, 6).unwrap())
            );
        }
        let s = model.creutz_ratio(2, 2, 6).unwrap();
        assert_eq!(s.analytic_coefficients()[4], q(-1, 576));
        assert_eq!(s.analytic_coefficients()[6], q(37, 414_720));
        assert_eq!(
            model.rectangle(0, 3, 2).unwrap().coefficients(),
            &[q(1, 1), q(0, 1), q(0, 1)]
        );
    }

    #[test]
    fn invalid_inputs_are_reported() {
        assert_eq!(unitary_weingarten(&[0]), Err(LatticeError::ZeroPart));
        assert_eq!(
            orthogonal_weingarten(&[usize::MAX, 1]),
            Err(LatticeError::WeingartenOrder)
        );
        assert_eq!(
            unitary_weingarten_at(&[1], 0),
            Err(LatticeError::ZeroDimension)
        );
        assert!(matches!(
            BalancedLink::new(&[(0, 0)], &[]),
            Err(LatticeError::Unbalanced { .. })
        ));
        assert_eq!(
            BalancedLink::new(&[(1, 0)], &[(1, 0)]).unwrap().moment(1),
            Err(LatticeError::IndexOutOfBounds {
                index: 1,
                dimension: 1
            })
        );
        assert!(
            BalancedLink::new(&[], &[])
                .unwrap()
                .moment(2)
                .unwrap()
                .is_one()
        );
        assert!(orthogonal_haar_moment(2, &[]).unwrap().is_one());
        let zero = BalancedLink::new(&[(0, 1)], &[(1, 0)])
            .unwrap()
            .symbolic_moment();
        assert!(zero.evaluate(0).unwrap().is_zero());
        assert_eq!(WilsonLattice::new(1, 4), Err(LatticeError::WilsonColors));
        assert_eq!(
            WilsonLattice::new(2, 1),
            Err(LatticeError::WilsonLatticeDimension)
        );
        let lattice = WilsonLattice::new(3, 4).unwrap();
        assert_eq!(
            lattice.rectangle(2, 2, 3),
            Err(LatticeError::WilsonOrder {
                requested: 3,
                limit: 2
            })
        );
        assert_eq!(
            lattice.rectangle(usize::MAX, 2, 0),
            Err(LatticeError::AreaOverflow)
        );
        assert_eq!(
            lattice.creutz_ratio(0, 1, 0),
            Err(LatticeError::CreutzDimensions)
        );
    }

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
}
