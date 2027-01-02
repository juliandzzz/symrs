//! Tropical (min-plus and max-plus) semiring algebra, polynomials, determinants, eigenvalues, and Newton subdivisions.

mod matrix;
mod polynomial;
mod scalar;

pub use matrix::{
    TropicalAssignment, TropicalEigenspace, TropicalMatrix, TropicalMatrixError,
    TropicalMatrixLimits,
};
pub use polynomial::{
    TropicalBendCell, TropicalPolynomial, TropicalPolynomialError, TropicalPolynomialLimits,
    TropicalTerm,
};
pub use scalar::{Tropical, TropicalMax, TropicalMin};

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use num_rational::BigRational;

    use crate::math::solving::polyhedra::PolyhedronLimits;

    use super::*;

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    fn matrix<const MAX: bool>(n: usize, values: &[Option<i64>]) -> TropicalMatrix<MAX> {
        let entries = values
            .iter()
            .map(|x| x.map_or(Tropical::Infinity, |v| q(v).into()))
            .collect();
        TropicalMatrix::new(n, n, entries, TropicalMatrixLimits::default()).unwrap()
    }

    #[test]
    fn large_tropical_inputs_and_cancellation() {
        const OPEN: TropicalPolynomialLimits = TropicalPolynomialLimits::unbounded();
        let n = 65;
        let entries = (0..n * n)
            .map(|i| (i / n == i % n).then_some(1))
            .collect::<Vec<_>>();
        let a = matrix::<false>(n, &entries);
        assert_eq!(a.permanent().unwrap(), TropicalMin::Finite(q(65)));
        let terms: Vec<_> = (0..65)
            .map(|i| TropicalTerm {
                exponents: vec![i.into(); 9],
                coefficient: q(0),
            })
            .collect();
        assert!(matches!(
            TropicalPolynomial::<false>::new(9, terms.clone(), OPEN.with_max_terms(64)),
            Err(TropicalPolynomialError::TermLimit { .. })
        ));
        let poly = TropicalPolynomial::<false>::new(9, terms, TropicalPolynomialLimits::default())
            .unwrap();
        let point = vec![q(0); 9];
        assert_eq!(poly.evaluate(&point).unwrap().1.len(), 65);
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                a.kleene_star(),
                Err(TropicalMatrixError::Cancelled(_))
            ));
            assert!(matches!(
                a.cycle_mean(),
                Err(TropicalMatrixError::Cancelled(_))
            ));
            assert!(matches!(
                poly.evaluate(&point),
                Err(TropicalPolynomialError::Cancelled(_))
            ));
        });
        assert!(matches!(
            TropicalMatrix::<false>::new(usize::MAX, 2, vec![], TropicalMatrixLimits::unbounded()),
            Err(TropicalMatrixError::Shape(_))
        ));
    }

    #[test]
    fn kleene_star_includes_empty_paths_and_respects_orientation() {
        let edges = [
            None,
            Some(2),
            Some(4),
            None,
            None,
            Some(3),
            None,
            None,
            None,
        ];
        let min = matrix::<false>(3, &edges).kleene_star().unwrap();
        let max = matrix::<true>(3, &edges).kleene_star().unwrap();
        assert_eq!(min.as_dense()[(0, 2)], q(4).into());
        assert_eq!(max.as_dense()[(0, 2)], q(5).into());
        assert_eq!(min.as_dense()[(2, 0)], Tropical::Infinity);
        assert_eq!(max.as_dense()[(1, 1)], Tropical::one());
        assert_eq!(min.multiply(&min).unwrap(), min);
        assert_eq!(max.multiply(&max).unwrap(), max);
        let empty = matrix::<false>(0, &[]);
        assert_eq!(empty.kleene_star().unwrap(), empty);
    }

    #[test]
    fn kleene_star_rejects_only_strictly_improving_cycles() {
        let weights = [None, Some(2), Some(-3), None];
        assert_eq!(
            matrix::<false>(2, &weights).kleene_star(),
            Err(TropicalMatrixError::ImprovingCycle)
        );
        assert!(matrix::<true>(2, &weights).kleene_star().is_ok());
        assert_eq!(
            matrix::<true>(1, &[Some(1)]).kleene_star(),
            Err(TropicalMatrixError::ImprovingCycle)
        );
        let neutral = matrix::<false>(2, &[None, Some(2), Some(-2), None]);
        assert!(neutral.kleene_star().is_ok());
    }

    #[test]
    fn exact_semiring_laws_and_matrix_product() {
        let a: TropicalMin = BigRational::new(1.into(), 3.into()).into();
        let b: TropicalMin = BigRational::new(1.into(), 6.into()).into();
        assert_eq!(&a + &b, b);
        assert_eq!(&a + &TropicalMin::Infinity, a);
        assert_eq!(&a * &TropicalMin::Infinity, TropicalMin::Infinity);
        assert_eq!(&a * &TropicalMin::one(), a);
        assert_eq!(
            &a * &b,
            TropicalMin::Finite(BigRational::new(1.into(), 2.into()))
        );
        let c = TropicalMin::Finite(q(1));
        assert_eq!(&a * &(&b + &c), (&a * &b) + (&a * &c));
        assert_eq!(
            TropicalMax::Finite(q(-1)) + TropicalMax::Finite(q(3)),
            TropicalMax::Finite(q(3))
        );
        let left = matrix::<false>(2, &[Some(0), Some(2), None, Some(1)]);
        let right = matrix::<false>(2, &[Some(3), Some(4), Some(-1), None]);
        assert_eq!(
            left.multiply(&right).unwrap(),
            matrix(2, &[Some(1), Some(4), Some(0), None])
        );
        let right = TropicalMatrix::<false>::new(
            2,
            1,
            vec![q(3).into(), q(-1).into()],
            TropicalMatrixLimits::default(),
        )
        .unwrap();
        assert_eq!(
            left.multiply(&right).unwrap().as_dense().as_slice(),
            &[q(1).into(), q(0).into()]
        );
        assert!(matches!(
            right.permanent(),
            Err(TropicalMatrixError::NonSquare { .. })
        ));
        assert!(matches!(
            right.kleene_star(),
            Err(TropicalMatrixError::NonSquare { .. })
        ));
        assert!(matches!(
            TropicalMatrix::<false>::new(
                2,
                2,
                vec![],
                TropicalMatrixLimits::default().with_max_dimension(1)
            ),
            Err(TropicalMatrixError::DimensionLimit { .. })
        ));
    }

    #[test]
    fn hungarian_agrees_with_permutations_with_missing_and_negative_edges() {
        let permutations = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for mask in 0..(1 << 9) {
            let weights: Vec<_> = (0..9)
                .map(|p| ((mask >> p) & 1 == 1).then_some((p * 7 + mask) % 13 - 6))
                .collect();
            let feasible: Vec<_> = permutations
                .iter()
                .filter_map(|p| (0..3).map(|i| weights[3 * i + p[i]]).sum::<Option<i64>>())
                .collect();
            let min = matrix::<false>(3, &weights);
            let max = matrix::<true>(3, &weights);
            let witness = min.optimal_assignment().unwrap();
            assert_eq!(
                witness.as_ref().map(|a| a.value.clone()),
                feasible.iter().min().copied().map(q)
            );
            if let Some(witness) = witness {
                assert_eq!(
                    witness.columns.iter().copied().collect::<BTreeSet<_>>(),
                    BTreeSet::from([0, 1, 2])
                );
                assert_eq!(
                    q(witness
                        .columns
                        .iter()
                        .enumerate()
                        .map(|(i, j)| weights[3 * i + j].unwrap())
                        .sum()),
                    witness.value
                );
            }
            assert_eq!(
                max.determinant().unwrap().as_finite().cloned(),
                feasible.iter().max().copied().map(q)
            );
        }
        assert_eq!(
            matrix::<false>(0, &[]).permanent().unwrap(),
            TropicalMin::one()
        );
    }

    #[test]
    fn karp_and_eigencolumns_use_exact_cycle_means() {
        let weights = [Some(3), Some(0), Some(1), Some(1)];
        let min = matrix::<false>(2, &weights);
        let max = matrix::<true>(2, &weights);
        let half = BigRational::new(1.into(), 2.into());
        assert_eq!(min.cycle_mean().unwrap(), Some(half.clone()));
        assert_eq!(max.cycle_mean().unwrap(), Some(q(3)));
        let spaces = min.eigenspaces().unwrap();
        assert_eq!(spaces.len(), 1);
        assert_eq!(spaces[0].eigenvalue, half);
        assert_eq!(spaces[0].generators.len(), 2);
        assert_eigenvectors(&min, &spaces);
        assert_eigenvectors(&max, &max.eigenspaces().unwrap());
    }

    #[test]
    fn karp_agrees_with_simple_cycle_enumeration() {
        for mask in 0..(1 << 9) {
            let weights: Vec<Option<i64>> = (0..9)
                .map(|p| ((mask >> p) & 1 == 1).then_some((13 * p + mask) % 17 - 8))
                .collect();
            let weight = |a: usize, b: usize| weights[3 * a + b];
            let mut means = Vec::new();
            for i in 0..3 {
                means.extend(weight(i, i).map(q));
                for j in (i + 1)..3 {
                    if let (Some(a), Some(b)) = (weight(i, j), weight(j, i)) {
                        means.push(BigRational::new((a + b).into(), 2.into()));
                    }
                }
            }
            for (j, k) in [(1, 2), (2, 1)] {
                if let (Some(a), Some(b), Some(c)) = (weight(0, j), weight(j, k), weight(k, 0)) {
                    means.push(BigRational::new((a + b + c).into(), 3.into()));
                }
            }
            assert_eq!(
                matrix::<false>(3, &weights).cycle_mean().unwrap(),
                means.iter().min().cloned()
            );
            assert_eq!(
                matrix::<true>(3, &weights).cycle_mean().unwrap(),
                means.iter().max().cloned()
            );
        }
    }

    #[test]
    fn reducible_spectrum_excludes_nonextremal_ancestor_means() {
        let weights = [
            Some(0),
            Some(5),
            None,
            None,
            Some(2),
            None,
            None,
            None,
            Some(3),
        ];
        let min = matrix::<false>(3, &weights);
        let spaces = min.eigenspaces().unwrap();
        assert_eq!(
            spaces
                .iter()
                .map(|space| space.eigenvalue.clone())
                .collect::<Vec<_>>(),
            [q(0), q(3)]
        );
        assert_eq!(
            spaces[0].generators,
            [vec![q(0).into(), Tropical::Infinity, Tropical::Infinity]]
        );
        assert_eigenvectors(&min, &spaces);
        let acyclic = matrix::<false>(2, &[None, Some(-9), None, None]);
        assert_eq!(acyclic.cycle_mean().unwrap(), None);
        assert!(acyclic.eigenspaces().unwrap().is_empty());
    }

    fn assert_eigenvectors<const MAX: bool>(
        a: &TropicalMatrix<MAX>,
        spaces: &[TropicalEigenspace<MAX>],
    ) {
        for space in spaces {
            for vector in &space.generators {
                let column = TropicalMatrix::new(
                    vector.len(),
                    1,
                    vector.clone(),
                    TropicalMatrixLimits::default(),
                )
                .unwrap();
                let expected: Vec<_> = vector
                    .iter()
                    .map(|x| &Tropical::Finite(space.eigenvalue.clone()) * x)
                    .collect();
                assert_eq!(a.multiply(&column).unwrap().as_dense().as_slice(), expected);
            }
        }
    }

    fn polynomial<const MAX: bool>(terms: &[([i64; 2], i64)]) -> TropicalPolynomial<MAX> {
        let terms = terms
            .iter()
            .map(|&(power, weight)| TropicalTerm {
                exponents: power.into_iter().map(Into::into).collect(),
                coefficient: q(weight),
            })
            .collect();
        TropicalPolynomial::new(2, terms, TropicalPolynomialLimits::default()).unwrap()
    }

    #[test]
    fn tropical_line_has_three_rays_and_one_vertex() {
        let poly = polynomial::<false>(&[([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 0], 9)]);
        let limits = PolyhedronLimits::default();
        assert_eq!(poly.terms().len(), 3);
        assert_eq!(
            poly.evaluate(&[q(0), q(0)]).unwrap(),
            (TropicalMin::one(), vec![0, 1, 2])
        );
        assert_eq!(
            poly.evaluate(&[q(4), q(-2)]).unwrap(),
            (TropicalMin::Finite(q(-2)), vec![1])
        );
        let cells = poly.bend_locus(limits).unwrap();
        assert_eq!(cells.len(), 3);
        assert!(cells.iter().all(|c| c.points == [vec![q(0), q(0)]]
            && c.rays.len() == 1
            && c.lineality.is_empty()));
        assert_eq!(
            cells
                .into_iter()
                .flat_map(|c| c.rays)
                .collect::<BTreeSet<_>>(),
            BTreeSet::from([vec![q(1), q(0)], vec![q(0), q(1)], vec![q(-1), q(-1)]])
        );
        assert_eq!(
            poly.regular_newton_subdivision(limits).unwrap(),
            [vec![0, 1, 2]]
        );
    }

    #[test]
    fn lift_selects_newton_diagonal_and_bounded_bend_edge() {
        let min = polynomial::<false>(&[([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], 1)]);
        let max = polynomial::<true>(&[([0, 0], 0), ([0, 1], 0), ([1, 0], 0), ([1, 1], -1)]);
        let limits = PolyhedronLimits::default();
        let subdivision = [vec![0, 1, 2], vec![1, 2, 3]];
        assert_eq!(min.regular_newton_subdivision(limits).unwrap(), subdivision);
        assert_eq!(max.regular_newton_subdivision(limits).unwrap(), subdivision);
        let cells = min.bend_locus(limits).unwrap();
        let segment = cells.iter().find(|c| c.term_pair == [1, 2]).unwrap();
        assert_eq!(
            segment.points.iter().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from([vec![q(-1), q(-1)], vec![q(0), q(0)]])
        );
        assert!(segment.rays.is_empty());
    }

    #[test]
    fn bend_hyperplane_keeps_lineality_and_ignores_dominated_terms() {
        let poly = polynomial::<false>(&[([0, 0], 0), ([1, 0], 1), ([2, 0], -2)]);
        let limits = PolyhedronLimits::default();
        let cells = poly.bend_locus(limits).unwrap();
        assert_eq!(cells.len(), 1);
        let cell = &cells[0];
        assert_eq!(cell.term_pair, [0, 2]);
        assert_eq!(cell.points[0][0], q(1));
        assert_eq!(cell.lineality.len(), 1);
        assert_eq!(cell.lineality[0][0], q(0));
        assert!(cell.rays.is_empty());
        assert_eq!(
            poly.regular_newton_subdivision(limits).unwrap(),
            [vec![0, 2]]
        );
        assert!(matches!(
            poly.evaluate(&[q(2)]),
            Err(TropicalPolynomialError::PointDimension { .. })
        ));
    }
}
