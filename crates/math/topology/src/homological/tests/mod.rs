use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::ideal::commutative::schreyer_resolution;
use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_algebra::rational::univariate::UniPolynomial;
use symrs_core::Symbol;

use crate::TopologyError;
use crate::field::{ExactField, RationalField, Zp64};
use crate::matrix::reduction::rank;

use super::chain::{ChainComplex, ChainMap};
use super::graded::GradedPolynomialModule;
use super::module::{Module, ext, tor};
use super::spectral::{DoubleCell, DoubleComplex};
use super::{IntegerRing, PolynomialRing};

#[test]
fn rejects_nonzero_boundary_square_and_incompatible_chain_map() {
    assert!(matches!(
        ChainComplex::new(IntegerRing, vec![1, 1, 1], vec![z(1, 1, [1]), z(1, 1, [1])]),
        Err(TopologyError::BoundarySquared { degree: 2 })
    ));
    let source = ChainComplex::new(IntegerRing, vec![1, 1], vec![z(1, 1, [4])]).unwrap();
    let target = ChainComplex::new(IntegerRing, vec![1, 1], vec![z(1, 1, [6])]).unwrap();
    assert!(matches!(
        ChainMap::new(&source, &target, vec![z(1, 1, [1]), z(1, 1, [1])]),
        Err(TopologyError::InvalidChainMap { degree: 1 })
    ));
    let invalid = BigRational::new_raw(1.into(), 0.into());
    assert!(matches!(
        ChainComplex::new(
            RationalField,
            vec![1, 1],
            vec![DenseMatrix::new(1, 1, vec![invalid]).unwrap()]
        ),
        Err(TopologyError::InvalidCoefficient)
    ));
}

#[test]
fn cone_sequence_detects_torsion_and_an_actual_connecting_map() {
    let source = ChainComplex::new(IntegerRing, vec![1, 1], vec![z(1, 1, [4])]).unwrap();
    let target = ChainComplex::new(IntegerRing, vec![1, 1], vec![z(1, 1, [6])]).unwrap();
    let map = ChainMap::new(&source, &target, vec![z(1, 1, [3]), z(1, 1, [2])]).unwrap();
    assert_eq!(map.induced(0).unwrap().matrix(), &z(1, 1, [3]));
    let cone = map.mapping_cone().unwrap();
    assert_eq!(
        cone.homology(0).unwrap().module().invariant_factors(),
        &[BigInt::from(3)]
    );
    assert_eq!(
        cone.homology(1).unwrap().module().invariant_factors(),
        &[BigInt::from(2)]
    );
    let sequence = map.cone_sequence().unwrap();
    assert!(sequence.is_exact().unwrap());
    assert_eq!(sequence.degrees()[1].connecting.matrix(), &z(1, 1, [2]));
}

#[test]
fn exactness_is_not_just_comparison_of_ranks() {
    let line = ChainComplex::new(IntegerRing, vec![1], vec![]).unwrap();
    let zero = ChainComplex::new(IntegerRing, vec![], vec![]).unwrap();
    let twice = ChainMap::new(&line, &line, vec![z(1, 1, [2])])
        .unwrap()
        .induced(0)
        .unwrap();
    let collapse = ChainMap::new(&line, &zero, vec![z(0, 1, [])])
        .unwrap()
        .induced(0)
        .unwrap();
    assert!(!twice.is_exact_at(&collapse).unwrap());
}

#[test]
fn prime_field_uses_normalized_residues_and_noncoordinate_cycles() {
    let field = Zp64::new(5).unwrap();
    let chain = ChainComplex::new(
        field,
        vec![2, 3, 1],
        vec![
            DenseMatrix::new(2, 3, vec![5, 2, 1, 0, 4, 2]).unwrap(),
            DenseMatrix::new(3, 1, vec![1, 1, 3]).unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(chain.homology(0).unwrap().module().free_rank(), 1);
    assert_eq!(chain.homology(1).unwrap().module().free_rank(), 1);
    assert_eq!(chain.homology(2).unwrap().module().free_rank(), 0);
    let identity = (0..chain.degree_count())
        .map(|degree| {
            let n = chain.dimension(degree);
            crate::matrix::matrix(n, n, |r, c| u64::from(r == c)).unwrap()
        })
        .collect();
    let map = ChainMap::new(&chain, &chain, identity).unwrap();
    assert_eq!(map.induced(1).unwrap().matrix().as_slice(), &[1]);
    assert!(map.cone_sequence().unwrap().is_exact().unwrap());
    let other = ChainComplex::new(Zp64::new(7).unwrap(), Vec::new(), Vec::new()).unwrap();
    assert!(matches!(
        ChainMap::new(&chain, &other, Vec::new()),
        Err(TopologyError::IncompatibleCoefficients)
    ));
}

#[test]
fn ext_and_tor_compute_pid_invariant_factors() {
    let z4 = Module::from_presentation(IntegerRing, &z(1, 1, [4])).unwrap();
    let z6 = Module::from_presentation(IntegerRing, &z(1, 1, [6])).unwrap();
    let free = Module::from_presentation(IntegerRing, &z(1, 0, [])).unwrap();
    assert_eq!(ext(1, &z4, &free).unwrap(), z4);
    assert_eq!(
        tor(1, &z4, &z6).unwrap().invariant_factors(),
        &[BigInt::from(2)]
    );
    assert_eq!(
        ext(0, &z4, &z6).unwrap().invariant_factors(),
        &[BigInt::from(2)]
    );
    assert_eq!(tor(1, &z4, &free).unwrap().generators(), 0);
    assert_eq!(ext(2, &z4, &z6).unwrap().generators(), 0);

    let x2 = UniPolynomial::monomial(2, BigRational::one());
    let x3 = UniPolynomial::monomial(3, BigRational::one());
    let first = DenseMatrix::new(1, 1, vec![x2]).unwrap();
    let second = DenseMatrix::new(1, 1, vec![x3]).unwrap();
    let a = Module::from_presentation(PolynomialRing, &first).unwrap();
    let b = Module::from_presentation(PolynomialRing, &second).unwrap();
    assert_eq!(ext(1, &a, &b).unwrap(), a);
    assert_eq!(tor(1, &a, &b).unwrap(), a);
    let chain = ChainComplex::new(PolynomialRing, vec![1, 1], vec![first]).unwrap();
    let x = DenseMatrix::new(1, 1, vec![UniPolynomial::monomial(1, BigRational::one())]).unwrap();
    let map = ChainMap::new(&chain, &chain, vec![x.clone(), x.clone()]).unwrap();
    assert_eq!(map.induced(0).unwrap().matrix(), &x);
    assert!(map.cone_sequence().unwrap().is_exact().unwrap());
}

#[test]
fn schreyer_resolution_preserves_internal_shifts() {
    let x = Symbol::new("x");
    let x3 = UniPolynomial::monomial(3, BigRational::one());
    let resolution = schreyer_resolution(&[x3.to_polynomial(&x)], &[x]).unwrap();
    let graded = GradedPolynomialModule::from_schreyer(&resolution, 8).unwrap();
    assert_eq!(graded.shifts(), &[vec![0], vec![3]]);
    assert_eq!(graded.classify().unwrap().invariant_factors(), &[x3]);
    let dimensions = (-1..=4)
        .map(|d| graded.hilbert_function(d).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(dimensions, [0, 1, 1, 1, 0, 0]);
    assert!(matches!(
        GradedPolynomialModule::from_schreyer(&resolution, 1),
        Err(TopologyError::SizeOverflow)
    ));
    let nonhomogeneous = UniPolynomial::from_coefficients([BigRational::one(), BigRational::one()]);
    assert!(matches!(
        GradedPolynomialModule::new(
            vec![0],
            vec![1],
            DenseMatrix::new(1, 1, vec![nonhomogeneous]).unwrap()
        ),
        Err(TopologyError::InvalidGrading)
    ));
}

#[test]
fn mayer_vietoris_two_arcs_detects_circle_and_boundary_class() {
    // The overlap is two endpoints; each arc has a single interval edge.
    let overlap = ChainComplex::new(IntegerRing, vec![2], vec![]).unwrap();
    let arcs = ChainComplex::new(
        IntegerRing,
        vec![4, 2],
        vec![z(4, 2, [-1, 0, 1, 0, 0, -1, 0, 1])],
    )
    .unwrap();
    let inclusions = ChainMap::new(
        &overlap,
        &arcs,
        vec![z(4, 2, [1, 0, 0, 1, -1, 0, 0, -1]), z(2, 0, [])],
    )
    .unwrap();
    let sequence = inclusions.cone_sequence().unwrap();
    assert!(sequence.is_exact().unwrap());
    assert_eq!(sequence.degrees()[0].inclusion.target().free_rank(), 1);
    let boundary = &sequence.degrees()[1].connecting;
    assert_eq!(boundary.source().free_rank(), 1);
    let endpoints = boundary.matrix().as_slice();
    assert!(endpoints[0].is_one() || endpoints[1].is_one());
    assert!((&endpoints[0] + &endpoints[1]).is_zero());
}

#[test]
fn spectral_sequence_computes_nonzero_d2_after_zero_d1() {
    spectral_example(RationalField);
    spectral_example(Zp64::new(2).unwrap());
}

#[test]
fn rejects_noncommuting_double_square() {
    let field = RationalField;
    let mut columns = zigzag(field);
    columns[0][1].vertical = DenseMatrix::new(1, 1, vec![BigRational::one()]).unwrap();
    assert!(matches!(
        DoubleComplex::new(field, columns),
        Err(TopologyError::InvalidDoubleComplex { p: 1, q: 1 })
    ));
}

#[test]
fn oversized_zero_extent_field_inputs_return_shape_errors() {
    let chain = ChainComplex::new(RationalField, vec![usize::MAX], vec![]).unwrap();
    assert!(matches!(
        chain.homology(0),
        Err(TopologyError::MatrixShape(_))
    ));

    let horizontal = DenseMatrix::new(0, usize::MAX, Vec::new()).unwrap();
    let columns = vec![vec![DoubleCell {
        vertical: horizontal.clone(),
        horizontal,
    }]];
    let double = DoubleComplex::new(RationalField, columns).unwrap();
    assert!(matches!(double.page(0), Err(TopologyError::MatrixShape(_))));
}

#[test]
fn pages_beyond_convergence_keep_the_same_boundary_cutoff() {
    let horizontal = DenseMatrix::new(0, 1, Vec::new()).unwrap();
    let column = vec![
        DoubleCell {
            horizontal: horizontal.clone(),
            vertical: horizontal.clone(),
        },
        DoubleCell {
            horizontal,
            vertical: DenseMatrix::new(1, 1, vec![BigRational::one()]).unwrap(),
        },
    ];
    let double = DoubleComplex::new(RationalField, vec![vec![], vec![], column]).unwrap();
    assert_eq!(double.page(1).unwrap().dimension(2, 0), 0);
    assert_eq!(double.page(usize::MAX).unwrap().dimension(2, 0), 0);
}

fn spectral_example<F: ExactField>(field: F) {
    let double = DoubleComplex::new(field, zigzag(field)).unwrap();
    let pages = double.spectral_sequence().unwrap();
    assert_eq!(
        pages.iter().map(|p| p.number()).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    assert_eq!(
        pages[0].term(1, 1).unwrap().differential.as_slice(),
        &[field.sub(&field.zero(), &field.one())]
    );
    assert_eq!(pages[1].term(2, 0).unwrap().differential.rows(), 0);
    let d2 = pages[2].term(2, 0).unwrap();
    assert_eq!(d2.target, Some((0, 1)));
    assert_eq!(d2.differential.as_slice(), &[field.one()]);
    for pair in pages.windows(2) {
        for (p, q) in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)] {
            let term = pair[0].term(p, q).unwrap();
            let r = pair[0].number();
            let outgoing = rank(field, &term.differential).unwrap();
            let incoming = (q + 1)
                .checked_sub(r)
                .and_then(|b| pair[0].term(p + r, b))
                .map_or(0, |source| rank(field, &source.differential).unwrap());
            assert_eq!(
                pair[1].dimension(p, q),
                pair[0].dimension(p, q) - outgoing - incoming
            );
        }
    }
    for n in 0..=2 {
        let graded_dimension = (0..=n).map(|p| pages[3].dimension(p, n - p)).sum::<usize>();
        assert_eq!(
            graded_dimension,
            double
                .total_complex()
                .homology(n)
                .unwrap()
                .module()
                .free_rank()
        );
    }
}

fn zigzag<F: ExactField>(field: F) -> Vec<Vec<DoubleCell<F::Scalar>>> {
    let m = |rows, entries: &[i32]| {
        DenseMatrix::new(
            rows,
            1,
            entries
                .iter()
                .map(|&value| field.reduce_integer(&BigInt::from(value)))
                .collect(),
        )
        .unwrap()
    };
    vec![
        vec![
            DoubleCell {
                horizontal: m(0, &[]),
                vertical: m(0, &[]),
            },
            DoubleCell {
                horizontal: m(0, &[]),
                vertical: m(1, &[0]),
            },
        ],
        vec![
            DoubleCell {
                horizontal: m(1, &[0]),
                vertical: m(0, &[]),
            },
            DoubleCell {
                horizontal: m(1, &[1]),
                vertical: m(1, &[1]),
            },
        ],
        vec![DoubleCell {
            horizontal: m(1, &[1]),
            vertical: m(0, &[]),
        }],
    ]
}

fn z<const N: usize>(rows: usize, cols: usize, entries: [i32; N]) -> DenseMatrix<BigInt> {
    DenseMatrix::new(rows, cols, entries.into_iter().map(BigInt::from).collect()).unwrap()
}
