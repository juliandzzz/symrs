use super::{Gaussian, GaussianTransportError};
use num_rational::BigRational;
use symrs::{AlgebraicRoot, Expr, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixResource};

#[test]
fn noncommuting_covariances_give_optimal_affine_pushforward_and_cost() {
    let a = matrix([[2, 1], [1, 1]]);
    let b = matrix([[5, 7], [7, 10]]);
    assert_ne!(a.mul(&b).unwrap(), b.mul(&a).unwrap());
    let source_mean = vector([1, -2]);
    let source = Gaussian::new(source_mean.clone(), a.clone()).unwrap();
    let target_mean = vector([3, 4]);
    let target = Gaussian::new(target_mean.clone(), b.clone()).unwrap();

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(transport.linear(), &matrix([[1, 1], [1, 2]]));
    assert_eq!(transport.offset(), vector([4, 7]));
    assert_eq!(transport.apply(&source_mean).unwrap(), target_mean);
    assert_eq!(
        transport.apply(&vector([0, 0])).unwrap(),
        transport.offset()
    );
    let linear = transport.linear();
    assert_eq!(
        linear
            .mul(&a)
            .unwrap()
            .mul(&linear.transpose().unwrap())
            .unwrap(),
        b
    );
    let residual = matrix([[0, -1], [-1, -1]]);
    let integrated_displacement = residual
        .mul(&a)
        .unwrap()
        .mul(&residual.transpose().unwrap())
        .unwrap()
        .trace()
        .unwrap();
    assert_eq!(
        transport.squared_cost(),
        &Expr::add([Expr::integer(40), integrated_displacement])
    );
    assert_eq!(transport.squared_cost(), &Expr::integer(46));
    assert_eq!(
        target.transport_to(&source).unwrap().squared_cost(),
        transport.squared_cost()
    );
}

#[test]
fn two_dimensional_transport_keeps_nested_radicals_exact() {
    let source = Gaussian::new(vector([0, 0]), matrix([[2, 1], [1, 2]])).unwrap();
    let target = Gaussian::new(vector([0, 0]), matrix([[2, 0], [0, 1]])).unwrap();
    let delta = Expr::pow_rational(Expr::integer(6), half(1)).unwrap();
    let radicand = Expr::add([
        Expr::integer(6),
        Expr::mul([Expr::integer(2), delta.clone()]),
    ]);
    let denominator = Expr::pow_rational(radicand.clone(), half(-1)).unwrap();
    let off_diagonal = Expr::mul([Expr::rational(-1, 3).unwrap(), delta, denominator]);
    let expected_cost = Expr::add([
        Expr::integer(7),
        Expr::mul([
            Expr::integer(-2),
            Expr::pow_rational(radicand, half(1)).unwrap(),
        ]),
    ]);

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(transport.linear().entry(0, 1).unwrap(), off_diagonal);
    assert_eq!(transport.linear().entry(1, 0).unwrap(), off_diagonal);
    assert_eq!(transport.squared_cost(), &expected_cost);
}

#[test]
fn diagonal_transport_handles_arbitrary_dimension_and_symbolic_means() {
    let a = matrix([[1, 0, 0], [0, 4, 0], [0, 0, 9]]);
    let b = matrix([[4, 0, 0], [0, 1, 0], [0, 0, 9]]);
    let x = Expr::symbol("x");
    let source = Gaussian::new(vec![x.clone(), Expr::integer(0), Expr::integer(0)], a).unwrap();
    let target = Gaussian::new(vector([0, 0, 0]), b).unwrap();

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(transport.linear().entry(0, 0).unwrap(), Expr::integer(2));
    assert_eq!(
        transport.linear().entry(1, 1).unwrap(),
        Expr::rational(1, 2).unwrap()
    );
    assert_eq!(transport.linear().entry(2, 2).unwrap(), Expr::integer(1));
    assert_eq!(transport.linear().stored_entries(), 3);
    assert_eq!(
        transport.squared_cost(),
        &Expr::add([Expr::integer(2), Expr::pow(x, 2).unwrap()])
    );
    assert!(matches!(
        transport.apply(&vector([0, 0])),
        Err(GaussianTransportError::PointDimension {
            actual: 2,
            expected: 3
        })
    ));
}

#[test]
fn diagonal_transport_supports_irrational_scale_and_preserves_input_domains() {
    let source = Gaussian::new(vector([0]), matrix([[1]])).unwrap();
    let target = Gaussian::new(vector([0]), matrix([[2]])).unwrap();
    let guarded_point = Expr::pow(Expr::symbol("p"), 0).unwrap();
    let root_two = Expr::pow_rational(Expr::integer(2), half(1)).unwrap();

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(transport.linear().entry(0, 0).unwrap(), root_two);
    assert_eq!(
        transport.squared_cost(),
        &Expr::add([
            Expr::integer(3),
            Expr::mul([Expr::integer(-2), root_two.clone()])
        ])
    );
    assert_eq!(
        transport
            .apply(std::slice::from_ref(&guarded_point))
            .unwrap(),
        vec![root_two.with_conditions(guarded_point.domain_conditions().iter().cloned())]
    );
}

#[test]
fn rational_root_witness_is_checked_for_positivity_and_pushforward_in_three_dimensions() {
    let a = matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]]);
    let b = matrix([[14, 13, 1], [13, 14, 2], [1, 2, 2]]);
    let source = Gaussian::new(vector([0, 0, 0]), a.clone()).unwrap();
    let target = Gaussian::new(vector([0, 0, 0]), b.clone()).unwrap();
    let linear = matrix([[2, 1, 0], [1, 2, 0], [0, 0, 1]]);
    let negative = matrix([[-2, -1, 0], [-1, -2, 0], [0, 0, -1]]);
    assert_eq!(negative.mul(&a).unwrap().mul(&negative).unwrap(), b);

    let transport = source
        .transport_to_with_witness(&target, linear.clone())
        .unwrap();

    assert_eq!(transport.linear(), &linear);
    assert_eq!(transport.squared_cost(), &Expr::integer(12));
    assert!(matches!(
        source.transport_to_with_witness(&target, negative),
        Err(GaussianTransportError::Matrix(
            SymbolicMatrixError::NotPositiveDefinite
        ))
    ));
    assert!(matches!(
        source.transport_to_with_witness(&target, SymbolicExprMatrix::identity(3).unwrap()),
        Err(GaussianTransportError::InconsistentWitness)
    ));
    assert!(matches!(
        source.transport_to_with_witness(&target, SymbolicExprMatrix::identity(2).unwrap()),
        Err(GaussianTransportError::WitnessShape { .. })
    ));
}

#[test]
fn spectral_transport_handles_repeated_roots_for_noncommuting_covariances() {
    let a = matrix([[2, 1, 0], [1, 1, 0], [0, 0, 1]]);
    let b = matrix([[1, -1, 0], [-1, 6, 4], [0, 4, 5]]);
    assert_ne!(a.mul(&b).unwrap(), b.mul(&a).unwrap());
    let source = Gaussian::new(vector([0, 0, 0]), a.clone()).unwrap();
    let target = Gaussian::new(vector([0, 0, 0]), b.clone()).unwrap();

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(
        transport.linear(),
        &matrix([[1, -1, 0], [-1, 3, 1], [0, 1, 2]])
    );
    assert_eq!(
        transport
            .linear()
            .mul(&a)
            .unwrap()
            .mul(transport.linear())
            .unwrap(),
        b
    );
    assert_eq!(transport.squared_cost(), &Expr::integer(6));
}

#[test]
fn spectral_projectors_interpolate_three_distinct_rational_eigenvalues() {
    let a = matrix([[2, 1, 0], [1, 1, 0], [0, 0, 1]]);
    let b = matrix([[1, -1, 0], [-1, 10, 0], [0, 0, 4]]);
    let source = Gaussian::new(vector([0, 0, 0]), a.clone()).unwrap();
    let target = Gaussian::new(vector([0, 0, 0]), b.clone()).unwrap();

    let transport = source.transport_to(&target).unwrap();

    let expected_map = matrix([[1, -1, 0], [-1, 4, 0], [0, 0, 2]]);
    assert_eq!(transport.linear(), &expected_map);
    assert_eq!(
        transport
            .linear()
            .mul(&a)
            .unwrap()
            .mul(transport.linear())
            .unwrap(),
        b
    );
    assert_eq!(transport.squared_cost(), &Expr::integer(7));
}

#[test]
fn quadratic_factor_of_three_dimensional_spectrum_uses_real_radicals() {
    let a = matrix([[2, 1, 0], [1, 1, 0], [0, 0, 1]]);
    let b = matrix([[1, 0, 0], [0, 1, 0], [0, 0, 4]]);
    let source = Gaussian::new(vector([0, 0, 0]), a).unwrap();
    let target = Gaussian::new(vector([0, 0, 0]), b).unwrap();
    let center = Expr::rational(3, 2).unwrap();
    let radius = Expr::pow_rational(Expr::rational(5, 4).unwrap(), half(1)).unwrap();
    let roots = [Expr::integer(1), Expr::integer(-1)].map(|sign| {
        let eigenvalue = Expr::add([center.clone(), Expr::mul([sign, radius.clone()])]);
        Expr::pow_rational(eigenvalue, half(1)).unwrap()
    });
    let expected = Expr::add([
        Expr::integer(10),
        Expr::mul([
            Expr::integer(-2),
            Expr::add([Expr::integer(2)].into_iter().chain(roots)),
        ]),
    ]);

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(transport.squared_cost(), &expected);
}

#[test]
fn irreducible_cubic_spectrum_uses_certified_real_root_expressions() {
    let a = matrix([[2, 1, 0], [1, 2, 1], [0, 1, 2]]);
    let b = matrix([[1, 0, 0], [0, 2, 0], [0, 0, 3]]);
    let source = Gaussian::new(vector([0, 0, 0]), a).unwrap();
    let target = Gaussian::new(vector([0, 0, 0]), b).unwrap();
    let coefficients = [-24, 36, -12, 1].map(|x| BigRational::from_integer(x.into()));
    let terms = (0..3).map(|index| {
        let root = AlgebraicRoot::new(coefficients.clone(), index)
            .unwrap()
            .to_expr();
        Expr::pow_rational(root, half(1)).unwrap()
    });
    let expected = Expr::add([
        Expr::integer(12),
        Expr::mul([Expr::integer(-2), Expr::add(terms)]),
    ]);

    let transport = source.transport_to(&target).unwrap();

    assert_eq!(transport.squared_cost(), &expected);
    assert_eq!(transport.linear().shape(), (3, 3));
}

#[test]
fn rational_witness_remains_available_beyond_spectral_dimension_limit() {
    let diagonal = (0..7).map(|i| (i, i, Expr::integer(2)));
    let covariance = SymbolicExprMatrix::from_triplets(
        7,
        7,
        diagonal.chain([(0, 1, Expr::integer(1)), (1, 0, Expr::integer(1))]),
    )
    .unwrap();
    let gaussian = Gaussian::new(vector([0; 7]), covariance).unwrap();
    let identity = SymbolicExprMatrix::identity(7).unwrap();

    assert!(matches!(
        gaussian.transport_to(&gaussian),
        Err(GaussianTransportError::Matrix(
            SymbolicMatrixError::ResourceLimit {
                resource: SymbolicMatrixResource::DeterminantDimension,
                ..
            }
        ))
    ));
    let transport = gaussian
        .transport_to_with_witness(&gaussian, identity.clone())
        .unwrap();
    assert_eq!(transport.linear(), &identity);
    assert_eq!(transport.squared_cost(), &Expr::integer(0));
}

#[test]
fn covariance_validation_rejects_bad_shapes_symmetry_and_definiteness() {
    assert!(matches!(
        Gaussian::new(vec![], SymbolicExprMatrix::zeros(0, 0).unwrap()),
        Err(GaussianTransportError::CovarianceShape { .. })
    ));
    assert!(matches!(
        Gaussian::new(vector([0, 0]), matrix([[1, 0]])),
        Err(GaussianTransportError::CovarianceShape { .. })
    ));
    assert!(matches!(
        Gaussian::new(vector([0, 0]), matrix([[1, 1], [0, 1]])),
        Err(GaussianTransportError::Matrix(
            SymbolicMatrixError::NotSymmetric
        ))
    ));
    for invalid in [matrix([[1, 1], [1, 1]]), matrix([[1, 2], [2, 1]])] {
        assert!(matches!(
            Gaussian::new(vector([0, 0]), invalid),
            Err(GaussianTransportError::Matrix(
                SymbolicMatrixError::NotPositiveDefinite
            ))
        ));
    }
    let source = Gaussian::new(vector([0]), matrix([[1]])).unwrap();
    let target = Gaussian::new(vector([0, 0]), matrix([[1, 0], [0, 1]])).unwrap();
    assert!(matches!(
        source.transport_to(&target),
        Err(GaussianTransportError::DimensionMismatch { .. })
    ));
}

#[test]
fn tiny_rational_schur_pivots_are_classified_exactly() {
    let epsilon = Expr::rational(1, 10u128.pow(30)).unwrap();
    let perturbed_covariance = |last: Expr| {
        SymbolicExprMatrix::from_rows(vec![
            vector([1, 1]),
            vec![Expr::integer(1), Expr::add([Expr::integer(1), last])],
        ])
        .unwrap()
    };
    let positive = Gaussian::new(vector([0, 0]), perturbed_covariance(epsilon.clone())).unwrap();
    let negative = Gaussian::new(
        vector([0, 0]),
        perturbed_covariance(Expr::mul([Expr::integer(-1), epsilon])),
    );

    let transport = positive.transport_to(&positive).unwrap();

    assert_eq!(
        transport.linear(),
        &SymbolicExprMatrix::identity(2).unwrap()
    );
    assert_eq!(transport.squared_cost(), &Expr::integer(0));
    assert!(matches!(
        negative,
        Err(GaussianTransportError::Matrix(
            SymbolicMatrixError::NotPositiveDefinite
        ))
    ));
}

#[test]
fn rational_covariance_does_not_accept_symbolic_or_conditional_certificates() {
    let symbol = Expr::symbol("q");
    let conditional_zero = Expr::mul([Expr::integer(0), Expr::pow(symbol.clone(), 0).unwrap()]);
    let symbolic = SymbolicExprMatrix::from_rows(vec![vec![symbol]]).unwrap();
    let conditional = SymbolicExprMatrix::from_triplets(
        1,
        1,
        [(0, 0, Expr::integer(1)), (0, 0, conditional_zero)],
    )
    .unwrap();
    assert_eq!(conditional.entry(0, 0).unwrap(), Expr::integer(1));
    for invalid in [symbolic, conditional] {
        assert!(matches!(
            Gaussian::new(vector([0]), invalid.clone()),
            Err(GaussianTransportError::NonRationalCovariance)
        ));
        let source = Gaussian::new(vector([0]), matrix([[1]])).unwrap();
        assert!(matches!(
            source.transport_to_with_witness(&source, invalid),
            Err(GaussianTransportError::NonRationalWitness)
        ));
    }
}

fn matrix<const R: usize, const C: usize>(rows: [[i32; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows.into_iter().map(vector).collect()).unwrap()
}

fn vector<const N: usize>(values: [i32; N]) -> Vec<Expr> {
    values.into_iter().map(Expr::integer).collect()
}

fn half(numerator: i32) -> BigRational {
    BigRational::new(numerator.into(), 2.into())
}
