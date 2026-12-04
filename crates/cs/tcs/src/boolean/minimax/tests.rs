use super::*;

#[test]
fn asymmetric_one_point_function_has_three_exact_approximation_errors() {
    let values = [0, 1, 0, 0].map(|n| BigRational::from_integer(n.into()));
    let limits = TcsLimits::default();
    for (degree, numerator, denominator) in [(0, 1, 2), (1, 1, 4), (2, 0, 1)] {
        let mut proof =
            minimax_walsh_approximation(&values, degree, &limits, Default::default()).unwrap();
        assert_eq!(
            proof.error,
            BigRational::new(numerator.into(), denominator.into())
        );
        assert!(proof.verify(&values, degree, &limits).unwrap());
        if degree == 1 {
            let quarter = BigRational::new(1.into(), 4.into());
            assert_eq!(
                proof.dual_mass,
                [-&quarter, quarter.clone(), quarter.clone(), -&quarter]
            );
        }
        proof.coefficients[0] += BigRational::one();
        assert!(!proof.verify(&values, degree, &limits).unwrap());
    }
}

#[test]
fn rejects_oversized_models_and_malformed_masses() {
    let values = vec![BigRational::one(); 8];
    let limits = TcsLimits {
        max_matrix_entries: 80,
        ..Default::default()
    };
    assert!(matches!(
        minimax_walsh_approximation(&values, 2, &limits, Default::default()),
        Err(TcsError::LimitExceeded(_))
    ));
    let proof = WalshApproximation {
        coefficients: vec![BigRational::one()],
        dual_mass: vec![BigRational::new_raw(1.into(), 0.into()); 8],
        error: BigRational::zero(),
    };
    assert!(matches!(
        proof.verify(&values, 0, &limits),
        Err(TcsError::InvalidInput(_))
    ));
}
