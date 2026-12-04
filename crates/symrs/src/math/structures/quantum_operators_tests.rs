use super::*;

#[test]
fn bosonic_commutator_vacuum_action_and_number_eigenvalue_are_exact() {
    let algebra = QuantumAlgebra::bosonic(1).unwrap();
    let annihilation = algebra.annihilation(0).unwrap();
    let creation = algebra.creation(0).unwrap();
    assert_eq!(
        annihilation.commutator(&creation).unwrap(),
        algebra.identity().unwrap()
    );

    let vacuum = algebra.vacuum().unwrap();
    assert!(annihilation.apply(&vacuum).unwrap().is_zero());

    let n_state = algebra.basis_state([4]).unwrap();
    let number_operator = creation.compose(&annihilation).unwrap();
    let result = number_operator.apply(&n_state).unwrap();
    assert_eq!(result.amplitude(&[4]), Some(&Expr::integer(4)));
}

#[test]
fn fermionic_anticommutator_nilpotence_and_mode_swap_sign_are_exact() {
    let algebra = QuantumAlgebra::fermionic(2).unwrap();
    let annihilation = algebra.annihilation(0).unwrap();
    let creation = algebra.creation(0).unwrap();
    assert_eq!(
        annihilation.anticommutator(&creation).unwrap(),
        algebra.identity().unwrap()
    );
    assert!(annihilation.compose(&annihilation).unwrap().is_zero());
    assert!(creation.compose(&creation).unwrap().is_zero());

    let create_zero = algebra.creation(0).unwrap();
    let create_one = algebra.creation(1).unwrap();
    let zero_then_one = create_zero.compose(&create_one).unwrap();
    let one_then_zero = create_one.compose(&create_zero).unwrap();
    assert!(zero_then_one.add(&one_then_zero).unwrap().is_zero());

    let vacuum = algebra.vacuum().unwrap();
    let positive = zero_then_one.apply(&vacuum).unwrap();
    let negative = one_then_zero.apply(&vacuum).unwrap();
    assert_eq!(positive.amplitude(&[1, 1]), Some(&Expr::integer(1)));
    assert_eq!(negative.amplitude(&[1, 1]), Some(&Expr::integer(-1)));
}

#[test]
fn operator_composition_is_associative_after_normal_reduction() {
    let algebra = QuantumAlgebra::bosonic(1).unwrap();
    let annihilation = algebra.annihilation(0).unwrap();
    let creation = algebra.creation(0).unwrap();
    let lhs = creation
        .compose(&annihilation)
        .unwrap()
        .compose(&creation)
        .unwrap();
    let rhs = creation
        .compose(&annihilation.compose(&creation).unwrap())
        .unwrap();
    assert_eq!(lhs, rhs);
}

#[test]
fn occupation_and_mode_validation_and_limits_are_typed() {
    let fermions = QuantumAlgebra::fermionic(1).unwrap();
    assert!(matches!(
        fermions.basis_state([2]),
        Err(QuantumOperatorError::InvalidFermionOccupation { mode: 0, .. })
    ));
    assert!(matches!(
        fermions.creation(1),
        Err(QuantumOperatorError::InvalidMode { mode: 1, .. })
    ));

    let limits = QuantumLimits {
        max_terms: 0,
        ..QuantumLimits::default()
    };
    let no_terms = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
    assert!(matches!(
        no_terms.identity(),
        Err(QuantumOperatorError::ResourceLimitExceeded {
            resource: QuantumResource::Terms,
            ..
        })
    ));

    let limits = QuantumLimits {
        max_operator_product_pairs: 0,
        ..QuantumLimits::default()
    };
    let no_products = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
    assert!(matches!(
        no_products
            .annihilation(0)
            .unwrap()
            .compose(&no_products.creation(0).unwrap()),
        Err(QuantumOperatorError::ResourceLimitExceeded {
            resource: QuantumResource::OperatorProductPairs,
            ..
        })
    ));

    let limits = QuantumLimits {
        max_occupation: 0,
        ..QuantumLimits::default()
    };
    let empty_occupation_limit =
        QuantumAlgebra::with_limits(QuantumStatistics::Fermionic, 1, limits).unwrap();
    assert!(matches!(
        empty_occupation_limit
            .creation(0)
            .unwrap()
            .apply(&empty_occupation_limit.vacuum().unwrap()),
        Err(QuantumOperatorError::ResourceLimitExceeded {
            resource: QuantumResource::Occupation,
            ..
        })
    ));

    let limits = QuantumLimits {
        max_degree: 1,
        ..QuantumLimits::default()
    };
    let bounded = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
    assert!(matches!(
        bounded
            .annihilation(0)
            .unwrap()
            .compose(&bounded.creation(0).unwrap()),
        Err(QuantumOperatorError::ResourceLimitExceeded {
            resource: QuantumResource::Degree,
            ..
        })
    ));

    let limits = QuantumLimits {
        max_normalization_work: 1,
        ..QuantumLimits::default()
    };
    let bounded = QuantumAlgebra::with_limits(QuantumStatistics::Bosonic, 1, limits).unwrap();
    assert!(matches!(
        bounded
            .annihilation(0)
            .unwrap()
            .compose(&bounded.creation(0).unwrap()),
        Err(QuantumOperatorError::ResourceLimitExceeded {
            resource: QuantumResource::NormalizationWork,
            ..
        })
    ));
}
