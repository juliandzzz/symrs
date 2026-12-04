use symrs_core::ExactConstant;

use super::*;

#[test]
fn form_and_vacuum_use_interleaved_quadratures() {
    let omega = symplectic_form(2).unwrap();
    assert_eq!(
        omega,
        integer_matrix([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])
    );
    let vacuum = Covariance::vacuum(2).unwrap();
    assert_eq!(
        vacuum.matrix(),
        &diagonal(std::array::from_fn::<_, 4, _>(|_| rational(1, 2)))
    );
    assert_eq!(vacuum.uncertainty().unwrap(), PredicateDecision::True);
    assert_eq!(vacuum.purity().unwrap(), Expr::integer(1));
    assert_eq!(
        vacuum.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::Explicit(vec![rational(1, 2); 2])
    );
}

#[test]
fn phase_shift_and_beam_splitter_use_declared_rotation_signs() {
    let angle = scale(1, 2, Expr::exact_constant(ExactConstant::Pi));
    let phase = phase_shift(&angle).unwrap();
    assert_eq!(phase.matrix(), &integer_matrix([[0, -1], [1, 0]]));
    let splitter = beam_splitter(&angle).unwrap();
    assert_eq!(
        splitter.matrix(),
        &integer_matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])
    );
    let source = Covariance::new(diagonal([1, 2, 3, 4].map(Expr::integer))).unwrap();
    let rotated = source.transformed(&splitter).unwrap();
    assert_eq!(rotated.matrix(), &diagonal([3, 4, 1, 2].map(Expr::integer)));
}

#[test]
fn all_symbolic_gates_preserve_the_symplectic_form() {
    let x = Expr::symbol("x");
    for gate in [
        phase_shift(&x).unwrap(),
        beam_splitter(&x).unwrap(),
        single_mode_squeezing(&x).unwrap(),
        two_mode_squeezing(&x).unwrap(),
    ] {
        let omega = symplectic_form(gate.modes()).unwrap();
        let s = gate.matrix();
        let congruence = s.mul(&omega).unwrap().mul(&s.transpose().unwrap()).unwrap();
        for row in 0..omega.rows() {
            for col in 0..omega.columns() {
                let actual = congruence.entry(row, col).unwrap();
                let expected = omega.entry(row, col).unwrap();
                if expected == Expr::integer(-1) {
                    let positive = symrs_core::expand(&negate(actual)).unwrap();
                    assert_eq!(simplify_elementary(&positive).unwrap(), Expr::integer(1));
                } else {
                    assert_eq!(simplify_elementary(&actual).unwrap(), expected);
                }
            }
        }
    }
}

#[test]
fn single_mode_vacuum_squeezes_q_and_antisqueezes_p() {
    let r = Expr::symbol("r");
    let vacuum = Covariance::vacuum(1).unwrap();
    let squeezed = vacuum
        .transformed(&single_mode_squeezing(&r).unwrap())
        .unwrap();
    let q_scale = Expr::apply("exp", [negate(r.clone())]);
    let p_scale = Expr::apply("exp", [r]);
    assert_eq!(
        squeezed.matrix(),
        &diagonal([scale(1, 2, square(&q_scale)), scale(1, 2, square(&p_scale))])
    );
    assert_eq!(
        squeezed.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::Explicit(vec![rational(1, 2)])
    );
    assert_eq!(squeezed.uncertainty().unwrap(), PredicateDecision::True);
    assert_eq!(squeezed.purity().unwrap(), Expr::integer(1));
}

#[test]
fn two_mode_squeezed_vacuum_has_opposite_qq_and_pp_correlations() {
    let r = Expr::symbol("r");
    let squeezed = Covariance::vacuum(2)
        .unwrap()
        .transformed(&two_mode_squeezing(&r).unwrap())
        .unwrap();
    let ch = Expr::apply("cosh", [r.clone()]);
    let sh = Expr::apply("sinh", [r.clone()]);
    let cross = Expr::mul([ch.clone(), sh.clone()]);
    let diagonal = Expr::add([scale(1, 2, square(&ch)), scale(1, 2, square(&sh))]);
    assert_eq!(squeezed.matrix().entry(0, 0).unwrap(), diagonal);
    assert_eq!(squeezed.matrix().entry(0, 2).unwrap(), cross);
    assert_eq!(squeezed.matrix().entry(1, 3).unwrap(), negate(cross));
    assert!(squeezed.matrix().entry(0, 3).unwrap().is_zero());
    assert_eq!(squeezed.uncertainty().unwrap(), PredicateDecision::True);
    assert_eq!(squeezed.purity().unwrap(), Expr::integer(1));
    assert_eq!(
        squeezed.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::Explicit(vec![rational(1, 2); 2])
    );
    assert_eq!(
        tmsv_log_negativity(&r).unwrap(),
        scale(2, 1, Expr::apply("abs", [r]))
    );
    assert_eq!(
        tmsv_log_negativity(&rational(-3, 2)).unwrap(),
        Expr::integer(3)
    );
    assert_eq!(
        tmsv_log_negativity(&Expr::integer(0)).unwrap(),
        Expr::integer(0)
    );
}

#[test]
fn williamson_spectrum_handles_one_mode_with_cross_covariance() {
    let v = Covariance::new(integer_matrix([[1, 1], [1, 3]])).unwrap();
    assert_eq!(
        v.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::Explicit(vec![sqrt(Expr::integer(2)).unwrap()])
    );
    assert_eq!(v.uncertainty().unwrap(), PredicateDecision::True);
    assert_eq!(
        v.purity().unwrap(),
        Expr::pow_rational(Expr::integer(8), BigRational::new((-1).into(), 2.into())).unwrap()
    );
}

#[test]
fn correlated_two_mode_state_and_its_partial_transpose_have_different_spectra() {
    // At r = log(2), cosh(2r)/2 = 17/16 and sinh(2r)/2 = 15/16.
    let state = |pp_correlation| {
        Covariance::new(
            SymbolicExprMatrix::from_rows(
                [
                    [17, 0, 15, 0],
                    [0, 17, 0, pp_correlation],
                    [15, 0, 17, 0],
                    [0, pp_correlation, 0, 17],
                ]
                .map(|row| row.map(|entry| rational(entry, 16)).to_vec())
                .to_vec(),
            )
            .unwrap(),
        )
        .unwrap()
    };
    let v = state(-15);
    assert_eq!(
        v.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::Explicit(vec![rational(1, 2); 2])
    );
    assert_eq!(v.purity().unwrap(), Expr::integer(1));

    let partial = state(15);
    assert_eq!(
        partial.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::Explicit(vec![Expr::integer(2), rational(1, 8)])
    );
    assert_eq!(partial.uncertainty().unwrap(), PredicateDecision::False);
    assert_eq!(
        partial.purity().unwrap_err(),
        GaussianError::NonphysicalCovariance
    );
}

#[test]
fn general_polynomial_preserves_multiplicity_and_uncertainty_boundary() {
    let v = Covariance::new(diagonal([
        Expr::integer(1),
        Expr::integer(1),
        rational(1, 2),
        rational(1, 2),
        Expr::integer(1),
        Expr::integer(1),
    ]))
    .unwrap();
    assert_eq!(
        v.williamson_spectrum().unwrap(),
        WilliamsonSpectrum::SquaredPolynomial(vec![
            Expr::integer(1),
            rational(-9, 4),
            rational(3, 2),
            rational(-1, 4),
        ])
    );
    assert_eq!(v.uncertainty().unwrap(), PredicateDecision::True);
    assert_eq!(v.purity().unwrap(), rational(1, 4));

    // Both the sum and product of the shifted ν² are positive, but the
    // second elementary symmetric polynomial exposes two sub-vacuum modes.
    let v = Covariance::new(diagonal([
        rational(1, 4),
        rational(1, 4),
        rational(1, 3),
        rational(1, 3),
        Expr::integer(1),
        Expr::integer(1),
    ]))
    .unwrap();
    assert_eq!(v.uncertainty().unwrap(), PredicateDecision::False);
}

#[test]
fn uncertainty_rejects_indefinite_or_singular_matrices() {
    for matrix in [
        integer_matrix([[-1, 0], [0, -1]]),
        integer_matrix([[1, 2], [2, 1]]),
        integer_matrix([[1, 1], [1, 1]]),
    ] {
        let v = Covariance::new(matrix).unwrap();
        assert_eq!(v.uncertainty().unwrap(), PredicateDecision::False);
        assert_eq!(
            v.williamson_spectrum().unwrap_err(),
            GaussianError::NonpositiveCovariance
        );
        assert_eq!(
            v.purity().unwrap_err(),
            GaussianError::NonphysicalCovariance
        );
    }
}

#[test]
fn undecided_inequalities_are_unknown_and_guard_symbolic_purity() {
    let x = Expr::symbol("x");
    let v = Covariance::new(diagonal([x.clone(), Expr::integer(1)])).unwrap();
    assert_eq!(v.uncertainty().unwrap(), PredicateDecision::Unknown);
    let physical = DomainCondition::predicate(
        RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
        [Expr::add([x.clone(), rational(-1, 4)])],
    );
    assert!(v.purity().unwrap().domain_conditions().contains(&physical));
    let WilliamsonSpectrum::Explicit(eigenvalues) = v.williamson_spectrum().unwrap() else {
        panic!("expected one explicit eigenvalue");
    };
    assert!(
        eigenvalues[0]
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [x],
            ))
    );
}

#[test]
fn embedded_gate_and_invariant_results_retain_original_domains() {
    let guard = DomainCondition::NonZero(Expr::symbol("x"));
    let guarded_zero = Expr::integer(0).with_domain_condition(guard.clone());
    let embedded = beam_splitter(&guarded_zero)
        .unwrap()
        .embed(3, &[2, 0])
        .unwrap();
    assert_eq!(
        embedded.matrix().domain_conditions(),
        std::slice::from_ref(&guard)
    );
    let v = Covariance::vacuum(3)
        .unwrap()
        .transformed(&embedded)
        .unwrap();
    assert_eq!(v.uncertainty().unwrap(), PredicateDecision::True);
    assert_eq!(
        v.purity().unwrap(),
        Expr::integer(1).with_domain_condition(guard.clone())
    );
    let WilliamsonSpectrum::SquaredPolynomial(coefficients) = v.williamson_spectrum().unwrap()
    else {
        panic!("expected three-mode spectrum polynomial");
    };
    assert!(
        coefficients
            .iter()
            .all(|coefficient| coefficient.domain_conditions().contains(&guard))
    );

    let quarter_turn = scale(1, 2, Expr::exact_constant(ExactConstant::Pi));
    let embedded = beam_splitter(&quarter_turn)
        .unwrap()
        .embed(3, &[2, 0])
        .unwrap();
    assert_eq!(embedded.matrix().entry(4, 0).unwrap(), Expr::integer(1));
    assert_eq!(embedded.matrix().entry(0, 4).unwrap(), Expr::integer(-1));
    assert_eq!(embedded.matrix().entry(2, 2).unwrap(), Expr::integer(1));
}

#[test]
fn invalid_inputs_report_shape_symmetry_realness_and_mode_errors() {
    assert!(matches!(
        Covariance::new(integer_matrix([[1]])),
        Err(GaussianError::CovarianceShape(1, 1))
    ));
    assert!(matches!(
        Covariance::new(integer_matrix([[1, 1], [0, 1]])),
        Err(GaussianError::CovarianceSymmetry(0, 1))
    ));
    assert!(matches!(
        Covariance::new(diagonal([
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
            Expr::integer(1)
        ])),
        Err(GaussianError::NonrealInput)
    ));
    assert!(matches!(
        single_mode_squeezing(&Expr::exact_constant(ExactConstant::ImaginaryUnit)),
        Err(GaussianError::NonrealInput)
    ));
    assert!(matches!(
        Covariance::vacuum(0),
        Err(GaussianError::ModeCount(0))
    ));
    let gate = beam_splitter(&Expr::integer(0)).unwrap();
    assert_eq!(
        gate.embed(3, &[1, 1]).unwrap_err(),
        GaussianError::InvalidEmbedding(2)
    );
    assert_eq!(
        gate.embed(3, &[0, 3]).unwrap_err(),
        GaussianError::InvalidEmbedding(2)
    );
    assert!(matches!(
        Covariance::vacuum(1).unwrap().transformed(&gate),
        Err(GaussianError::ModeMismatch {
            gate: 2,
            covariance: 1
        })
    ));
}

fn integer_matrix<const N: usize>(entries: [[i64; N]; N]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(entries.map(|row| row.map(Expr::integer).to_vec()).to_vec())
        .unwrap()
}

fn diagonal<const N: usize>(values: [Expr; N]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_triplets(
        N,
        N,
        values
            .into_iter()
            .enumerate()
            .map(|(i, value)| (i, i, value)),
    )
    .unwrap()
}
