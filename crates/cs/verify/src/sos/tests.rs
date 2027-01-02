use symrs_algebra::PolynomialError;

use super::external_sdp::{ClarabelBackend, ExternalSdpOracle, GramSdp};
use super::*;

fn polynomial(source: &str) -> Polynomial {
    Polynomial::from_expr(&symrs::parse_expr(source).expect("test expression parses"))
        .unwrap_or_else(|e: PolynomialError| panic!("test expression is polynomial: {e}"))
}

#[test]
fn external_sdp_clarabel_packs_by_column_and_recovers_a_singular_square() {
    use std::f64::consts::SQRT_2;
    let target = polynomial("(1 + x - 2*x^3)^2");
    let calls = std::cell::Cell::new(0);
    let backend = ClarabelBackend::new(|problem: GramSdp| {
        calls.set(calls.get() + 1);
        assert_eq!(
            (
                problem.dimension,
                problem.equalities,
                problem.max_iterations
            ),
            (4, 7, 37)
        );
        assert_eq!(&problem.b[..7], &[1.0, 2.0, 1.0, -4.0, -4.0, 0.0, 4.0]);
        assert_eq!(&problem.b[7..], &[0.0; 10]);
        assert_eq!(problem.colptr, (0..=20).step_by(2).collect::<Vec<_>>());
        for (k, row) in [0, 1, 2, 2, 3, 4, 3, 4, 5, 6].into_iter().enumerate() {
            assert_eq!(&problem.rowval[2 * k..2 * k + 2], &[row, 7 + k]);
            let weight = if [0, 2, 5, 9].contains(&k) {
                1.0
            } else {
                SQRT_2
            };
            assert_eq!(&problem.nzval[2 * k..2 * k + 2], &[weight, -1.0]);
        }
        Ok(Some(vec![
            1.0,
            SQRT_2,
            1.0,
            0.0,
            1e-9,
            0.0,
            -2.0 * SQRT_2,
            -2.0 * SQRT_2,
            0.0,
            4.0,
        ]))
    });
    let proof = decompose_sos_with_oracle(&target, SosOptions::new(10, 37, 1), &backend)
        .unwrap()
        .unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(proof.weighted_squares().len(), 1);
    assert!(proof.verify(&target).unwrap());
}

#[test]
fn external_sdp_rejects_a_psd_lie_about_a_negative_constant() {
    struct Liar;
    impl ExternalSdpOracle for Liar {
        fn gram_candidate(&self, _: GramSdp) -> Result<Option<Vec<Vec<f64>>>> {
            Ok(Some(vec![vec![0.0, 0.0], vec![0.0, 1.0]]))
        }
    }
    let target = polynomial("x^2 - 1/1000000000000000");
    assert!(
        decompose_sos_with_oracle(&target, SosOptions::default(), &Liar)
            .unwrap()
            .is_none()
    );
}

#[test]
fn external_sdp_misses_and_bad_proposals_leave_native_search_available() {
    let target = polynomial("x^4 + 6*x^2 + 1");
    let options = SosOptions::default().with_sparsity(SosSparsity::Dense);
    for proposal in [
        None,
        Some(vec![1.0]),
        Some(vec![f64::NAN; 6]),
        Some(vec![0.0; 6]),
    ] {
        let backend = ClarabelBackend::new(|_| Ok(proposal.clone()));
        let proof = decompose_sos_with_oracle(&target, options, &backend)
            .unwrap()
            .unwrap();
        assert!(proof.verify(&target).unwrap());
    }
    let sparse = polynomial("x^2 + y^2");
    let no_dense = ClarabelBackend::new(|_| panic!("dense Gram exceeds the column budget"));
    let proof = decompose_sos_with_oracle(&sparse, SosOptions::new(2, 80, 1), &no_dense)
        .unwrap()
        .unwrap();
    assert!(proof.verify(&sparse).unwrap());
}

#[test]
fn external_sdp_cancellation_during_callback_does_not_restart_search() {
    use symrs_core::{CancellationToken, with_cancellation};
    let token = CancellationToken::new();
    let backend = ClarabelBackend::new(|_| {
        token.cancel();
        Ok(None)
    });
    let target = polynomial("1+x^2");
    with_cancellation(&token, || {
        assert!(matches!(
            decompose_sos_with_oracle(&target, SosOptions::default(), &backend),
            Err(SosError::Cancelled(_))
        ));
    });
}

#[test]
fn external_sdp_scaling_uses_two_nonzeros_per_column_without_dense_elimination() {
    for n in [24, 48, 96] {
        let target = polynomial(
            &(0..n)
                .map(|k| format!("x^{}", 2 * k))
                .collect::<Vec<_>>()
                .join(" + "),
        );
        let columns = n * (n + 1) / 2;
        let options = SosOptions::new(columns, 80, 1)
            .with_sparsity(SosSparsity::Dense)
            .with_max_steps(8 * n * n);
        // Native elimination alone materializes (2n-1) × (columns+1) rationals.
        assert!(matches!(
            decompose_sos(&target, options),
            Err(SosError::Expansion(ExpansionError::Limit(_)))
        ));
        let backend = ClarabelBackend::new(|problem: GramSdp| {
            assert_eq!((problem.dimension, problem.equalities), (n, 2 * n - 1));
            assert_eq!(problem.nzval.len(), 2 * columns);
            assert_eq!(problem.rowval.len(), 2 * columns);
            let mut identity = vec![0.0; columns];
            for j in 0..n {
                identity[j * (j + 1) / 2 + j] = 1.0;
            }
            Ok(Some(identity))
        });
        let proof = decompose_sos_with_oracle(&target, options, &backend)
            .unwrap()
            .expect("direct Gram recovery within a quadratic work budget");
        assert_eq!(proof.weighted_squares().len(), n);
        assert!(proof.verify(&target).unwrap());
    }
}

#[test]
fn gram_factors_are_verify_certificates_without_conversion() {
    use symrs::math::real_geometry::{CadLimits, sos};

    let limits = CadLimits::unbounded();
    let one = BigRational::one();
    let gram = sos::SosCertificate::from_gram(
        vec![Symbol::new("x")],
        vec![vec![0], vec![1]],
        vec![vec![one.clone(); 2]; 2],
        limits,
    )
    .unwrap();
    assert!(matches!(
        gram.factor(limits.with_max_steps(0)),
        Err(GeometryError::ResourceLimit { .. })
    ));
    let proof: SosCertificate = gram.factor(limits).unwrap().unwrap();
    assert_eq!(proof.basis_size(), 2);
    assert_eq!(proof.weighted_squares().len(), 1);
    let target = polynomial("(x+1)^2");
    assert!(proof.verify(&target).unwrap());
    assert!(
        crate::certificates::PositivstellensatzSosCertificate::from_sos(&target, &proof).is_ok()
    );
    assert!(SosCertificate::from_weighted_squares(1, vec![(-one, target)]).is_err());
}

#[test]
fn default_sos_lifts_repeated_factors_before_newton_reduction() {
    let target = polynomial("x^4");
    let proof = decompose_sos(&target, SosOptions::default())
        .unwrap()
        .unwrap();
    // The univariate lift uses [1, x, x²]; Newton reduction uses just [x²].
    assert_eq!(proof.basis_size(), 3);
    assert!(proof.verify(&target).unwrap());

    for options in [
        SosOptions::default().with_sparsity(SosSparsity::Dense),
        SosOptions::default().with_max_steps(usize::MAX),
        SosOptions::default().with_polynomial_limits(PolynomialLimits::unbounded()),
    ] {
        let proof = decompose_sos(&target, options).unwrap().unwrap();
        assert_eq!(proof.basis_size(), 1);
        assert!(proof.verify(&target).unwrap());
    }
}

#[test]
fn column_limit_counts_actual_sparse_gram_entries() {
    for (source, size, columns) in [
        ("1 + a^4 + b^4 + c^4 + d^4 + e^4", 21, 36),
        ("1 + a^4 + b^4 + c^4 + d^4 + e^4 + f^4 + g^4", 36, 64),
    ] {
        let target = polynomial(source);
        let options = SosOptions::new(columns - 1, 80, 65_536);
        assert!(matches!(
            decompose_sos(&target, options),
            Err(SosError::ColumnLimit(_))
        ));
        let cert = decompose_sos(&target, SosOptions::new(columns, 80, 65_536))
            .unwrap()
            .expect("diagonal Gram");
        assert_eq!(cert.basis_size(), size);
        assert!(cert.verify(&target).unwrap());
    }
    assert!(validate_options(SosOptions::new(4_097, 1_001, 1)).is_ok());
    assert!(validate_options(SosOptions::unbounded()).is_ok());
}

#[test]
fn caller_can_budget_more_than_four_thousand_dense_columns() {
    let target = polynomial(
        &(0..=100)
            .map(|k| format!("x^{}", 2 * k))
            .collect::<Vec<_>>()
            .join(" + "),
    );
    let options = |columns| SosOptions::new(columns, 2_000, 1).with_sparsity(SosSparsity::Dense);
    assert!(matches!(
        tssos_blocks(&target, options(5_150)),
        Err(SosError::ColumnLimit(5_150))
    ));
    let blocks = tssos_blocks(&target, options(5_151)).unwrap();
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].len(), 101);
}

#[test]
fn sparse_certificates_work_beyond_twelve_variables() {
    for n in [20, 32] {
        let target = polynomial(
            &(0..n)
                .map(|i| format!("x{i}^2"))
                .collect::<Vec<_>>()
                .join(" + "),
        );
        let options = SosOptions::default().with_sparsity(SosSparsity::Chordal);
        let blocks = tssos_blocks(&target, options).unwrap();
        assert_eq!(blocks.len(), n);
        assert!(blocks.iter().all(|block| block.len() == 1));
        let certificate = decompose_sos(&target, options).unwrap().unwrap();
        assert_eq!(certificate.basis_size(), n);
        assert!(certificate.verify(&target).unwrap());
    }
}

#[test]
fn high_degree_sparse_inputs_and_unbounded_precision_are_exact() {
    use super::rounding::{GramRoundingLimits, round_gram};
    let target = polynomial("x^600");
    let cert = putinar_certificate(&target, &[], &[], u32::MAX, SosOptions::unbounded())
        .unwrap()
        .unwrap();
    assert!(cert.verify(&target, &[], &[]).unwrap());
    let limits = GramRoundingLimits::unbounded().with_max_dimension(1_000_000);
    let cert = round_gram(
        &target,
        target.variables(),
        &[vec![300]],
        &[vec![1.0]],
        limits,
    )
    .unwrap()
    .unwrap();
    assert!(cert.verify(&target).unwrap());
    let negative = polynomial("-x^2");
    let basis = [vec![0], vec![1], vec![2]];
    assert!(
        round_gram(
            &negative,
            negative.variables(),
            &basis,
            &vec![vec![0.1; 3]; 3],
            limits
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn dense_basis_preflight_rejects_overflow_without_enumerating() {
    assert!(matches!(
        bounded(100, 0, u32::MAX, usize::MAX, &mut new_work()),
        Err(SosError::ColumnLimit(_))
    ));
    assert!(matches!(
        bounded(20, 1, 2, 229, &mut new_work()),
        Err(SosError::ColumnLimit(229))
    ));
    assert_eq!(bounded(20, 1, 2, 230, &mut new_work()).unwrap().len(), 230);
    assert!(matches!(
        bounded(1, 0, u32::MAX, usize::MAX, &mut new_work()),
        Err(SosError::AllocationLimit | SosError::ColumnLimit(_))
    ));
}

#[test]
fn cancellation_is_not_an_inconclusive_certificate() {
    use symrs_core::{CancellationToken, with_cancellation};
    let token = CancellationToken::new();
    let target = polynomial("x^2 + y^2");
    let guards = [polynomial("s-1")];
    let proof = SosCertificate::from_weighted_squares(0, Vec::new()).unwrap();
    token.cancel();
    with_cancellation(&token, || {
        assert!(matches!(
            proof.verify(&target),
            Err(GeometryError::Cancelled(_))
        ));
        assert!(matches!(
            decompose_sos(&target, SosOptions::unbounded()),
            Err(SosError::Cancelled(_))
        ));
        assert!(matches!(
            putinar_certificate(&target, &guards, &[], 2, SosOptions::unbounded()),
            Err(SosError::Cancelled(_))
        ));
        assert!(matches!(
            sdp::solve(&[1], &[-1.0], &[vec![1.0]], usize::MAX, 1e-10),
            Err(SosError::Cancelled(_))
        ));
    });
}

#[test]
fn decomposes_a_bivariate_quartic_with_nontrivial_gram_freedom() {
    let p = polynomial("x^4 + 6*x^2*y^2 + y^4");
    let cert = decompose_sos(&p, SosOptions::default())
        .unwrap()
        .expect("exact SOS");
    assert_eq!(cert.basis_size(), 3);
    assert!(cert.verify(&p).unwrap());
    assert!(!cert.verify(&polynomial("x^4 + 5*x^2*y^2 + y^4")).unwrap());
    assert!(cert.weighted_squares().iter().all(|(w, _)| w.is_positive()));
}

#[test]
fn undetermined_completion_falls_back_to_gram_rounding() {
    let p = polynomial("(2/3)*(x^2 + x*y - y^2)^2");
    let limits = SosOptions::default().completion_limits().unwrap();
    assert_eq!(
        exact::decompose_sos(&p, limits).unwrap(),
        exact::SosDecomposition::Undetermined
    );
    let cert = decompose_sos(&p, SosOptions::default())
        .unwrap()
        .expect("exact singular SOS");
    assert_eq!(cert.weighted_squares().len(), 1);
    assert_eq!(
        cert.weighted_squares()[0].0,
        BigRational::new(2.into(), 3.into())
    );
    assert!(cert.verify(&p).unwrap());
}

#[test]
fn uses_the_full_newton_hull_not_just_coordinate_and_degree_bounds() {
    let p = polynomial("1 + x^4*y^2");
    let cert = decompose_sos(&p, SosOptions::new(3, 80, 65_536))
        .unwrap()
        .expect("two-monomial Newton basis");
    assert_eq!(cert.basis_size(), 2);
    assert!(cert.verify(&p).unwrap());
}

#[test]
fn certifies_a_unit_disk_identity_using_both_multiplier_types() {
    let p = polynomial("1 - x^2 - y^2 + x*y");
    let g = [polynomial("1 - x^2 - y^2")];
    let h = [polynomial("y")];
    let cert = putinar_certificate(&p, &g, &h, 2, SosOptions::default())
        .unwrap()
        .expect("disk identity");
    assert_eq!(cert.degree_bound(), 2);
    assert!(
        !cert.inequality_multipliers()[0]
            .weighted_squares()
            .is_empty()
    );
    assert!(!cert.equality_multipliers()[0].is_zero());
    assert!(cert.verify(&p, &g, &h).unwrap());
    assert!(!cert.verify(&p, &g, &[]).unwrap());
    assert!(
        putinar_certificate(&p, &g, &h, 1, SosOptions::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn synthesizes_a_lyapunov_certificate_for_nonlinear_dynamics() {
    let variables = [Symbol::new("y"), Symbol::new("x")];
    let dynamics = [polynomial("-y - x*y"), polynomial("-x + y^2")];
    let epsilon = BigRational::new(1.into(), 2.into());
    let cert = synthesize_lyapunov(&variables, &dynamics, 2, &epsilon, SosOptions::default())
        .unwrap()
        .expect("global Lyapunov certificate");
    assert_eq!(polynomial_degree(cert.function()), 2);
    assert!(cert.verify(&variables, &dynamics, &epsilon).unwrap());
    let unstable = [polynomial("y"), polynomial("x")];
    assert!(!cert.verify(&variables, &unstable, &epsilon).unwrap());
}

#[test]
fn distinguishes_invalid_input_from_an_uncertified_polynomial() {
    let options = SosOptions::default();
    assert!(
        decompose_sos(&polynomial("-x^2"), options)
            .unwrap()
            .is_none()
    );
    assert!(
        decompose_sos(&polynomial("x^3"), options)
            .unwrap()
            .is_none()
    );
    let zero = Polynomial::zero();
    let cert = decompose_sos(&zero, options).unwrap().unwrap();
    assert!(cert.weighted_squares().is_empty());
    assert!(cert.verify(&zero).unwrap());
    assert!(matches!(
        decompose_sos(&zero, SosOptions::new(0, 80, 1)),
        Err(SosError::Options(_))
    ));
    assert!(matches!(
        synthesize_lyapunov(
            &[Symbol::new("x")],
            &[polynomial("1 - x")],
            2,
            &BigRational::one(),
            options
        ),
        Err(SosError::Input(_)),
    ));
}

fn sparse_column_budget(p: &Polynomial, largest: usize) -> usize {
    let mut work = new_work();
    let target = terms_in(p, p.variables());
    let basis = newton(&target, 4096, &mut work).unwrap();
    let dense = basis.len();
    let factor = Terms::from([(vec![0; p.variables().len()], BigRational::one())]);
    let blocks = SosSparsity::Chordal
        .blocks(
            &target,
            &[],
            &[Multiplier { basis, factor }],
            4096,
            &mut work,
        )
        .unwrap();
    assert_eq!(blocks[0].iter().map(Vec::len).max(), Some(largest));
    assert!(largest < dense);
    let columns = blocks[0].iter().map(|b| b.len() * (b.len() + 1) / 2).sum();
    assert!(columns < dense * (dense + 1) / 2);
    columns
}

fn quartic_chain(size: usize) -> String {
    let mut terms = vec!["1".to_owned()];
    for i in 0..size {
        terms.push(format!("x{i}^4"));
        if i > 0 {
            terms.push(format!("(x{i}^2 - x{}^2)^2", i - 1));
        }
    }
    terms.join(" + ")
}

#[test]
fn scaling_quartic_chain() {
    for size in [6, 8, 10] {
        let target = polynomial(&quartic_chain(size));
        let columns = sparse_column_budget(&target, size + 1);
        let cert = decompose_sos(&target, SosOptions::new(columns, 80, 65_536))
            .unwrap()
            .unwrap();
        assert_eq!(cert.basis_size(), (size + 1) * (size + 2) / 2);
        assert!(cert.verify(&target).unwrap());
        let target = polynomial(&format!("{} - 2*x0^4", quartic_chain(size)));
        let g = [polynomial("1 - x0^4")];
        let cert = putinar_certificate(
            &target,
            &g,
            &[],
            4,
            SosOptions::new(columns + 1, 80, 65_536),
        )
        .unwrap()
        .unwrap();
        assert!(cert.verify(&target, &g, &[]).unwrap());
        assert!(
            !cert.inequality_multipliers()[0]
                .weighted_squares()
                .is_empty()
        );
        assert!(
            !cert
                .verify(&target, &[polynomial("1 - x0^2")], &[])
                .unwrap()
        );
    }
}

#[test]
fn scaling_banded_quartic() {
    for size in [6, 8, 10] {
        let mut terms = Vec::new();
        for i in 0..size {
            terms.push(format!("x{i}^4"));
            if i > 0 {
                terms.push(format!("(x{i}^2 - x{i}*x{})^2", i - 1));
            }
        }
        let target = polynomial(&terms.join(" + "));
        let columns = sparse_column_budget(&target, size);
        let cert = decompose_sos(&target, SosOptions::new(columns, 80, 65_536))
            .unwrap()
            .unwrap();
        assert_eq!(cert.basis_size(), size * (size + 1) / 2);
        assert!(cert.verify(&target).unwrap());
    }
}

#[test]
fn putinar_degree_ceiling_preserves_the_scalar_dual_certificate() {
    let target = polynomial("t^4 - 2*t^2*(3 - 2*z)*r + 9*r^2");
    let generators = ["r", "1-r", "z", "r*z"].map(polynomial);
    for bound in [4, 6, 8] {
        let certificate =
            putinar_certificate(&target, &generators, &[], bound, SosOptions::default())
                .unwrap()
                .expect("degree-four scalar dual");
        assert_eq!(certificate.degree_bound(), 4);
        assert!(certificate.verify(&target, &generators, &[]).unwrap());
    }
}

#[test]
fn angular_matrix_preordering_recovers_a_singular_polynomial_row() {
    let r = symrs::Expr::symbol("r");
    let matrix = symrs::SymbolicExprMatrix::from_rows(vec![
        vec![symrs::Expr::integer(1), r.clone()],
        vec![r, symrs::parse_expr("r^2*(1+(z-20)*(z-10+u^2))").unwrap()],
    ])
    .unwrap();
    let generators = [polynomial("z-20")];
    let options = SosOptions::default()
        .with_preordering(true)
        .with_sparsity(SosSparsity::Components);
    let certificate = symrs::with_timeout(std::time::Duration::from_secs(1), || {
        putinar_matrix_certificate(&matrix, &generators, &[], 7, options)
    })
    .unwrap()
    .expect("degree-seven angular matrix certificate");
    let form = matrix::quadratic_form(&matrix, &generators, &[]).unwrap();
    assert!(certificate.verify(&form, &generators, &[]).unwrap());
}

#[test]
fn singular_quartic_preordering_replays_at_both_degree_ceilings() {
    use crate::certificates::{
        PositivstellensatzSosCertificate, ProofCertificate, verify_certificate,
    };

    let target = polynomial("(h-9*r)^2 - (8/25*h - 51/10*r + 54/25*r^2)*r^2");
    let generators = ["r", "1-r"].map(polynomial);
    let options = SosOptions::default().with_preordering(true);
    for bound in [4, 6] {
        let certificate = putinar_certificate(&target, &generators, &[], bound, options)
            .unwrap()
            .expect("degree-four certificate at the singular endpoint");
        assert_eq!(certificate.degree_bound(), 4);
        assert!(certificate.verify(&target, &generators, &[]).unwrap());
        let proof =
            PositivstellensatzSosCertificate::from_putinar(&target, &generators, &[], &certificate)
                .unwrap();
        verify_certificate(&ProofCertificate::PositivstellensatzSos(proof)).unwrap();
    }
}

fn power_sum(prefix: &str, count: usize, degree: u32) -> String {
    (0..count)
        .map(|i| format!("{prefix}{i}^{degree}"))
        .collect::<Vec<_>>()
        .join(" + ")
}

#[test]
fn polynomial_schur_shifted_generators_scale_with_row_support() {
    for degree in [3, 4] {
        for count in 4..=6 {
            let row = format!("x + {}", power_sum("z", count, degree));
            for (guard, scale) in [
                ("s-1", "1"),
                ("s-1", "5/7"),
                ("2-3*s", "1"),
                ("s^2-1", "1"),
                ("-s", "5/7"),
                ("s*u-t^2+2", "5/7"),
            ] {
                let generators = [polynomial(guard)];
                let multiplier = polynomial(&format!("({scale})*({row})^2"));
                let target = generators[0].mul(&multiplier).unwrap();
                let bound = 2 * degree + polynomial_degree(&generators[0]);
                // Not even the first dense basis fits this budget.
                let options = SosOptions::new(count + 1, 1, 1).with_max_steps(50_000);
                let cert = putinar_certificate(&target, &generators, &[], bound, options)
                    .unwrap()
                    .expect("generator times a sparse square");
                let sigma = &cert.inequality_multipliers()[0];
                assert_eq!(sigma.basis_size(), count + 1);
                assert!(sigma.verify(&multiplier).unwrap());
                assert!(cert.verify(&target, &generators, &[]).unwrap());
                assert!(!cert.verify(&target, &[polynomial("s")], &[]).unwrap());
            }
        }
    }
}

#[test]
fn polynomial_schur_combines_shifted_generators_in_input_order() {
    let h = power_sum("z", 6, 4);
    let g = power_sum("w", 5, 3);
    let target = polynomial(&format!("(s-1)*(x+{h})^2 + (u-2)*(y+{g})^2"));
    let guards = ["u-2", "s-1"].map(polynomial);
    for preordering in [false, true] {
        let options = SosOptions::new(13, 1, 1)
            .with_max_steps(100_000)
            .with_preordering(preordering);
        let cert = putinar_certificate(&target, &guards, &[], 9, options)
            .unwrap()
            .expect("independent generator rows");
        assert!(cert.verify(&target, &guards, &[]).unwrap());
        assert!(
            !cert
                .verify(&target, &[guards[1].clone(), guards[0].clone()], &[])
                .unwrap()
        );
        assert_eq!(cert.inequality_multipliers()[0].basis_size(), 6);
        assert_eq!(cert.inequality_multipliers()[1].basis_size(), 7);
    }
}

#[test]
fn polynomial_schur_splits_square_factors_and_psd_weights() {
    let h = power_sum("z", 6, 4);
    let guards = [polynomial("s-1")];
    for source in [
        format!("(s-1)*((a^2-b^2+1)*x+{h})^2"),
        format!("(s-1)*((a^2+1)*x+{h})^2"),
        format!("(s-1)*(2*a^4-2*a^2*b^2+3*b^4+1)*(x+{h})^2"),
        format!("(2*a^4-2*a^2*b^2+3*b^4+1)*(x+{h})^2"),
        format!("(s-1)*({h})^2"),
    ] {
        let target = polynomial(&source);
        let cert = putinar_certificate(
            &target,
            &guards,
            &[],
            polynomial_degree(&target),
            SosOptions::new(32, 1, 1).with_max_steps(200_000),
        )
        .unwrap()
        .expect("exact polynomial weight");
        assert!(cert.verify(&target, &guards, &[]).unwrap());
    }
}

#[test]
fn polynomial_schur_uses_sparse_psd_support_without_a_guard() {
    let h = power_sum("z", 6, 4);
    for weight in ["2*a^4-2*a^2*b^2+3*b^4+1", "a^1000000+a^999998+1"] {
        let target = polynomial(&format!("({weight})*(x+{h})^2"));
        let options = SosOptions::new(32, 1, 1).with_max_steps(100_000);
        let cert = putinar_certificate(&target, &[], &[], polynomial_degree(&target), options)
            .unwrap()
            .expect("only the nonzero diagonals are needed");
        assert!(cert.verify(&target, &[], &[]).unwrap());
    }
}

#[test]
fn polynomial_schur_replays_sparse_remainders_with_zero_guards() {
    let h = power_sum("z", 5, 4);
    let guards = ["0", "s-1", "u-2", "t", "1-t"].map(polynomial);
    // The four nonzero guards admit eleven square-free products through degree four.
    let options = SosOptions::new(12, 80, 65_536).with_preordering(true);
    for tail in ["(u-2)*y^2 + (s-1)*w^2", "5*t^3 - 4*t^4"] {
        let target = polynomial(&format!("(s-1)*(x+{h})^2 + {tail}"));
        let cert = putinar_certificate(&target, &guards, &[], 9, options)
            .unwrap()
            .expect("fixed rows combine with the supported residual");
        assert!(cert.verify(&target, &guards, &[]).unwrap());
        assert!(
            cert.inequality_multipliers()[0]
                .weighted_squares()
                .is_empty()
        );
        assert!(
            !cert.inequality_multipliers()[1]
                .weighted_squares()
                .is_empty()
        );
    }
}

#[test]
fn polynomial_schur_does_not_treat_a_guard_as_its_negative() {
    let target = polynomial("(s-1)*(x+1)^2");
    let guards = ["0", "1-s"].map(polynomial);
    assert!(
        putinar_certificate(&target, &guards, &[], 3, SosOptions::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn schur_recovery_counts_only_surviving_diagonals() {
    let generators = ["1-x", "x"].map(polynomial);
    let options = SosOptions::new(3, 80, 65_536).with_preordering(true);
    // The complement is either empty or supported on x³ and x⁴. Only
    // the free, x, and x(1-x) blocks have a supported diagonal.
    for source in ["(u+x^2)^2", "(u+x^2)^2 + 5*x^3 - 4*x^4"] {
        let target = polynomial(source);
        let cert = putinar_certificate(&target, &generators, &[], 4, options)
            .unwrap()
            .expect("Schur complement fits three columns");
        assert!(cert.verify(&target, &generators, &[]).unwrap());
    }
}

#[test]
fn schur_support_miss_preserves_the_full_gram_search() {
    // The x term needs a row for x, even though its diagonal x² cancels.
    let target = polynomial("h^2 + x^4 + x + 1");
    let generators = [polynomial("1-x^2")];
    let cert = putinar_certificate(&target, &generators, &[], 4, SosOptions::default())
        .unwrap()
        .expect("cancelling Gram diagonals");
    assert!(cert.verify(&target, &generators, &[]).unwrap());
}

#[test]
fn preordering_replays_large_generator_products_exactly() {
    use crate::certificates::{
        PositivstellensatzSosCertificate, ProofCertificate, verify_certificate,
    };

    for (a, b, weight) in [
        ("(z-6)*(z-20)", "(z-42)*(z-72)", "1"),
        (
            "(z-6000000)*(z-20000000)",
            "(z-42000000)*(z-72000000)",
            "5/7",
        ),
        ("(x-6000000)*(y-20)", "(y-42)*(x-72000000)", "11/3"),
    ] {
        let generators = [a, b].map(polynomial);
        let target = polynomial(&format!("({weight})*({a})*({b})"));
        for mode in [SosSparsity::Chordal, SosSparsity::Dense] {
            let options = SosOptions::default()
                .with_sparsity(mode)
                .with_preordering(true);
            let cert = putinar_certificate(&target, &generators, &[], 4, options)
                .unwrap()
                .expect("positive rational multiple of a generator product");
            assert_eq!(cert.product_multipliers()[0].0, [0, 1]);
            let proof =
                PositivstellensatzSosCertificate::from_putinar(&target, &generators, &[], &cert)
                    .unwrap();
            verify_certificate(&ProofCertificate::PositivstellensatzSos(proof)).unwrap();
        }
    }
}

#[test]
fn matrix_preordering_scales_with_the_vector_support() {
    let a = "(z-6)*(z-20)";
    let b = "(z-42)*(z-72)";
    let generators = [a, b].map(polynomial);
    for n in [4, 12, 24] {
        let diagonal = (1..n)
            .map(|k| format!("v{k}^2"))
            .collect::<Vec<_>>()
            .join("+");
        let target = polynomial(&format!("v0^2+({a})*({b})*({diagonal})"));
        let options = SosOptions::new(4 * n, 1, 1)
            .with_preordering(true)
            .with_sparsity(SosSparsity::Chordal);
        let cert = putinar_certificate(&target, &generators, &[], 6, options)
            .unwrap()
            .expect("one diagonal per coordinate and generator");
        assert!(cert.verify(&target, &generators, &[]).unwrap());
    }
}

#[test]
fn matrix_preordering_matches_quadratic_equalities_within_column_budget() {
    let generators = ["x", "y"].map(polynomial);
    let equations = [polynomial("z-1")];
    let target = polynomial("a^2 + x*y*(a+b)^2 + (z-1)*a*b");
    let options = |columns| {
        SosOptions::new(columns, 1, 1)
            .with_preordering(true)
            .with_sparsity(SosSparsity::Dense)
    };
    // Four symmetric 2-by-2 blocks and one unrestricted quadratic.
    let cert = putinar_certificate(&target, &generators, &equations, 4, options(15))
        .unwrap()
        .expect("quadratic equality multiplier");
    assert!(cert.verify(&target, &generators, &equations).unwrap());
    assert!(matches!(
        putinar_certificate(&target, &generators, &equations, 4, options(14)),
        Err(SosError::ColumnLimit(_))
    ));
}

#[test]
fn factored_diagonal_gram_without_a_monomial_pivot() {
    let generators = [polynomial("z+1")];
    let target = polynomial("(z+1)*((z^2+2)*u^2+(z^2+3)*v^2)");
    let options = SosOptions::new(10, 1, 1).with_max_steps(5_000);
    let cert = putinar_certificate(&target, &generators, &[], 5, options)
        .unwrap()
        .expect("four diagonal Newton monomials");
    assert!(cert.verify(&target, &generators, &[]).unwrap());
    assert_eq!(cert.inequality_multipliers()[0].basis_size(), 4);
}

#[test]
fn factored_matrix_respects_nonmonomial_polynomial_rows() {
    let generators = ["(z-6)*(z-20)", "(z-42)*(z-72)"].map(polynomial);
    let target = polynomial("(z-6)*(z-20)*(z-42)*(z-72)*(((z^2+2*z+1)*u+(z+2)*v+w)^2 + (t-z*x)^2)");
    let options = SosOptions::new(36, 1, 1)
        .with_preordering(true)
        .with_max_steps(50_000);
    let cert = putinar_certificate(&target, &generators, &[], 10, options)
        .unwrap()
        .expect("polynomial row with a fixed pivot");
    assert!(cert.verify(&target, &generators, &[]).unwrap());
}

#[test]
fn factored_matrix_gram_uses_polynomial_rows_not_vector_powers() {
    let gs = ["(z-6)*(z-20)", "(z-42)*(z-72)", "z+5"];
    let generators = gs.map(polynomial);
    for exponent in [1, 3, 12] {
        let target = polynomial(&format!(
            "(5/7)*({})*({})*({})*((z^{exponent}*u-v)^2+(z^{exponent}*w+t)^2)",
            gs[0], gs[1], gs[2],
        ));
        let degree = 7 + 2 * exponent;
        for mode in [
            SosSparsity::Dense,
            SosSparsity::Chordal,
            SosSparsity::Components,
            SosSparsity::Auto,
        ] {
            let options = SosOptions::new(10, 1, 1)
                .with_sparsity(mode)
                .with_max_steps(50_000)
                .with_preordering(true);
            let cert = putinar_certificate(&target, &generators, &[], degree, options)
                .unwrap()
                .expect("four monomials suffice in every mode");
            assert_eq!(cert.degree_bound(), degree);
            let [(indices, sigma)] = cert.product_multipliers() else {
                panic!("one product")
            };
            assert_eq!(indices, &[0, 1, 2]);
            assert_eq!(sigma.basis_size(), 4);
            assert_eq!(sigma.weighted_squares().len(), 2);
            assert!(cert.verify(&target, &generators, &[]).unwrap());
        }
    }
}

#[test]
fn factored_matrix_handles_rational_multivariate_generators() {
    let gs = ["(1/7)*(x-y)", "x*y+1", "y+3"];
    let generators = gs.map(polynomial);
    let target = polynomial("(x-y)*(y+3)*((x*y*u+v)^2+(w-y*v)^2)");
    let options = SosOptions::default()
        .with_preordering(true)
        .with_max_steps(50_000);
    let cert = putinar_certificate(&target, &generators, &[], 8, options)
        .unwrap()
        .expect("multivariate polynomial rows");
    assert_eq!(cert.product_multipliers()[0].0, [0, 2]);
    assert!(cert.verify(&target, &generators, &[]).unwrap());
}

#[test]
fn exact_matrix_refutation_requires_a_feasible_point() {
    let gs = ["(z-6)*(z-20)", "(z-42)*(z-72)"].map(polynomial);
    let options = SosOptions::default()
        .with_max_steps(50_000)
        .with_preordering(true);
    for source in [
        "-(z-6)*(z-20)*(z-42)*(z-72)*(z*u+v)^2",
        "(z-6)*(z-20)*(z-42)*(z-72)*(z*u+v)^2 - (1/1000000000)*z^2*u^2",
    ] {
        let target = polynomial(source);
        assert!(
            putinar_certificate(&target, &gs, &[], 8, options)
                .unwrap()
                .is_none()
        );
    }
    let constrained = polynomial("(z^2-2)*v^2");
    let equations = [polynomial("z^2-2")];
    assert!(
        putinar_certificate(&constrained, &[], &equations, 4, options)
            .unwrap()
            .is_some()
    );
}

#[test]
fn matrix_preordering_falls_back_to_variable_dependent_gram_factors() {
    let target = polynomial("x^2*y^2");
    let generators = [polynomial("x")];
    let options = SosOptions::default().with_preordering(true);
    let cert = putinar_certificate(&target, &generators, &[], 4, options)
        .unwrap()
        .expect("the square (x*y)^2 cannot be generated by constant matrices");
    assert!(cert.verify(&target, &generators, &[]).unwrap());
}

#[test]
fn preordering_replays_products_against_original_inequalities() {
    use crate::certificates::{
        PositivstellensatzSosCertificate, ProofCertificate, export_coq, export_isabelle,
        export_lean4, verify_certificate,
    };
    let generators = ["x", "y", "z"].map(polynomial);
    for (source, indices, degree) in [("x*z", vec![0, 2], 2), ("x*y*z", vec![0, 1, 2], 3)] {
        let target = polynomial(source);
        let options = SosOptions::default();
        assert!(
            putinar_certificate(&target, &generators, &[], degree, options)
                .unwrap()
                .is_none()
        );
        let cert = putinar_certificate(
            &target,
            &generators,
            &[],
            degree,
            SosOptions::new(20, 80, 65_536)
                .with_preordering(true)
                .with_sparsity(SosSparsity::Dense),
        )
        .unwrap()
        .unwrap();
        assert_eq!(cert.inequality_multipliers().len(), generators.len());
        assert_eq!(cert.product_multipliers().len(), 1);
        assert_eq!(cert.product_multipliers()[0].0, indices);
        assert!(cert.verify(&target, &generators, &[]).unwrap());
        let altered = ["x", "y", "z+1"].map(polynomial);
        assert!(!cert.verify(&target, &altered, &[]).unwrap());
        let proof =
            PositivstellensatzSosCertificate::from_putinar(&target, &generators, &[], &cert)
                .expect("preordering certificate converts to ProofCertificate");
        let wrapped = ProofCertificate::PositivstellensatzSos(proof);
        verify_certificate(&wrapped).unwrap();
        let lean = export_lean4(&wrapped).unwrap();
        let coq = export_coq(&wrapped).unwrap();
        let isabelle = export_isabelle(&wrapped).unwrap();
        assert!(lean.contains("mul_nonneg") && !lean.contains("h_ge3"));
        assert!(coq.contains("Rmult_le_pos") && !coq.contains("h_ge3"));
        assert!(isabelle.contains("mult_nonneg_nonneg") && !isabelle.contains("h_ge3"));
    }
}

#[test]
fn sparse_inspection_and_search_use_the_same_budgeted_blocks() {
    let p = polynomial("1 + x^4 + y^4");
    let options = SosOptions::new(9, 80, 65_536);
    for sparsity in [
        SosSparsity::Auto,
        SosSparsity::Chordal,
        SosSparsity::Components,
    ] {
        let sparse = options.with_sparsity(sparsity);
        let blocks = tssos_blocks(&p, sparse).unwrap();
        assert_eq!(blocks.len(), 4);
        assert!(blocks.iter().any(|b| b.len() == 3
            && b.contains(&polynomial("x^2"))
            && b.contains(&polynomial("y^2"))
            && b.contains(&Polynomial::one())));
        let cert = decompose_sos(&p, sparse).unwrap().unwrap();
        assert!(cert.verify(&p).unwrap());
    }
    let dense = options.with_sparsity(SosSparsity::Dense);
    assert!(matches!(
        tssos_blocks(&p, dense),
        Err(SosError::ColumnLimit(9))
    ));
    assert!(matches!(
        decompose_sos(&p, dense),
        Err(SosError::ColumnLimit(9))
    ));
    let dense = SosOptions::default().with_sparsity(SosSparsity::Dense);
    assert_eq!(tssos_blocks(&p, dense).unwrap()[0].len(), 6);
    assert!(
        decompose_sos(&p, dense)
            .unwrap()
            .unwrap()
            .verify(&p)
            .unwrap()
    );
}

#[test]
fn exact_work_budget_is_configurable() {
    use crate::polynomial::PolynomialResource;
    SosOptions::default().work().charge(usize::MAX).unwrap();
    let p = polynomial("1 + x^4*y^2");
    let options = SosOptions::new(3, 80, 65_536);
    assert!(matches!(
        decompose_sos(&p, options.with_max_steps(0)),
        Err(SosError::Options(_))
    ));
    assert!(matches!(
        putinar_certificate(&p, &[], &[], 12, options.with_max_steps(8)),
        Err(SosError::Expansion(ExpansionError::Limit(
            PolynomialResource::Steps
        )))
    ));
    let limits = PolynomialLimits::unbounded().with_max_terms(1);
    assert!(matches!(
        decompose_sos(&p, options.with_polynomial_limits(limits)),
        Err(SosError::Expansion(ExpansionError::Limit(
            PolynomialResource::Terms
        )))
    ));
    let cert = putinar_certificate(&p, &[], &[], 12, options.with_max_steps(1024))
        .unwrap()
        .unwrap();
    assert_eq!(cert.sigma0().basis_size(), 2);
    assert!(cert.verify(&p, &[], &[]).unwrap());
}

#[test]
fn substituted_dimension_certificate_replays_within_original_work_limit() {
    let w = "((5*d+8)*(1-r)+u-4*(2*d+10+q)*r)";
    let t = format!("((7*d+22)*{w}^2 + 32*(d+3)*q*(q+2*d+10)*r^2)");
    let target = polynomial(&format!("2*(d+5)*{t} + q*(2*q+11*d+42)*r^2*u^2"));
    let gs = ["d", "q", "d*q"].map(polynomial);
    let options = SosOptions::new(100, 80, 1).with_max_steps(1_000_000);
    let cert = putinar_certificate(&target, &gs, &[], 6, options)
        .unwrap()
        .expect("orthant completion");
    assert!(cert.verify(&target, &gs, &[]).unwrap());
}

#[test]
fn putinar_promotes_a_quadratic_to_odd_degree() {
    let target = polynomial("1-r^2");
    let gs = ["1-r", "1+r"].map(polynomial);
    let options = SosOptions::default();
    assert!(
        putinar_certificate(&target, &gs, &[], 2, options)
            .unwrap()
            .is_none()
    );
    let cert = putinar_certificate(&target, &gs, &[], 8, options)
        .unwrap()
        .unwrap();
    assert_eq!(cert.degree_bound(), 3);
    assert!(cert.verify(&target, &gs, &[]).unwrap());
}

#[test]
fn scalar_dual_recovers_the_missing_product_generator() {
    let target = polynomial("t^4 - 2*t^2*(3 - 2*z)*r + 9*r^2");
    let gs = ["r", "1-r", "z"].map(polynomial);
    let options = SosOptions::default().with_preordering(true);
    let cert = putinar_certificate(&target, &gs, &[], 4, options)
        .unwrap()
        .unwrap();
    assert!(!cert.product_multipliers().is_empty());
    assert!(cert.verify(&target, &gs, &[]).unwrap());
}

#[test]
fn failed_sparse_attempts_leave_the_full_dense_budget() {
    // The cubic needs support extension; y remains a separate component.
    // All attempts must fail for this negative target without accumulating
    // columns from earlier stages into the 5-by-5 dense Gram matrix.
    let target = polynomial("-(1 + x - 12*x^2 + 12*x^3)^2 - y^2");
    let options = SosOptions::new(15, 80, 65_536);
    assert!(decompose_sos(&target, options).unwrap().is_none());
}
