use symrs::Predicate;
use symrs::complex_conjugate;
use symrs_core::ExactConstant;

use super::*;

#[test]
fn driven_damped_qubit_has_the_exact_optical_bloch_fixed_point() {
    let half = gaussian((1, 2), (0, 1));
    let h = vec![vec![zero(), half.clone()], vec![half, zero()]];
    let jump = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
    let generator = ExactLindbladian::new(&h, &[jump]).unwrap();
    let coherence = gaussian((0, 1), (1, 3));
    let rho = vec![
        vec![gaussian((2, 3), (0, 1)), coherence.clone()],
        vec![coherence.conjugate(), gaussian((1, 3), (0, 1))],
    ];

    assert_eq!(generator.apply(&rho).unwrap(), vec![vec![zero(); 2]; 2]);
    assert_eq!(generator.steady_state(), ExactSteadyState::Unique(rho));
    assert_trace_and_adjoint_preservation(generator.superoperator(), 2);
}

#[test]
fn weighted_jump_with_rate_three_needs_no_exact_square_root() {
    let half = gaussian((1, 2), (0, 1));
    let h = vec![vec![zero(), half.clone()], vec![half, zero()]];
    let jump = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
    let symbolic = SymbolicLindbladian::with_rates(
        &to_symbolic(&h),
        &[(Expr::integer(3), to_symbolic(&jump))],
        None,
    )
    .unwrap();
    let generator =
        ExactLindbladian::with_rates(&h, &[(BigRational::from_integer(3.into()), jump)]).unwrap();
    let coherence = gaussian((0, 1), (3, 11));
    let rho = vec![
        vec![gaussian((10, 11), (0, 1)), coherence.clone()],
        vec![coherence.conjugate(), gaussian((1, 11), (0, 1))],
    ];

    assert_eq!(generator.apply(&rho).unwrap(), vec![vec![zero(); 2]; 2]);
    assert_eq!(generator.steady_state(), ExactSteadyState::Unique(rho));
    assert_eq!(
        symbolic.superoperator().unwrap(),
        to_symbolic(generator.superoperator())
    );
    assert_trace_and_adjoint_preservation(generator.superoperator(), 2);
}

#[test]
fn symbolic_rate_is_guarded_and_retained_through_cancellation() {
    let rate = Expr::symbol("gamma");
    let condition =
        DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [rate.clone()]);
    let h = SymbolicExprMatrix::zeros(2, 2).unwrap();
    let jump = symbolic([
        [Expr::integer(0), Expr::integer(1)],
        [Expr::integer(0), Expr::integer(0)],
    ]);
    let generator = SymbolicLindbladian::with_rates(&h, &[(rate.clone(), jump)], None).unwrap();
    let excited = symbolic([
        [Expr::integer(0), Expr::integer(0)],
        [Expr::integer(0), Expr::integer(1)],
    ]);
    let derivative = generator.apply(&excited).unwrap();
    assert_eq!(derivative.entry(0, 0).unwrap().without_conditions(), rate);
    assert_eq!(
        derivative.trace().unwrap().without_conditions(),
        Expr::integer(0)
    );
    assert!(derivative.domain_conditions().contains(&condition));
    assert_trace_and_adjoint_preservation(&generator.coefficients, 2);

    let zero_generator = SymbolicLindbladian::with_rates(&h, &[(rate, h.clone())], None).unwrap();
    let zero_output = zero_generator.apply(&excited).unwrap();
    assert_eq!(zero_output.stored_entries(), 0);
    assert_eq!(zero_output.domain_conditions(), &[condition]);
}

#[test]
fn unit_and_zero_rates_work_and_invalid_supplied_rates_are_rejected() {
    let h = vec![vec![zero(); 2]; 2];
    let jump = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
    let implicit = ExactLindbladian::new(&h, std::slice::from_ref(&jump)).unwrap();
    let explicit = ExactLindbladian::with_rates(&h, &[(BigRational::one(), jump.clone())]).unwrap();
    let zero_rate =
        ExactLindbladian::with_rates(&h, &[(BigRational::from_integer(0.into()), jump.clone())])
            .unwrap();
    assert_eq!(implicit.superoperator(), explicit.superoperator());
    assert_eq!(
        zero_rate.steady_state(),
        ExactSteadyState::NonUnique { free_parameters: 3 }
    );

    for rate in [
        BigRational::new_raw(1.into(), (-2).into()),
        BigRational::new_raw(1.into(), 0.into()),
    ] {
        let result = ExactLindbladian::with_rates(
            &h,
            &[(BigRational::one(), jump.clone()), (rate, jump.clone())],
        );
        assert!(matches!(
            result,
            Err(LindbladError::InvalidRate { index: 1 })
        ));
    }
    let h = to_symbolic(&h);
    let jump = to_symbolic(&jump);
    let result = SymbolicLindbladian::with_rates(&h, &[(Expr::integer(-1), jump)], None);
    assert!(matches!(
        result,
        Err(LindbladError::InvalidRate { index: 0 })
    ));
}

#[test]
fn degenerate_generators_report_affine_freedom() {
    let h = vec![vec![zero(); 2]; 2];
    let jumps = [vec![
        vec![GaussianRational::one(), zero()],
        vec![zero(), GaussianRational::from_integer(-1)],
    ]];
    let dephasing = ExactLindbladian::new(&h, &jumps).unwrap();
    let zero_generator = ExactLindbladian::new(&h, &[]).unwrap();
    let one_level = ExactLindbladian::new(&[vec![zero()]], &[]).unwrap();

    assert_eq!(
        dephasing.steady_state(),
        ExactSteadyState::NonUnique { free_parameters: 1 }
    );
    assert_eq!(
        zero_generator.steady_state(),
        ExactSteadyState::NonUnique { free_parameters: 3 }
    );
    assert_eq!(
        one_level.steady_state(),
        ExactSteadyState::Unique(vec![vec![GaussianRational::one()]])
    );
}

#[test]
fn imaginary_hamiltonian_obeys_row_major_action_on_an_off_diagonal_unit() {
    let i = GaussianRational::imaginary_unit();
    let h = vec![vec![zero(), -i.clone()], vec![i, zero()]];
    let generator = ExactLindbladian::new(&h, &[]).unwrap();
    let matrix_unit = vec![vec![zero(), GaussianRational::one()], vec![zero(), zero()]];
    let derivative = vec![
        vec![GaussianRational::from_integer(-1), zero()],
        vec![zero(), GaussianRational::one()],
    ];
    assert_eq!(generator.apply(&matrix_unit).unwrap(), derivative);
    for (row, value) in generator
        .superoperator()
        .iter()
        .zip(derivative.into_iter().flatten())
    {
        assert_eq!(row[1], value);
    }
}

#[test]
fn real_parameter_assumption_certifies_the_hamiltonian_and_applies_to_inputs() {
    let parameter = Expr::symbol("omega");
    let mut assumptions = Assumptions::new();
    assumptions
        .assume(Predicate::NonNegative(parameter.clone()), true)
        .unwrap();
    let h = symbolic([
        [parameter.clone(), Expr::integer(0)],
        [Expr::integer(0), Expr::integer(0)],
    ]);
    let generator = SymbolicLindbladian::new(&h, &[], Some(&assumptions)).unwrap();
    let x = symbolic([
        [Expr::integer(0), parameter.clone()],
        [Expr::integer(0), Expr::integer(0)],
    ]);
    let derivative = generator.apply(&x).unwrap();
    let expected = Expr::mul([
        Expr::integer(-1),
        Expr::exact_constant(ExactConstant::ImaginaryUnit),
        Expr::pow(parameter, 2).unwrap(),
    ]);
    assert_eq!(derivative.entry(0, 1).unwrap(), expected);
    assert_eq!(derivative.stored_entries(), 1);
}

#[test]
fn symbolic_jump_uses_absolute_square_and_preserves_trace_and_adjoint() {
    let amplitude = Expr::symbol("a");
    let x = Expr::symbol("x");
    let z = Expr::apply("Re", [Expr::symbol("z")]);
    let h = symbolic([
        [z, x.clone()],
        [complex_conjugate(&x, None), Expr::integer(0)],
    ]);
    let jump = symbolic([
        [Expr::integer(0), amplitude.clone()],
        [Expr::integer(0), Expr::integer(0)],
    ]);
    let second_jump = symbolic([
        [x, amplitude.clone()],
        [Expr::integer(1), amplitude.clone()],
    ]);
    let generator = SymbolicLindbladian::new(&h, &[jump.clone(), second_jump], None).unwrap();
    assert_trace_and_adjoint_preservation(&generator.coefficients, 2);

    let h = SymbolicExprMatrix::zeros(2, 2).unwrap();
    let damp = SymbolicLindbladian::new(&h, &[jump], None).unwrap();
    let excited = symbolic([
        [Expr::integer(0), Expr::integer(0)],
        [Expr::integer(0), Expr::integer(1)],
    ]);
    let derivative = damp.apply(&excited).unwrap();
    let re = Expr::apply("Re", [amplitude.clone()]);
    let im = Expr::apply("Im", [amplitude]);
    let rate = Expr::add([Expr::pow(re, 2).unwrap(), Expr::pow(im, 2).unwrap()]);
    assert_eq!(derivative.entry(0, 0).unwrap(), rate);
    assert_eq!(
        Expr::add([
            derivative.entry(0, 0).unwrap(),
            derivative.entry(1, 1).unwrap()
        ]),
        Expr::integer(0)
    );
    assert_eq!(derivative.stored_entries(), 2);
}

#[test]
fn symbolic_and_exact_agree_on_complex_liouville_coefficients() {
    let g = |r: i64, i: i64| gaussian((r, 1), (i, 1));
    let h = vec![vec![g(2, 0), g(1, -3)], vec![g(1, 3), g(-1, 0)]];
    let jump = vec![vec![g(1, -1), g(2, 1)], vec![g(-1, 1), g(1, 1)]];
    let symbolic = SymbolicLindbladian::new(&to_symbolic(&h), &[to_symbolic(&jump)], None).unwrap();
    let exact = ExactLindbladian::new(&h, std::slice::from_ref(&jump)).unwrap();
    let exact_superoperator = to_symbolic(exact.superoperator());
    assert_eq!(symbolic.superoperator().unwrap(), exact_superoperator);
    assert_eq!(
        symbolic.apply(&to_symbolic(&jump)).unwrap(),
        to_symbolic(&exact.apply(&jump).unwrap())
    );
}

#[test]
fn source_domains_survive_even_when_the_generator_or_input_vanishes() {
    let h_guard = DomainCondition::NonZero(Expr::symbol("h"));
    let j_guard = DomainCondition::NonZero(Expr::symbol("j"));
    let x_guard = DomainCondition::NonZero(Expr::symbol("x"));
    let h = symbolic([[Expr::integer(0).with_domain_condition(h_guard.clone())]]);
    let jump = symbolic([[Expr::integer(2).with_domain_condition(j_guard.clone())]]);
    let x = symbolic([[Expr::integer(0).with_domain_condition(x_guard.clone())]]);
    let generator = SymbolicLindbladian::new(&h, &[jump], None).unwrap();
    let matrix = generator.superoperator().unwrap();
    let output = generator.apply(&x).unwrap();
    assert_eq!(matrix.stored_entries(), 0);
    assert_eq!(
        matrix.domain_conditions(),
        &[h_guard.clone(), j_guard.clone()]
    );
    assert_eq!(output.stored_entries(), 0);
    assert_eq!(output.domain_conditions(), &[h_guard, j_guard, x_guard]);
}

#[test]
fn rejects_nonhermitian_or_undecidable_hamiltonians_and_bad_shapes() {
    let i = GaussianRational::imaginary_unit();
    assert!(matches!(
        ExactLindbladian::new(&[vec![i]], &[]),
        Err(LindbladError::UncertifiedHamiltonian { row: 0, column: 0 })
    ));
    let h = symbolic([[Expr::symbol("unknown")]]);
    assert!(matches!(
        SymbolicLindbladian::new(&h, &[], None),
        Err(LindbladError::UncertifiedHamiltonian { row: 0, column: 0 })
    ));
    assert!(matches!(
        ExactLindbladian::new(&[], &[]),
        Err(LindbladError::Dimension { dimension: 0 })
    ));
    assert!(matches!(
        ExactLindbladian::new(&[vec![]], &[]),
        Err(LindbladError::HamiltonianShape { dimension: 1 })
    ));
    assert!(matches!(
        ExactLindbladian::new(&[vec![zero()]], &[vec![]]),
        Err(LindbladError::JumpShape {
            index: 0,
            dimension: 1
        })
    ));
    let generator = ExactLindbladian::new(&[vec![zero()]], &[]).unwrap();
    assert!(matches!(
        generator.apply(&[]),
        Err(LindbladError::InputShape { dimension: 1 })
    ));
}

fn assert_trace_and_adjoint_preservation<T: Scalar + std::fmt::Debug>(
    coefficients: &[Vec<T>],
    dimension: usize,
) {
    let zero = T::sum([]);
    let transpose = |index: usize| (index % dimension) * dimension + index / dimension;
    for input in 0..coefficients.len() {
        let trace =
            T::sum((0..dimension).map(|d| coefficients[d * (dimension + 1)][input].clone()));
        assert!(
            trace.same_value(&zero),
            "trace on matrix unit {input}: {trace:?}"
        );
        for (out, row) in coefficients.iter().enumerate() {
            let adjoint = coefficients[transpose(out)][transpose(input)].conjugate();
            assert!(
                row[input].same_value(&adjoint),
                "adjoint symmetry at {out},{input}: {:?} vs {adjoint:?}",
                row[input]
            );
        }
    }
}

fn symbolic<const N: usize>(rows: [[Expr; N]; N]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(rows.into_iter().map(Vec::from).collect()).unwrap()
}

fn to_symbolic(rows: &[Vec<GaussianRational>]) -> SymbolicExprMatrix {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    SymbolicExprMatrix::from_rows(
        rows.iter()
            .map(|row| {
                row.iter()
                    .map(|v| {
                        let re = Expr::from_normalized_rational(v.real_part().clone());
                        let im = Expr::from_normalized_rational(v.imaginary_part().clone());
                        Expr::add([re, Expr::mul([i.clone(), im])])
                    })
                    .collect()
            })
            .collect(),
    )
    .unwrap()
}

fn gaussian(real: (i64, i64), imaginary: (i64, i64)) -> GaussianRational {
    GaussianRational::new(
        num_rational::BigRational::new(real.0.into(), real.1.into()),
        num_rational::BigRational::new(imaginary.0.into(), imaginary.1.into()),
    )
    .unwrap()
}

fn zero() -> GaussianRational {
    GaussianRational::zero()
}
