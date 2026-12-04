use super::*;

#[test]
fn affine_projection_separates_forward_variance_from_trainability() {
    let input = input_kernel();
    let train_weights = affine(Parameter::Trainable(int(2)), Parameter::Frozen(int(5)));
    let train_bias = affine(Parameter::Frozen(int(2)), Parameter::Trainable(int(5)));
    let weights = input.project(&train_weights).unwrap();
    let bias = input.project(&train_bias).unwrap();

    assert_eq!(weights.nngp(), &matrix([[9, 7], [7, 11]]));
    assert_eq!(bias.nngp(), weights.nngp());
    assert_eq!(weights.ntk(), &matrix([[10, 6], [6, 14]]));
    assert_eq!(bias.ntk(), &matrix([[11, 9], [9, 13]]));
}

#[test]
fn relu_at_unequal_variances_and_nonzero_correlation() {
    let input = Kernel::new(matrix([[4, 3], [3, 9]]), matrix([[2, 1], [1, 3]])).unwrap();
    let activated = input.activate(Activation::Relu).unwrap();

    // Correlation 1/2: joint positivity is 1/3, and the second moment is
    // 1 + sqrt(27)/(2 pi). Keep arcsine in exact CAS form.
    let inv_pi = Expr::pow(pi(), -1).unwrap();
    let joint_positive = Expr::add([
        rat(1, 4),
        Expr::mul([rat(1, 2), inv_pi.clone(), real_arcsin(rat(1, 2))]),
    ]);
    let root = Expr::pow_rational(int(27), BigRational::new(1.into(), 2.into())).unwrap();
    let expected = Expr::add([
        Expr::mul([rat(1, 2), inv_pi, root]),
        Expr::mul([int(3), joint_positive.clone()]),
    ]);
    assert_eq!(activated.nngp().entry(0, 1).unwrap(), expected);
    assert_eq!(activated.nngp().entry(1, 0).unwrap(), expected);
    assert_eq!(activated.ntk().entry(0, 1).unwrap(), joint_positive);
}

#[test]
fn relu_zero_variance_annihilates_both_kernel_rows() {
    let input = Kernel::new(matrix([[0, 0], [0, 4]]), matrix([[2, 1], [1, 3]])).unwrap();
    let activated = input.activate(Activation::Relu).unwrap();
    for gram in [activated.nngp(), activated.ntk()] {
        for site in 0..2 {
            assert_eq!(gram.entry(0, site).unwrap(), int(0));
            assert_eq!(gram.entry(site, 0).unwrap(), int(0));
        }
    }
}

#[test]
fn erf_scales_the_covariance_and_the_tangent_differently() {
    let c = rat(12, 5);
    let nngp =
        SymbolicExprMatrix::from_rows(vec![vec![rat(3, 2), c.clone()], vec![c, int(4)]]).unwrap();
    let input = Kernel::new(nngp, matrix([[3, 2], [2, 5]])).unwrap();
    let activated = input.activate(Activation::Erf).unwrap();
    let inv_pi = Expr::pow(pi(), -1).unwrap();

    // The normalizing square root is 6, while the derivative denominator
    // has square root 18/5. Input tangent is 2.
    assert_eq!(
        activated.nngp().entry(0, 1).unwrap(),
        Expr::mul([int(2), inv_pi.clone(), real_arcsin(rat(4, 5))]),
    );
    assert_eq!(
        activated.ntk().entry(0, 1).unwrap(),
        Expr::mul([rat(20, 9), inv_pi]),
    );
}

#[test]
fn erf_keeps_the_nonzero_derivative_at_zero_variance() {
    let input = Kernel::new(matrix([[0]]), matrix([[2]])).unwrap();
    let activated = input.activate(Activation::Erf).unwrap();
    assert_eq!(activated.nngp(), &matrix([[0]]));
    assert_eq!(
        activated.ntk().entry(0, 0).unwrap(),
        Expr::mul([int(8), Expr::pow(pi(), -1).unwrap()]),
    );
}

#[test]
fn decoupled_residual_adds_both_kernels() {
    let skip = input_kernel();
    let branch = Kernel::new(matrix([[4, -1], [-1, 2]]), matrix([[2, 1], [1, 1]])).unwrap();
    let combined = skip.add_residual(&branch).unwrap();
    assert_eq!(combined.nngp(), &matrix([[6, 0], [0, 5]]));
    assert_eq!(combined.ntk(), &matrix([[5, 3], [3, 5]]));

    let wrong = Kernel::new(matrix([[1]]), matrix([[1]])).unwrap();
    assert!(matches!(
        skip.add_residual(&wrong),
        Err(KernelError::Matrix(
            SymbolicMatrixError::ShapeMismatch { .. }
        )),
    ));
}

#[test]
fn frozen_attention_transports_both_grams_through_asymmetric_mask() {
    let value = affine(Parameter::Trainable(int(2)), Parameter::Frozen(int(1)));
    let output = affine(Parameter::Frozen(int(3)), Parameter::Trainable(int(2)));
    let result = input_kernel()
        .frozen_attention(&[&[true, false], &[true, true]], &value, &output)
        .unwrap();
    let expected_nngp =
        SymbolicExprMatrix::from_rows(vec![vec![int(17), int(14)], vec![int(14), rat(31, 2)]])
            .unwrap();
    assert_eq!(result.nngp(), &expected_nngp);
    assert_eq!(result.ntk(), &matrix([[32, 26], [26, 29]]));
}

#[test]
fn frozen_attention_rejects_bad_mask_dimensions_and_empty_support() {
    let input = input_kernel();
    let projection = affine(Parameter::Frozen(int(1)), Parameter::Frozen(int(0)));
    let run = |mask: &[&[bool]]| input.frozen_attention(mask, &projection, &projection);
    assert_eq!(
        run(&[]),
        Err(KernelError::MaskRows {
            expected: 2,
            actual: 0
        }),
    );
    assert_eq!(
        run(&[&[true, true], &[true]]),
        Err(KernelError::MaskColumns {
            row: 1,
            expected: 2,
            actual: 1
        }),
    );
    assert_eq!(
        run(&[&[true, true], &[false, false]]),
        Err(KernelError::EmptyMaskRow { row: 1 }),
    );
}

#[test]
fn kernel_checks_external_gram_shapes_before_dense_work() {
    for (nngp, ntk) in [
        (matrix([[1, 2]]), matrix([[1, 2]])),
        (matrix([[1, 2], [2, 4]]), matrix([[1]])),
        (
            SymbolicExprMatrix::zeros(0, 0).unwrap(),
            SymbolicExprMatrix::zeros(0, 0).unwrap(),
        ),
    ] {
        let error = KernelError::GramShape {
            nngp: nngp.shape(),
            ntk: ntk.shape(),
        };
        assert_eq!(Kernel::new(nngp, ntk), Err(error));
    }

    let sparse = SymbolicExprMatrix::zeros(512, 512).unwrap();
    assert!(matches!(
        Kernel::new(sparse.clone(), sparse),
        Err(KernelError::Matrix(SymbolicMatrixError::ResourceLimit {
            resource: SymbolicMatrixResource::InputEntries,
            ..
        })),
    ));
}

#[test]
fn negative_variance_is_rejected_and_symbolic_variance_is_guarded() {
    assert!(matches!(
        Affine::new(Parameter::Frozen(int(1)), Parameter::Trainable(int(-1))),
        Err(KernelError::NegativeVariance { parameter: "bias" }),
    ));

    let v = Expr::symbol("v");
    let spec = affine(Parameter::Trainable(v.clone()), Parameter::Frozen(int(0)));
    let result = input_kernel().project(&spec).unwrap();
    let guard = DomainCondition::predicate(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, [v]);
    assert!(result.nngp().domain_conditions().contains(&guard));
    assert!(result.ntk().domain_conditions().contains(&guard));
}

#[test]
fn projection_preserves_matrix_domain_guards_from_implicit_zeros() {
    let guard = DomainCondition::NonZero(Expr::symbol("x"));
    let zero = int(0).with_domain_condition(guard.clone());
    let nngp = SymbolicExprMatrix::from_rows(vec![vec![zero]]).unwrap();
    assert_eq!(nngp.stored_entries(), 0);
    let input = Kernel::new(nngp, matrix([[0]])).unwrap();
    let identity = affine(Parameter::Frozen(int(1)), Parameter::Frozen(int(0)));
    let result = input.project(&identity).unwrap();
    assert_eq!(
        result.nngp().domain_conditions(),
        std::slice::from_ref(&guard)
    );
    assert_eq!(result.ntk().domain_conditions(), &[guard]);
}

fn input_kernel() -> Kernel {
    Kernel::new(matrix([[2, 1], [1, 3]]), matrix([[3, 2], [2, 4]])).unwrap()
}

fn matrix<const R: usize, const C: usize>(values: [[i32; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(
        values
            .into_iter()
            .map(|row| row.map(int).to_vec())
            .collect(),
    )
    .unwrap()
}

fn affine(weight: Parameter, bias: Parameter) -> Affine {
    Affine::new(weight, bias).unwrap()
}

fn int(value: i32) -> Expr {
    Expr::integer(value)
}

fn rat(numerator: i32, denominator: i32) -> Expr {
    Expr::rational(numerator, denominator).unwrap()
}
