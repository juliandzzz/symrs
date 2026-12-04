use super::*;

#[test]
fn five_point_kernel_preserves_common_prefix_order() {
    let (_, kinematics) = parke_taylor_point(5);
    let permutations: [&[usize]; 2] = [&[1, 2], &[2, 1]];
    let expected = [[36, 24], [24, 96]];
    for (i, &left) in permutations.iter().enumerate() {
        for (j, &right) in permutations.iter().enumerate() {
            let kernel = MomentumKernel::new(5, 0, left, right).unwrap();
            assert_eq!(kernel.evaluate(&kinematics).unwrap(), q(expected[i][j]));
        }
    }
}

#[test]
fn string_kernel_is_an_exact_sine_product_with_a_field_limit() {
    let kernel = MomentumKernel::new(5, 0, &[1, 2], &[1, 2]).unwrap();
    let invariant = |i, j| {
        assert!(i < j);
        Expr::symbol(format!("s{i}{j}"))
    };
    let s01 = Expr::symbol("s01");
    let prefix_sum = Expr::symbol("s02") + Expr::symbol("s12");
    let alpha = Expr::symbol("alpha");
    let h = &alpha * Expr::exact_constant(ExactConstant::Pi);
    let field = &s01 * &prefix_sum;
    let sine = |x: Expr| symrs::sin(&h * x).div(&h).unwrap();
    assert_eq!(kernel.symbolic(invariant), field);
    assert_eq!(
        kernel.string_symbolic(&alpha, invariant).unwrap(),
        sine(s01) * sine(prefix_sum),
    );
    assert_eq!(
        kernel
            .string_symbolic(&Expr::integer(0), invariant)
            .unwrap(),
        field
    );
}

#[test]
fn string_double_copy_contracts_distinct_open_amplitudes() {
    let mut left = ColorOrderedAmplitudes::new(4).unwrap();
    let mut right = ColorOrderedAmplitudes::new(4).unwrap();
    let l = Expr::symbol("A_l");
    let r = Expr::symbol("A_r");
    left.insert(&[0, 1, 2, 3], l.clone()).unwrap();
    right.insert(&[0, 1, 3, 2], r.clone()).unwrap();
    let alpha = Expr::symbol("alpha");
    let h = &alpha * Expr::exact_constant(ExactConstant::Pi);
    let s = Expr::symbol("s");
    let product = KltBasis::standard(4)
        .unwrap()
        .string_klt_amplitude(
            &alpha,
            |i, j| {
                assert_eq!((i, j), (0, 1));
                s.clone()
            },
            &left,
            &right,
        )
        .unwrap();
    assert_eq!(product, l * r * symrs::sin(&h * s).div(&h).unwrap());
}

#[test]
fn five_point_klt_uses_all_four_bilinear_terms() {
    let (_, kinematics) = parke_taylor_point(5);
    let mut left = ColorOrderedAmplitudes::new(5).unwrap();
    let mut right = ColorOrderedAmplitudes::new(5).unwrap();
    left.insert(&[0, 1, 2, 3, 4], q(2)).unwrap();
    left.insert(&[0, 2, 1, 3, 4], q(3)).unwrap();
    right.insert(&[0, 1, 2, 4, 3], q(5)).unwrap();
    right.insert(&[0, 2, 1, 4, 3], q(7)).unwrap();
    let basis = KltBasis::standard(5).unwrap();
    assert_eq!(
        basis.klt_amplitude(&kinematics, &left, &right).unwrap(),
        q(3072)
    );

    let mut incomplete = ColorOrderedAmplitudes::new(5).unwrap();
    incomplete.insert(&[0, 1, 2, 4, 3], q(5)).unwrap();
    assert_eq!(
        basis.klt_amplitude(&kinematics, &left, &incomplete),
        Err(KltError::MissingAmplitude(vec![0, 2, 1, 4, 3])),
    );
}

#[test]
fn custom_basis_and_cyclic_orders_do_not_identify_reflections() {
    let (_, kinematics) = parke_taylor_point(4);
    let mut left = ColorOrderedAmplitudes::new(4).unwrap();
    let mut right = ColorOrderedAmplitudes::new(4).unwrap();
    let left_amp = q(3) / q(2);
    left.insert(&[2, 0, 3, 1], left_amp.clone()).unwrap();
    right.insert(&[1, 2, 3, 0], q(5) / q(3)).unwrap();
    assert_eq!(left.get(&[1, 2, 0, 3]).unwrap(), &left_amp);
    assert!(matches!(
        left.get(&[1, 3, 0, 2]),
        Err(KltError::MissingAmplitude(_))
    ));
    assert_eq!(
        KltBasis::new(4, 1, [0, 3])
            .unwrap()
            .klt_amplitude(&kinematics, &left, &right)
            .unwrap(),
        q(-15),
    );
}

#[test]
fn seven_point_klt_is_invariant_under_a_change_of_basis() {
    let (z, kinematics) = parke_taylor_point(7);
    let mut amplitudes = ColorOrderedAmplitudes::new(7).unwrap();
    let mut order = vec![0];
    let mut record = |order: &[usize]| {
        amplitudes.insert(order, parke_taylor(&z, order)).unwrap();
    };
    all_orders(&mut order, &[1, 2, 3, 4, 5, 6], &mut record);
    let first = KltBasis::standard(7)
        .unwrap()
        .klt_amplitude(&kinematics, &amplitudes, &amplitudes)
        .unwrap();
    let second = KltBasis::new(7, 4, [1, 0])
        .unwrap()
        .klt_amplitude(&kinematics, &amplitudes, &amplitudes)
        .unwrap();
    assert!(!first.is_zero());
    assert_eq!(first, second);
}

#[test]
fn fundamental_bcj_detects_a_perturbed_on_shell_amplitude() {
    let (z, kinematics) = parke_taylor_point(6);
    let fixed = [1, 3, 0, 4, 5];
    let mut amplitudes = ColorOrderedAmplitudes::new(6).unwrap();
    for idx in 1..fixed.len() {
        let mut order = fixed.to_vec();
        order.insert(idx, 2);
        amplitudes.insert(&order, parke_taylor(&z, &order)).unwrap();
    }
    assert_eq!(
        fundamental_bcj_residual(&kinematics, &amplitudes, 2, &fixed).unwrap(),
        q(0)
    );

    let perturbed = [1, 2, 3, 0, 4, 5];
    amplitudes
        .insert(&perturbed, parke_taylor(&z, &perturbed) + q(1))
        .unwrap();
    assert_eq!(
        fundamental_bcj_residual(&kinematics, &amplitudes, 2, &fixed).unwrap(),
        q(-6)
    );
}

#[test]
fn kleiss_kuijf_reverses_beta_and_reports_nonzero_residual() {
    let (z, _) = parke_taylor_point(6);
    let mut amplitudes = ColorOrderedAmplitudes::new(6).unwrap();
    let lhs = [0, 1, 3, 5, 2, 4];
    for order in [
        lhs,
        [0, 1, 3, 4, 2, 5],
        [0, 1, 4, 3, 2, 5],
        [0, 1, 4, 2, 3, 5],
        [0, 4, 1, 3, 2, 5],
        [0, 4, 1, 2, 3, 5],
        [0, 4, 2, 1, 3, 5],
    ] {
        amplitudes.insert(&order, parke_taylor(&z, &order)).unwrap();
    }
    assert_eq!(
        kleiss_kuijf_residual(&amplitudes, [0, 5], &[1, 3], &[2, 4]).unwrap(),
        q(0)
    );
    amplitudes
        .insert(&lhs, parke_taylor(&z, &lhs) + q(1))
        .unwrap();
    assert_eq!(
        kleiss_kuijf_residual(&amplitudes, [0, 5], &[1, 3], &[2, 4]).unwrap(),
        q(1)
    );
}

#[test]
fn kleiss_kuijf_uses_the_odd_beta_sign() {
    let (z, _) = parke_taylor_point(5);
    let mut amplitudes = ColorOrderedAmplitudes::new(5).unwrap();
    for order in [[0, 4, 1, 2, 3], [0, 3, 2, 1, 4]] {
        amplitudes.insert(&order, parke_taylor(&z, &order)).unwrap();
    }
    assert_eq!(
        kleiss_kuijf_residual(&amplitudes, [0, 4], &[], &[1, 2, 3]).unwrap(),
        q(0)
    );
}

#[test]
fn three_point_double_copy_uses_the_empty_kernel() {
    let kinematics = Mandelstam::new(vec![vec![q(0); 3]; 3]).unwrap();
    let kernel = MomentumKernel::new(3, 0, &[], &[]).unwrap();
    assert_eq!(kernel.evaluate(&kinematics).unwrap(), q(1));
    assert_eq!(
        kernel
            .string_symbolic(&Expr::symbol("alpha"), |_, _| unreachable!())
            .unwrap(),
        Expr::integer(1)
    );

    let mut amplitudes = ColorOrderedAmplitudes::new(3).unwrap();
    amplitudes.insert(&[0, 1, 2], q(2)).unwrap();
    amplitudes.insert(&[0, 2, 1], q(3)).unwrap();
    assert_eq!(
        KltBasis::standard(3)
            .unwrap()
            .klt_amplitude(&kinematics, &amplitudes, &amplitudes)
            .unwrap(),
        q(6)
    );
}

#[test]
fn rejects_nonconserving_kinematics_and_invalid_orders() {
    assert_eq!(
        Mandelstam::new(vec![
            vec![q(0), q(1), q(0)],
            vec![q(1), q(0), q(0)],
            vec![q(0); 3]
        ]),
        Err(KltError::NonConserving(0)),
    );
    assert_eq!(
        MomentumKernel::new(5, 0, &[1, 2], &[1, 3]),
        Err(KltError::IncompatibleKernelOrders)
    );
    assert_eq!(
        MomentumKernel::new(5, 0, &[0], &[0]),
        Err(KltError::DuplicateLeg(0))
    );
    assert_eq!(KltBasis::new(4, 0, [1, 1]), Err(KltError::DuplicateLeg(1)));
    assert_eq!(
        ColorOrderedAmplitudes::<BigRational>::new(4)
            .unwrap()
            .get(&[0, 1, 2, 4]),
        Err(KltError::LegOutOfRange {
            leg: 4,
            leg_count: 4
        })
    );
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn parke_taylor_point(leg_count: usize) -> (Vec<i64>, Mandelstam) {
    let z: Vec<_> = (0..leg_count as i64).collect();
    let conserving = |mut components: Vec<i64>| {
        let sum: i64 = components.iter().sum();
        let weighted: i64 = z.iter().zip(&components).map(|(z, value)| z * value).sum();
        let last = z[leg_count - 2] * sum - weighted;
        components.extend([-sum - last, last]);
        components
    };
    // Spinors λ_i=(1,z_i) and λ̃_i=(a_i,b_i) with Σ λ_i λ̃_i = 0.
    let a = conserving(z[..leg_count - 2].iter().map(|z| z + 1).collect());
    let b = conserving(z[..leg_count - 2].iter().map(|z| (z + 1).pow(2)).collect());
    let entries = (0..leg_count)
        .map(|i| {
            (0..leg_count)
                .map(|j| q((z[j] - z[i]) * (a[j] * b[i] - a[i] * b[j])))
                .collect()
        })
        .collect();
    (z, Mandelstam::new(entries).unwrap())
}

fn parke_taylor(z: &[i64], order: &[usize]) -> BigRational {
    let denominator: i64 = order
        .iter()
        .zip(order.iter().cycle().skip(1))
        .map(|(&i, &j)| z[j] - z[i])
        .product();
    q(1) / q(denominator)
}

fn all_orders(order: &mut Vec<usize>, remaining: &[usize], visit: &mut impl FnMut(&[usize])) {
    if remaining.is_empty() {
        visit(order);
        return;
    }
    for (idx, &leg) in remaining.iter().enumerate() {
        let mut rest = remaining.to_vec();
        rest.remove(idx);
        order.push(leg);
        all_orders(order, &rest, visit);
        order.pop();
    }
}
