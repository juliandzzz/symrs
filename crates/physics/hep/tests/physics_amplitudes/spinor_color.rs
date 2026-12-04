use symrs_algebra::modular::Zp64;
use symrs_hep::flow::Complex64;
use symrs_hep::spinor::{
    AngleBracket, BracketPolynomial, ComplexField,
    Helicity::{Minus, Plus},
    RationalField, SpinorKinematics, SpinorPair, SquareBracket, angle_square_chain,
    gluon_amplitude, gluon_gauge_invariant, parke_taylor, quark_gluon_amplitude,
};

const PRIME: u64 = 1_000_000_007;

#[test]
fn symbolic_schouten_and_momentum_conservation() {
    let a = |i, j| BracketPolynomial::from(AngleBracket::new(i, j));
    let b = |i, j| BracketPolynomial::from(SquareBracket::new(i, j));
    assert!((a(0, 1) + a(1, 0)).is_zero());
    assert!(a(2, 2).is_zero());
    assert_eq!(
        AngleBracket::new(0, 1).conjugate(),
        SquareBracket::new(1, 0)
    );
    assert_eq!(
        SquareBracket::new(1, 0).conjugate(),
        AngleBracket::new(0, 1)
    );
    assert_eq!(symrs_hep::spinor::mandelstam(0, 1), a(0, 1) * b(1, 0));
    assert_eq!(angle_square_chain(0, &[2], 4), a(0, 2) * b(2, 4));
    for bracket in [a, b] {
        let first = bracket(0, 1) * bracket(2, 3);
        let second = bracket(0, 2) * bracket(3, 1);
        let third = bracket(0, 3) * bracket(1, 2);
        let partial = first + second;
        assert!((partial + third).is_zero());
    }
    let points = [0, 1, 2, 3, 4, 5];
    let chain = angle_square_chain(0, &points, 4);
    assert!(!chain.is_zero());
    assert!(
        chain
            .reduce_momentum_conservation(&points, 2)
            .unwrap()
            .is_zero()
    );
    let rational = SpinorKinematics::generate(RationalField, 6, 42).unwrap();
    assert_eq!(
        rational.evaluate_polynomial(&chain).unwrap(),
        num_rational::BigRational::from_integer(0.into())
    );
}

#[test]
fn gluon_recursion_matches_parke_taylor_and_helicity_zeros() {
    let field = Zp64::new(PRIME).unwrap();
    for n in 4..=7 {
        let point = SpinorKinematics::generate(field, n, 91).unwrap();
        let order: Vec<_> = (0..n).collect();
        for negative in [[0, 1], [1, n - 1], [0, n - 2]] {
            let mut h = vec![Plus; n];
            h[negative[0]] = Minus;
            h[negative[1]] = Minus;
            let expected = point
                .evaluate_parke_taylor_reduced(&parke_taylor(&order, negative).unwrap())
                .unwrap();
            assert_ne!(expected, 0);
            assert_eq!(
                gluon_amplitude(&point, &order, &h, None).unwrap(),
                expected,
                "n={n}, h={h:?}"
            );
        }
        if n <= 6 {
            let mut h = vec![Plus; n];
            assert_eq!(gluon_amplitude(&point, &order, &h, None).unwrap(), 0);
            h[n - 1] = Minus;
            assert_eq!(gluon_amplitude(&point, &order, &h, None).unwrap(), 0);
        }
    }
}

#[test]
fn non_mhv_gauge_and_amplitude_relations_modular() {
    let f = Zp64::new(PRIME).unwrap();
    let point = SpinorKinematics::generate(f, 6, 12345).unwrap();
    let h = [Minus, Minus, Minus, Plus, Plus, Plus];
    let first = vec![SpinorPair::new([1, 0], [1, 0]); 6];
    let second = vec![SpinorPair::new([1, 37], [13, 1]); 6];
    let amplitude = |order: &[usize]| gluon_amplitude(&point, order, &h, None).unwrap();
    let order = [0, 1, 2, 3, 4, 5];
    assert_ne!(amplitude(&order), 0);
    assert!(gluon_gauge_invariant(&point, &order, &h, &first, &second, 0.0).unwrap());

    let decoupling = (0..5)
        .map(|pos| {
            let mut order = vec![1, 2, 3, 4, 5];
            order.insert(pos, 0);
            amplitude(&order)
        })
        .fold(0, |sum, term| f.add(sum, term));
    assert_eq!(decoupling, 0);

    // A(0, α, 5, β) = (-1)^|β| Σ_{σ∈α shuffle reverse(β)} A(0, σ, 5).
    let shuffles = [
        [1, 2, 4, 3],
        [1, 4, 2, 3],
        [1, 4, 3, 2],
        [4, 1, 2, 3],
        [4, 1, 3, 2],
        [4, 3, 1, 2],
    ];
    let rhs = shuffles
        .iter()
        .map(|s| amplitude(&[0, s[0], s[1], s[2], s[3], 5]))
        .fold(0, |sum, term| f.add(sum, term));
    assert_eq!(amplitude(&[0, 1, 2, 5, 3, 4]), rhs);
}

#[test]
fn quark_line_matches_mhv_and_is_reference_independent() {
    let f = Zp64::new(PRIME).unwrap();
    for n in 3..=7 {
        let p = SpinorKinematics::generate(f, n, 739).unwrap();
        let order: Vec<_> = (0..n).collect();
        let mut h = vec![Plus; n];
        h[0] = Minus;
        h[1] = Minus;
        let q = vec![SpinorPair::new([17, 1], [1, 13]); n];
        let a = quark_gluon_amplitude(&p, &order, &h, None).unwrap();
        let b = quark_gluon_amplitude(&p, &order, &h, Some(&q)).unwrap();
        assert_eq!(a, b, "n={n}");
        let pt = p
            .evaluate_parke_taylor_reduced(&parke_taylor(&order, [0, 1]).unwrap())
            .unwrap();
        let factor = f
            .div(p.angle(n - 1, 1).unwrap(), p.angle(0, 1).unwrap())
            .unwrap();
        assert_eq!(a, f.mul(pt, factor), "n={n}");
    }
}

#[test]
fn complex_kinematics_and_recursion() {
    let point = SpinorKinematics::generate(ComplexField, 6, 12345).unwrap();
    let h = [Minus, Minus, Plus, Plus, Plus, Plus];
    let order = [0, 1, 2, 3, 4, 5];
    let a = gluon_amplitude(&point, &order, &h, None).unwrap();
    let formula = parke_taylor(&order, [0, 1]).unwrap();
    let b = point.evaluate_parke_taylor_reduced(&formula).unwrap();
    assert_eq!(
        point.evaluate_parke_taylor(&formula).unwrap(),
        Complex64::new(-b.im, b.re)
    );
    assert!((a - b).norm() < 1e-10 * b.norm(), "{a:?} {b:?}");
    let c = Complex64::new(0.0, 1.0);
    let first = vec![SpinorPair::new([Complex64::ONE, c], [c, Complex64::ONE]); 6];
    let second = vec![SpinorPair::new([Complex64::ONE, -c], [-c, Complex64::ONE]); 6];
    assert!(gluon_gauge_invariant(&point, &order, &h, &first, &second, 1e-10).unwrap());
}

#[test]
fn exact_rational_parke_taylor_and_recursion_agree() {
    let point = SpinorKinematics::generate(RationalField, 5, 654).unwrap();
    let order = [0, 2, 1, 4, 3];
    let helicities = [Plus, Minus, Plus, Minus, Plus];
    let exact = point
        .evaluate_parke_taylor_reduced(&parke_taylor(&order, [1, 3]).unwrap())
        .unwrap();
    assert_eq!(
        gluon_amplitude(&point, &order, &helicities, None).unwrap(),
        exact
    );
}

#[test]
fn six_gluon_nmhv_equals_two_bcfw_residues() {
    let f = Zp64::new(PRIME).unwrap();
    let point = SpinorKinematics::generate(f, 6, 12345).unwrap();
    let h = [Minus, Minus, Minus, Plus, Plus, Plus];
    let order = [0, 1, 2, 3, 4, 5];
    let expected = f.add(
        nmhv_residue(&point, 2, false),
        nmhv_residue(&point, 4, true),
    );
    assert_ne!(expected, 0);
    assert_eq!(gluon_amplitude(&point, &order, &h, None).unwrap(), expected);
}

// [1,6⟩ shift. The 4×4 channel vanishes by helicity, leaving an MHV×MHV
// and an anti-MHV×anti-MHV residue. No off-shell currents enter this oracle.
fn nmhv_residue(point: &SpinorKinematics<Zp64>, split: usize, anti: bool) -> u64 {
    let f = point.field();
    let sum = |a: [[u64; 2]; 2], b: [[u64; 2]; 2]| {
        std::array::from_fn(|r| std::array::from_fn(|c| f.add(a[r][c], b[r][c])))
    };
    let det = |p: [[u64; 2]; 2]| f.sub(f.mul(p[0][0], p[1][1]), f.mul(p[0][1], p[1][0]));
    let p = (0..split)
        .map(|i| point.momentum(i).unwrap())
        .fold([[0; 2]; 2], sum);
    let legs = point.legs();
    let a = legs[0].lambda();
    let b = legs[5].lambda_tilde();
    let shift = std::array::from_fn(|r| std::array::from_fn(|c| f.mul(a[r], b[c])));
    let s = det(p);
    let z = f.div(f.neg(s), f.sub(det(sum(p, shift)), s)).unwrap();
    let q = sum(p, shift.map(|r| r.map(|x| f.mul(z, x))));
    assert_eq!(det(q), 0);
    let lambda = [q[0][0], q[1][0]];
    let tilde = [1, f.div(q[0][1], q[0][0]).unwrap()];
    let shifted_l = std::array::from_fn(|i| f.add(legs[0].lambda_tilde()[i], f.mul(z, b[i])));
    let shifted_r = std::array::from_fn(|i| f.sub(legs[5].lambda()[i], f.mul(z, a[i])));
    let mut left = legs[..split].to_vec();
    left[0] = SpinorPair::new(*a, shifted_l);
    left.push(SpinorPair::new(lambda, tilde.map(|x| f.neg(x))));
    let mut right = vec![SpinorPair::new(lambda, tilde)];
    right.extend_from_slice(&legs[split..5]);
    right.push(SpinorPair::new(shifted_r, *b));
    let pt = |mut legs: Vec<SpinorPair<u64>>, negative| {
        if anti {
            for leg in &mut legs {
                *leg = SpinorPair::new(*leg.lambda_tilde(), *leg.lambda());
            }
        }
        let order: Vec<_> = (0..legs.len()).collect();
        let point = SpinorKinematics::try_from_spinors(f, legs).unwrap();
        point
            .evaluate_parke_taylor_reduced(&parke_taylor(&order, negative).unwrap())
            .unwrap()
    };
    let value = if anti {
        f.mul(pt(left, [3, 4]), pt(right, [1, 2]))
    } else {
        f.mul(pt(left, [0, 1]), pt(right, [0, 1]))
    };
    f.div(value, s).unwrap()
}

#[test]
fn four_gluon_ddm_matches_symrs_spin_and_color_sum() {
    use num_traits::ToPrimitive;
    use std::collections::HashMap;
    use symrs_core::substitute;
    use symrs_hep::amplitude::{AmplitudeOptions, tree_squared_amplitude};
    use symrs_hep::color::GaugeGroup;
    use symrs_hep::spinor::DdmColorMetric;
    use symrs_hep::{Expr, Model, Process};

    let point = SpinorKinematics::try_from_spinors(
        ComplexField,
        [
            ([1.0, 0.0], [-1.0, 0.0]),
            ([0.0, 1.0], [0.0, -1.0]),
            ([0.6, 0.8], [0.6, 0.8]),
            ([-0.8, 0.6], [-0.8, 0.6]),
        ]
        .map(|(a, b)| SpinorPair::new(a.map(Complex64::from), b.map(Complex64::from)))
        .into(),
    )
    .unwrap();
    let process = Process::new(Model::qcd(), ["g", "g"], ["g", "g"]);
    let conventional =
        tree_squared_amplitude(&process, &AmplitudeOptions::four_dimensional()).unwrap();
    for nc in [2, 3, 5] {
        let ddm = DdmColorMetric::new(4, &GaugeGroup::Su(Expr::integer(nc))).unwrap();
        let diag = Expr::integer(nc * nc * (nc * nc - 1));
        assert_eq!(ddm.entry(0, 0), Some(&diag));
        assert_eq!(ddm.entry(1, 1), Some(&diag));
        assert_eq!(
            ddm.entry(0, 1),
            Some(&Expr::rational(nc * nc * (nc * nc - 1), 2).unwrap())
        );
        let field = Zp64::new(PRIME).unwrap();
        assert_eq!(
            ddm.bilinear(field, &[1, 2], &[3, 4]).unwrap(),
            (64 * nc * nc * (nc * nc - 1)) as u64,
        );
        let sum: f64 = (0..16)
            .map(|bits| {
                let h: [_; 4] =
                    std::array::from_fn(|i| if bits & (1 << i) == 0 { Plus } else { Minus });
                ddm.gluon_squared(&point, &h, None).unwrap()
            })
            .sum();
        #[allow(
            clippy::mutable_key_type,
            reason = "Expr interior mutability is only a hash cache"
        )]
        let replacements: HashMap<_, _> = [
            ("s", Expr::integer(1)),
            ("t", Expr::rational(-16, 25).unwrap()),
            ("u", Expr::rational(-9, 25).unwrap()),
            ("Nc", Expr::integer(nc)),
            ("g_s", Expr::integer(1)),
        ]
        .into_iter()
        .map(|(name, value)| (Expr::symbol(name), value))
        .collect();
        let expected = substitute(&conventional, &replacements).unwrap();
        let expected = expected.as_rational().unwrap().to_f64().unwrap();
        assert!(
            (sum - expected).abs() <= 1e-12 * expected,
            "Nc={nc}: {sum} vs {expected}"
        );
    }
}

#[test]
fn compact_group_dimensions_casimirs_and_closed_generator_pair() {
    use symrs_hep::color::{ColorExpr, GaugeGroup};
    use symrs_hep::{Expr, Index};

    let i = Index::color_fund("gen_i");
    let j = Index::color_fund("gen_j");
    let a = Index::color_adj("gen_a");
    let tt = ColorExpr::generator(a.clone(), i.clone(), j.clone())
        .unwrap()
        .mul(&ColorExpr::generator(a, j, i).unwrap());
    let su = GaugeGroup::Su(Expr::integer(4));
    let so = GaugeGroup::So(Expr::integer(6));
    let sp = GaugeGroup::Sp(Expr::integer(4));
    for (group, df, da, cf, ca) in [
        (&su, 4, 15, (15, 8), 4),
        (&so, 6, 15, (5, 4), 2),
        (&sp, 4, 10, (5, 4), 3),
    ] {
        assert_eq!(group.dim_fund(), Expr::integer(df));
        assert_eq!(group.dim_adj(), Expr::integer(da));
        assert_eq!(group.c_f(), Expr::rational(cf.0, cf.1).unwrap());
        assert_eq!(group.c_a(), Expr::integer(ca));
        assert_eq!(group.t_f(), Expr::rational(1, 2).unwrap());
        assert_eq!(
            tt.contract_with_group(group).unwrap().scalar_value(),
            Some(Expr::rational(da, 2).unwrap())
        );
    }

    let su2 = GaugeGroup::Su(Expr::integer(2));
    let so3 = GaugeGroup::So(Expr::integer(3));
    let sp2 = GaugeGroup::Sp(Expr::integer(2));
    assert_eq!(so3.dim_adj(), su2.dim_adj());
    assert_eq!(Expr::mul([Expr::integer(4), so3.c_a()]), su2.c_a());
    assert_eq!(so.dim_adj(), su.dim_adj());
    assert_eq!(Expr::mul([Expr::integer(2), so.c_a()]), su.c_a());
    assert_eq!(sp2.dim_adj(), su2.dim_adj());
    assert_eq!(sp2.c_f(), su2.c_f());
    assert_eq!(sp2.c_a(), su2.c_a());
}

#[test]
fn five_gluon_ddm_matches_explicit_su2_adjoint_sum() {
    use symrs_hep::Expr;
    use symrs_hep::color::GaugeGroup;
    use symrs_hep::spinor::DdmColorMetric;

    let dimension = Expr::integer(2);
    let su = GaugeGroup::Su(dimension.clone());
    let sp = GaugeGroup::Sp(dimension);
    let so = GaugeGroup::So(Expr::integer(3));
    let su_metric = DdmColorMetric::new(5, &su).unwrap();
    let sp_metric = DdmColorMetric::new(5, &sp).unwrap();
    let so_metric = DdmColorMetric::new(5, &so).unwrap();
    assert_eq!(su_metric.orders().len(), 6);

    let mut expected = [[0; 6]; 6];
    for mut ordinal in 0..3_usize.pow(5) {
        let colors: [_; 5] = std::array::from_fn(|_| {
            let color = ordinal % 3;
            ordinal /= 3;
            color
        });
        let half_ladders: Vec<_> = su_metric
            .orders()
            .map(|order| {
                let [a, b, c, d, e]: [_; 5] = std::array::from_fn(|i| colors[order[i]]);
                (0..3)
                    .flat_map(|u| {
                        (0..3).map(move |v| su2_f(a, b, u) * su2_f(u, c, v) * su2_f(v, d, e))
                    })
                    .sum::<i32>()
            })
            .collect();
        for (i, row) in expected.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value += half_ladders[i] * half_ladders[j];
            }
        }
    }
    for (i, row) in expected.into_iter().enumerate() {
        for (j, value) in row.into_iter().enumerate() {
            assert_eq!(su_metric.entry(i, j), Some(&Expr::integer(value)));
            assert_eq!(sp_metric.entry(i, j), su_metric.entry(i, j));
            // SO(3) has f = ε/2 in its defining trace normalization; the
            // two five-leg half ladders contain six structure constants.
            assert_eq!(
                so_metric.entry(i, j),
                Some(&Expr::rational(value, 64).unwrap())
            );
        }
    }
}

fn su2_f(a: usize, b: usize, c: usize) -> i32 {
    if a == b || b == c || c == a {
        0
    } else if (a + 1) % 3 == b {
        1
    } else {
        -1
    }
}
