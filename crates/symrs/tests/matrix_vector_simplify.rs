use std::collections::HashMap;

use symrs_algebra::extension::{AlgebraicExtension, AlgebraicRoot, ComplexAlgebraicRoot};

use num_rational::BigRational;
use num_traits::Zero;
use symrs::math::sympy_simplify::{
    NamedConstant, apart_multivariate, combsimp, cse_exprs, gammasimp, nsimplify, powdenest,
};
use symrs::math::vector_calculus::{
    CoordSystem, VectorCalculusError, hessian, jacobian, wronskian,
};
use symrs::math::{
    Assumptions, Predicate as SignPredicate, REAL_POSITIVE_DOMAIN_PREDICATE, real_power,
};
use symrs::math::{differentiate, simplify_elementary};
use symrs::{CompactPoly, ExactConstant, Polynomial};
use symrs::{
    DomainCondition, Expr, ExprView, RationalFunction, Symbol, SymbolRegistry,
    SymbolicExprMatrix as Matrix, Transformer, substitute,
};

#[test]
fn vector_identities_hold_in_each_chart() {
    let coordinates = ["a", "b", "c"].map(Symbol::new);
    let [a, b, c] = coordinates
        .each_ref()
        .map(|symbol| Expr::symbol(symbol.name()));
    let scalar = Expr::add([
        Expr::mul([a.clone(), b.clone(), c.clone()]),
        pow(&a, 2),
        pow(&c, 2),
    ]);
    let field = [
        Expr::mul([b.clone(), pow(&c, 2)]),
        Expr::mul([pow(&a, 2), c]),
        Expr::mul([a, pow(&b, 2)]),
    ];

    for chart in [
        CoordSystem::Cartesian,
        CoordSystem::Cylindrical,
        CoordSystem::Spherical,
    ] {
        let grad = chart.gradient(&scalar, &coordinates).unwrap();
        for value in chart.curl(&grad, &coordinates).unwrap() {
            assert_value(&value, &Expr::integer(0));
        }
        let curl = chart.curl(&field, &coordinates).unwrap();
        assert_value(
            &chart.divergence(&curl, &coordinates).unwrap(),
            &Expr::integer(0),
        );
        assert_value(
            &chart.divergence(&grad, &coordinates).unwrap(),
            &chart.laplacian(&scalar, &coordinates).unwrap(),
        );
    }
}

#[test]
fn radial_and_azimuthal_examples_distinguish_the_charts() {
    let coordinates = ["r", "theta", "phi"].map(Symbol::new);
    let [r, theta, phi] = coordinates
        .each_ref()
        .map(|symbol| Expr::symbol(symbol.name()));
    let sine = Expr::apply("sin", [theta]);
    let radial = pow(&r, 2);
    for (chart, laplacian) in [
        (CoordSystem::Cartesian, 2),
        (CoordSystem::Cylindrical, 4),
        (CoordSystem::Spherical, 6),
    ] {
        assert_value(
            &chart.laplacian(&radial, &coordinates).unwrap(),
            &Expr::integer(laplacian),
        );
    }

    let cylindrical = CoordSystem::Cylindrical;
    let cylindrical_curl = cylindrical
        .curl(
            &[Expr::integer(0), r.clone(), Expr::integer(0)],
            &coordinates,
        )
        .unwrap();
    assert_value(&cylindrical_curl[2], &Expr::integer(2));
    let spherical = CoordSystem::Spherical;
    let gradient = spherical.gradient(&phi, &coordinates).unwrap();
    assert_value(&gradient[2], &Expr::mul([pow(&r, -1), pow(&sine, -1)]));
    for component in gradient {
        assert!(
            component
                .domain_conditions()
                .contains(&DomainCondition::NonZero(r.clone()))
        );
        assert!(
            component
                .domain_conditions()
                .contains(&DomainCondition::NonZero(sine.clone()))
        );
    }
    let radial_direction = [Expr::integer(3), Expr::integer(0), Expr::integer(0)];
    assert_value(
        &spherical
            .directional_derivative(&radial, &radial_direction, &coordinates)
            .unwrap(),
        &Expr::mul([Expr::integer(2), r]),
    );
    let zero = std::array::from_fn(|_| Expr::integer(0));
    assert!(matches!(
        spherical.directional_derivative(&radial, &zero, &coordinates),
        Err(VectorCalculusError::Expression(_))
    ));
}

#[test]
fn derivative_matrices_preserve_shapes_and_exact_entries() {
    let vars = ["x", "y", "z", "w"].map(Symbol::new);
    let [x, y, z, w] = vars.each_ref().map(|symbol| Expr::symbol(symbol.name()));
    let left = Expr::mul([pow(&x, 2), y.clone()]);
    let right = Expr::mul([z.clone(), w.clone()]);
    let j = jacobian(&[left.clone(), right.clone()], &vars).unwrap();
    let zero = Expr::integer(0);
    let expected = Matrix::from_rows(vec![
        vec![
            Expr::mul([Expr::integer(2), x.clone(), y.clone()]),
            pow(&x, 2),
            zero.clone(),
            zero.clone(),
        ],
        vec![zero.clone(), zero.clone(), w, z],
    ])
    .unwrap();
    assert_matrix_value(&j, &expected);
    assert_eq!(jacobian(&[], &vars).unwrap().shape(), (0, 4));
    assert_eq!(
        jacobian(std::slice::from_ref(&zero), &[]).unwrap().shape(),
        (1, 0)
    );
    assert!(matches!(
        jacobian(&[zero], &[vars[0].clone(), vars[0].clone()]),
        Err(VectorCalculusError::RepeatedCoordinate(_))
    ));

    let h = hessian(&Expr::add([left, right]), &vars).unwrap();
    assert_matrix_value(&h, &h.transpose().unwrap());
    assert_value(&h.entry(0, 0).unwrap(), &Expr::mul([Expr::integer(2), y]));
    assert_value(&h.entry(2, 3).unwrap(), &Expr::integer(1));
    let wr = wronskian(&[Expr::integer(1), x.clone(), pow(&x, 2)], &vars[0]).unwrap();
    assert_eq!(wr.shape(), (3, 3));
    assert_value(&wr.determinant().unwrap(), &Expr::integer(2));
    assert_value(&wr.entry(1, 2).unwrap(), &Expr::mul([Expr::integer(2), x]));
}

#[test]
fn lu_factors_pivoted_rectangular_and_rank_deficient_matrices() {
    let a = int_matrix([[0, 0, 0], [2, 1, 3], [4, 2, 6], [1, 4, 0]]);
    let (l, u, perm) = a.lu_decomposition().unwrap();
    let mut seen = perm.clone();
    seen.sort_unstable();
    assert_eq!(seen, [0, 1, 2, 3]);
    assert_ne!(perm[0], 0);
    let pa = Matrix::from_rows(
        perm.iter()
            .map(|&row| {
                (0..a.columns())
                    .map(|col| a.entry(row, col).unwrap())
                    .collect()
            })
            .collect(),
    )
    .unwrap();
    assert_matrix_value(&l.mul(&u).unwrap(), &pa);
    for row in 0..l.rows() {
        for col in row..l.columns() {
            assert_value(
                &l.entry(row, col).unwrap(),
                &Expr::integer(i32::from(row == col)),
            );
        }
    }
    for row in 0..u.rows() {
        for col in 0..row.min(u.columns()) {
            assert_value(&u.entry(row, col).unwrap(), &Expr::integer(0));
        }
    }

    let x = Expr::symbol("x");
    let symbolic = Matrix::from_rows(vec![
        vec![x.clone(), Expr::integer(1)],
        vec![Expr::integer(0), Expr::integer(2)],
    ])
    .unwrap();
    let (l, u, _) = symbolic.lu_decomposition().unwrap();
    assert_matrix_value(&l.mul(&u).unwrap(), &symbolic);
}

#[test]
fn qr_reconstructs_real_inputs_with_orthonormal_columns() {
    for a in [
        int_matrix([[3, 3], [4, 4], [0, 2]]),
        int_matrix([[1, 2], [1, 2], [0, 0]]),
    ] {
        let (q, r) = a.qr_decomposition().unwrap();
        assert_eq!(q.rows(), 3);
        assert_eq!(q.columns(), a.rank().unwrap());
        assert_matrix_value(&q.mul(&r).unwrap(), &a);
        assert_matrix_value(
            &q.transpose().unwrap().mul(&q).unwrap(),
            &Matrix::identity(q.columns()).unwrap(),
        );
        for row in 0..r.rows() {
            for col in 0..row {
                assert_value(&r.entry(row, col).unwrap(), &Expr::integer(0));
            }
        }
    }
}

#[test]
fn cholesky_reconstructs_spd_and_rejects_non_spd_inputs() {
    let a = int_matrix([[25, 15, -5], [15, 18, 0], [-5, 0, 11]]);
    let l = a.cholesky_decomposition().unwrap();
    assert_matrix_value(&l, &int_matrix([[5, 0, 0], [3, 3, 0], [-1, 1, 3]]));
    assert_matrix_value(&l.mul(&l.transpose().unwrap()).unwrap(), &a);
    let a = int_matrix([[2, 2], [2, 5]]);
    let l = a.cholesky_decomposition().unwrap();
    assert_matrix_value(&l.mul(&l.transpose().unwrap()).unwrap(), &a);
    assert!(
        int_matrix([[1, 1], [1, 1]])
            .cholesky_decomposition()
            .is_err()
    );
    assert!(
        int_matrix([[1, 2], [2, 1]])
            .cholesky_decomposition()
            .is_err()
    );
    assert!(
        int_matrix([[1, 0], [1, 1]])
            .cholesky_decomposition()
            .is_err()
    );
}

#[test]
fn smith_uses_unimodular_operations_and_enforces_divisibility() {
    let a = int_matrix([[6, 0, 0], [0, -10, 0], [0, 0, 0], [0, 0, 0]]);
    let (u, s, v) = a.smith_normal_form_int().unwrap();
    assert_matrix_value(&u.mul(&a).unwrap().mul(&v).unwrap(), &s);
    assert_matrix_value(
        &s,
        &int_matrix([[2, 0, 0], [0, 30, 0], [0, 0, 0], [0, 0, 0]]),
    );
    for m in [u, v] {
        assert_value(&pow(&m.determinant().unwrap(), 2), &Expr::integer(1));
    }

    let a = int_matrix([[4, -6, 2], [2, -4, 10], [0, 2, 2]]);
    let (u, s, v) = a.smith_normal_form_int().unwrap();
    assert_matrix_value(&u.mul(&a).unwrap().mul(&v).unwrap(), &s);
    assert_matrix_value(&s, &int_matrix([[2, 0, 0], [0, 2, 0], [0, 0, 20]]));
    for m in [u, v] {
        assert_value(&pow(&m.determinant().unwrap(), 2), &Expr::integer(1));
    }
    let fraction = Matrix::from_rows(vec![vec![rat(1, 2)]]).unwrap();
    assert!(fraction.smith_normal_form_int().is_err());
}

#[test]
fn jordan_finds_generalized_chains_of_different_lengths() {
    let j = int_matrix([
        [2, 1, 0, 0, 0],
        [0, 2, 1, 0, 0],
        [0, 0, 2, 0, 0],
        [0, 0, 0, 2, 0],
        [0, 0, 0, 0, -1],
    ]);
    let p = int_matrix([
        [0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 0, 1, 0],
    ]);
    let a = p.mul(&j).unwrap().mul(&p.inverse().unwrap()).unwrap();
    let (p, j) = a.jordan_form().unwrap();
    assert_matrix_value(&a.mul(&p).unwrap(), &p.mul(&j).unwrap());
    assert_matrix_value(&p.mul(&j).unwrap().mul(&p.inverse().unwrap()).unwrap(), &a);
    let mut eigenvalues = Vec::new();
    let mut links = Vec::new();
    for row in 0..j.rows() {
        eigenvalues.push(
            j.entry(row, row)
                .unwrap()
                .as_rational()
                .unwrap()
                .to_integer(),
        );
        for col in 0..j.columns() {
            if col == row + 1 {
                let link = j.entry(row, col).unwrap();
                if link.as_rational().is_some_and(Zero::is_zero) {
                    continue;
                }
                assert_value(&link, &Expr::integer(1));
                assert_value(&j.entry(row, row).unwrap(), &j.entry(col, col).unwrap());
                links.push(row);
            } else if row != col {
                assert_value(&j.entry(row, col).unwrap(), &Expr::integer(0));
            }
        }
    }
    eigenvalues.sort();
    assert_eq!(eigenvalues, [-1, 2, 2, 2, 2].map(Into::into));
    assert_eq!(links.len(), 2);
    assert_eq!(links[1], links[0] + 1);
}

#[test]
fn jordan_certifies_real_radical_chains() {
    let a = int_matrix([[0, 2, 1, 0], [1, 0, 0, 1], [0, 0, 0, 2], [0, 0, 1, 0]]);
    let root = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap();
    let field = AlgebraicExtension::new(rational_coefficients(&[-2, 0, 1]), root.clone()).unwrap();
    let negative = Expr::mul([Expr::integer(-1), root.clone()]);
    assert_exact_jordan(&a, &[(root, &field, 2), (negative, &field, 2)]);
}

#[test]
fn jordan_certifies_complex_conjugate_chains() {
    let a = int_matrix([[0, -1, 1, 0], [1, 0, 0, 1], [0, 0, 0, -1], [0, 0, 1, 0]]);
    let root = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let field = AlgebraicExtension::new(rational_coefficients(&[1, 0, 1]), root.clone()).unwrap();
    let negative = Expr::mul([Expr::integer(-1), root.clone()]);
    assert_exact_jordan(&a, &[(root, &field, 2), (negative, &field, 2)]);
}

#[test]
fn jordan_certifies_mixed_rational_and_shifted_radical_chains() {
    let a = int_matrix([
        [1, 2, 1, 0, 0, 1],
        [1, 1, 0, 1, 1, 0],
        [0, 0, 1, 2, 1, 0],
        [0, 0, 1, 1, 0, 1],
        [0, 0, 0, 0, 3, 1],
        [0, 0, 0, 0, 0, 3],
    ]);
    let root = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into())).unwrap();
    let radical =
        AlgebraicExtension::new(rational_coefficients(&[-2, 0, 1]), root.clone()).unwrap();
    let rational =
        AlgebraicExtension::new(rational_coefficients(&[-3, 1]), Expr::integer(3)).unwrap();
    let positive = Expr::add([Expr::integer(1), root.clone()]);
    let negative = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), root])]);
    assert_exact_jordan(
        &a,
        &[
            (positive, &radical, 2),
            (negative, &radical, 2),
            (Expr::integer(3), &rational, 2),
        ],
    );
}

#[test]
fn jordan_certifies_repeated_irreducible_cubic_spectrum() {
    let a = int_matrix([
        [0, 0, 2, 1, 0, 0],
        [1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 2],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
    ]);
    assert_indexed_jordan(&a, &[-2, 0, 0, 1], 1);
}

#[test]
fn jordan_certifies_repeated_irreducible_quartic_spectrum() {
    let a = int_matrix([
        [0, 0, 0, 2, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, 0, 2],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
    ]);
    assert_indexed_jordan(&a, &[-2, 0, 0, 0, 1], 2);
}

#[test]
fn matrix_exponential_solves_the_exact_initial_value_problem() {
    let t = Symbol::new("t");
    for a in [
        int_matrix([[3, 1, 0], [-1, 1, 1], [0, 0, -1]]),
        int_matrix([[0, 2, 0], [1, 0, 0], [0, 0, 0]]),
        int_matrix([[0, -1, 0], [1, 0, 0], [0, 0, 0]]),
    ] {
        let flow = a.matrix_exp(Some(&t)).unwrap();
        let derivative = map_entries(&flow, |entry| differentiate(&entry, &t).unwrap());
        assert_matrix_value(&derivative, &a.mul(&flow).unwrap());
        assert_matrix_value(&at(&flow, &t, 0), &Matrix::identity(a.rows()).unwrap());
        assert_matrix_value(&at(&flow, &t, 1), &a.matrix_exp(None).unwrap());
    }
    let time_dependent = Matrix::from_rows(vec![vec![Expr::symbol(t.name())]]).unwrap();
    assert!(matches!(
        time_dependent.matrix_exp(Some(&t)),
        Err(symrs::SymbolicMatrixError::ExponentialParameterConflict(_))
    ));

    let nilpotent = int_matrix([[0, 2, 0], [0, 0, 3], [0, 0, 0]]);
    let e = nilpotent.matrix_exp(None).unwrap();
    assert_matrix_value(&e, &int_matrix([[1, 2, 3], [0, 1, 3], [0, 0, 1]]));
}

#[test]
fn gamma_and_combinatorial_transforms_use_exact_identities() {
    let x = Expr::symbol("x");
    let gamma = |arg: Expr| Expr::apply("gamma", [arg]);
    let fact = |arg: Expr| Expr::apply("factorial", [arg]);
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let plus_one = Expr::add([x.clone(), Expr::integer(1)]);
    let plus_two = Expr::add([x.clone(), Expr::integer(2)]);
    let gamma_ratio = Expr::mul([gamma(plus_two.clone()), pow(&gamma(x.clone()), -1)]);
    assert_value(
        &gammasimp(&gamma_ratio),
        &Expr::mul([x.clone(), plus_one.clone()]),
    );
    let reciprocal_ratio = Expr::mul([gamma(x.clone()), pow(&gamma(plus_two), -1)]);
    assert_value(
        &gammasimp(&reciprocal_ratio),
        &pow(&Expr::mul([x.clone(), plus_one.clone()]), -1),
    );
    let factorial_ratio = Expr::mul([fact(plus_one.clone()), pow(&fact(x.clone()), -1)]);
    assert_value(&combsimp(&factorial_ratio), &plus_one);
    let choose_two = Expr::apply("binomial", [x.clone(), Expr::integer(2)]);
    assert_value(
        &combsimp(&choose_two),
        &Expr::mul([
            rat(1, 2),
            x.clone(),
            Expr::add([x.clone(), Expr::integer(-1)]),
        ]),
    );

    let reflected = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])]);
    let product = Expr::mul([gamma(x.clone()), gamma(reflected)]);
    let sine = Expr::apply("sin", [Expr::mul([pi.clone(), x.clone()])]);
    assert_value(
        &gammasimp(&product),
        &Expr::mul([pi.clone(), pow(&sine, -1)]),
    );
    let half_shift = Expr::add([x.clone(), rat(1, 2)]);
    let twice = Expr::mul([Expr::integer(2), x.clone()]);
    let exponent = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-2), x.clone()])]);
    let product = Expr::mul([gamma(x), gamma(half_shift)]);
    let duplication = Expr::mul([
        real_power(Expr::integer(2), exponent),
        Expr::apply("sqrt", [pi]),
        gamma(twice),
    ]);
    assert_value(&gammasimp(&product), &duplication);
    assert!(
        gamma_ratio
            .domain_conditions()
            .iter()
            .all(|guard| gammasimp(&gamma_ratio).domain_conditions().contains(guard))
    );
}

#[test]
fn power_denesting_respects_real_branches_and_can_force_positivity() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let root = |base: Expr| Expr::pow_rational(base, BigRational::new(1.into(), 2.into())).unwrap();
    let square_root = root(pow(&x, 2));
    let unknown = Assumptions::default();
    assert_eq!(powdenest(&square_root, &unknown, false), square_root);
    let forced = powdenest(&square_root, &unknown, true);
    assert_value(&forced, &x);
    assert!(
        forced
            .domain_conditions()
            .contains(&DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [x.clone()]
            ))
    );
    let mut positive = Assumptions::default();
    positive
        .assume(SignPredicate::positive(x.clone()), true)
        .unwrap();
    positive
        .assume(SignPredicate::positive(y.clone()), true)
        .unwrap();
    assert_value(&powdenest(&square_root, &positive, false), &x);
    let separate = Expr::mul([root(x.clone()), root(y.clone())]);
    assert_eq!(powdenest(&separate, &unknown, false), separate);
    assert_value(
        &powdenest(&separate, &positive, false),
        &root(Expr::mul([x, y])),
    );
}

#[test]
#[allow(clippy::mutable_key_type)]
fn cse_is_deterministic_bottom_up_and_round_trips_guards() {
    let x = Expr::symbol("x");
    let held = Expr::apply("g", [x]);
    let first = Expr::apply("f", [held.clone()]);
    let roots = [
        Expr::apply("left", [first.clone(), held.clone(), Expr::symbol("tmp0")]),
        pow(&first, -1),
        Expr::apply("right", [first.clone()]),
    ];
    let (bindings, reduced) = cse_exprs(&roots, "tmp");
    assert_eq!(
        (bindings.clone(), reduced.clone()),
        cse_exprs(&roots, "tmp")
    );
    assert_eq!(bindings.len(), 2);
    assert_ne!(bindings[0].0.name(), "tmp0");
    assert_eq!(bindings[0].1, held);
    assert_eq!(
        bindings[1].1,
        Expr::apply("f", [Expr::symbol(bindings[0].0.name())])
    );
    let mut restored = reduced;
    for (symbol, value) in bindings.into_iter().rev() {
        let replacement = HashMap::from([(Expr::symbol(symbol.name()), value)]);
        for expression in &mut restored {
            *expression = substitute(expression, &replacement).unwrap();
        }
    }
    assert_eq!(restored, roots);
}

#[test]
fn nsimplify_recovers_exact_rationals_and_named_combinations() {
    use NamedConstant::{E, Ln2, Pi, PiSquared, Sqrt2, Sqrt3, Sqrt5};
    let p = Expr::exact_constant(ExactConstant::Pi);
    let sqrt_two = Expr::apply("sqrt", [Expr::integer(2)]);
    assert_eq!(nsimplify(1.0 / 7.0, 1e-14, &[]), Some(rat(1, 7)));
    assert_eq!(
        nsimplify(std::f64::consts::PI, 1e-14, &[Pi]),
        Some(p.clone())
    );
    assert_eq!(
        nsimplify(1.6449340668482264, 1e-14, &[PiSquared, Pi]),
        Some(Expr::mul([rat(1, 6), pow(&p, 2)]))
    );
    assert_eq!(
        nsimplify(1.0 + 2.0_f64.sqrt(), 1e-14, &[Sqrt2, E, Pi]),
        Some(Expr::add([Expr::integer(1), sqrt_two.clone()]))
    );
    let mix = (3.0 * std::f64::consts::PI + 2.0_f64.sqrt() - 2.0) / 5.0;
    let expected = Expr::add([
        Expr::mul([rat(3, 5), p]),
        Expr::mul([rat(1, 5), sqrt_two]),
        rat(-2, 5),
    ]);
    assert_eq!(nsimplify(mix, 1e-14, &[Pi, Sqrt2]), Some(expected.clone()));
    assert_eq!(nsimplify(mix, 1e-14, &[Sqrt2, Pi, Pi]), Some(expected));
    assert_eq!(
        nsimplify(std::f64::consts::E, 1e-14, &[E]),
        Some(Expr::apply("exp", [Expr::integer(1)]))
    );
    assert_eq!(
        nsimplify(3.0_f64.sqrt(), 1e-14, &[Sqrt3]),
        Some(Expr::apply("sqrt", [Expr::integer(3)]))
    );
    assert_eq!(
        nsimplify(5.0_f64.sqrt(), 1e-14, &[Sqrt5]),
        Some(Expr::apply("sqrt", [Expr::integer(5)]))
    );
    assert_eq!(
        nsimplify(std::f64::consts::LN_2, 1e-14, &[Ln2]),
        Some(Expr::apply("log", [Expr::integer(2)]))
    );
    assert!(nsimplify(f64::NAN, 1e-14, &[Pi]).is_none());
    assert!(nsimplify(0.5, 0.0, &[]).is_none());
}

#[test]
fn apart_splits_separable_repeated_and_mixed_linear_factors() {
    let vars = ["x", "y"].map(Symbol::new);
    let [x, y] = vars.each_ref().map(|symbol| Expr::symbol(symbol.name()));
    let x_plus = Expr::add([x.clone(), Expr::integer(1)]);
    let y_plus = Expr::add([y.clone(), Expr::integer(1)]);
    let separable = pow(&Expr::mul([pow(&x, 2), x_plus, y.clone(), y_plus]), -1);
    let split = apart_multivariate(&separable, &vars).unwrap();
    assert!(matches!(split.view(), ExprView::Add(terms) if terms.len() == 6));
    assert_value(&split, &separable);
    assert!(
        separable
            .domain_conditions()
            .iter()
            .all(|guard| split.domain_conditions().contains(guard))
    );

    let sum = Expr::add([x.clone(), y.clone()]);
    let difference = Expr::add([x.clone(), Expr::mul([Expr::integer(-1), y.clone()])]);
    let mixed = pow(&Expr::mul([sum, difference]), -1);
    let split = apart_multivariate(&mixed, &vars[..1]).unwrap();
    assert!(matches!(split.view(), ExprView::Add(terms) if terms.len() == 2));
    assert_value(&split, &mixed);
}

fn rational_coefficients(coefficients: &[i32]) -> impl Iterator<Item = BigRational> + '_ {
    coefficients
        .iter()
        .map(|&value| BigRational::from_integer(value.into()))
}

fn assert_indexed_jordan(a: &Matrix, coefficients: &[i32], real_count: usize) {
    let real = (0..real_count).map(|index| {
        AlgebraicExtension::from_root(
            &AlgebraicRoot::new(rational_coefficients(coefficients), index).unwrap(),
        )
    });
    let complex = (0..coefficients.len() - 1 - real_count).map(|index| {
        AlgebraicExtension::from_complex_root(
            &ComplexAlgebraicRoot::new(rational_coefficients(coefficients), index).unwrap(),
        )
    });
    let fields = real.chain(complex).collect::<Vec<_>>();
    let blocks = fields
        .iter()
        .map(|field| (field.generator_expr().clone(), field, 2))
        .collect::<Vec<_>>();
    assert_exact_jordan(a, &blocks);
}

fn assert_exact_jordan(a: &Matrix, blocks: &[(Expr, &AlgebraicExtension, usize)]) {
    let (p, j) = a.jordan_form().unwrap();
    assert_eq!(p.shape(), a.shape());
    assert_eq!(j.shape(), a.shape());
    let ap = a.mul(&p).unwrap();
    let pj = p.mul(&j).unwrap();
    let mut verified = vec![false; a.columns()];
    for (root, field, length) in blocks {
        let start = (0..a.columns())
            .find(|&col| !verified[col] && &j.entry(col, col).unwrap() == root)
            .unwrap();
        for (offset, checked) in verified[start..start + length].iter_mut().enumerate() {
            assert!(!*checked);
            *checked = true;
            let col = start + offset;
            for row in 0..a.rows() {
                let expected = if row == col {
                    root.clone()
                } else {
                    Expr::integer(u8::from(offset > 0 && row + 1 == col))
                };
                assert_eq!(j.entry(row, col).unwrap(), expected);
                assert_eq!(
                    field.from_expr(&ap.entry(row, col).unwrap()).unwrap(),
                    field.from_expr(&pj.entry(row, col).unwrap()).unwrap()
                );
            }
        }
        // One nonzero eigenvector per distinct root certifies the chains are independent.
        assert!((0..a.rows()).any(|row| {
            !field
                .from_expr(&p.entry(row, start).unwrap())
                .unwrap()
                .is_zero()
        }));
    }
    assert!(verified.into_iter().all(|value| value));
}

fn int_matrix<const R: usize, const C: usize>(entries: [[i32; C]; R]) -> Matrix {
    Matrix::from_rows(
        entries
            .into_iter()
            .map(|row| row.map(Expr::integer).into())
            .collect(),
    )
    .unwrap()
}

fn rat(numerator: i32, denominator: i32) -> Expr {
    Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
}

fn map_entries(matrix: &Matrix, mut map: impl FnMut(Expr) -> Expr) -> Matrix {
    Matrix::from_rows(
        (0..matrix.rows())
            .map(|row| {
                (0..matrix.columns())
                    .map(|col| map(matrix.entry(row, col).unwrap()))
                    .collect()
            })
            .collect(),
    )
    .unwrap()
}

#[allow(clippy::mutable_key_type)]
fn at(matrix: &Matrix, var: &Symbol, point: i32) -> Matrix {
    let values = HashMap::from([(Expr::symbol(var.name()), Expr::integer(point))]);
    map_entries(matrix, |entry| {
        simplify_elementary(&substitute(&entry, &values).unwrap()).unwrap()
    })
}

fn pow(base: &Expr, exponent: i32) -> Expr {
    Expr::pow(base.clone(), exponent).unwrap()
}

fn assert_matrix_value(actual: &Matrix, expected: &Matrix) {
    assert_eq!(actual.shape(), expected.shape());
    for row in 0..actual.rows() {
        for col in 0..actual.columns() {
            assert_value(
                &actual.entry(row, col).unwrap(),
                &expected.entry(row, col).unwrap(),
            );
        }
    }
}

#[allow(clippy::mutable_key_type)]
fn assert_value(actual: &Expr, expected: &Expr) {
    let difference = Expr::add([
        actual.clone(),
        Expr::mul([Expr::integer(-1), expected.clone()]),
    ]);
    let difference = Transformer::expand()
        .apply(&difference, &SymbolRegistry::default())
        .unwrap();
    if difference.as_rational().is_some_and(Zero::is_zero) {
        return;
    }
    let mut atoms = HashMap::new();
    let mut quadratic = None;
    difference.visit_unique(|node| {
        let radicand = match node.view() {
            ExprView::RationalPow { base, exponent }
                if exponent == &BigRational::new(1.into(), 2.into()) =>
            {
                base.as_rational().cloned()
            }
            ExprView::Function { function, args: [] } if function.name() == "I" => {
                Some(BigRational::from_integer((-1).into()))
            }
            _ => None,
        };
        if matches!(
            node.view(),
            ExprView::Function { .. } | ExprView::RationalPow { .. }
        ) {
            let next_atom = atoms.len();
            let atom = atoms
                .entry(node.clone())
                .or_insert_with(|| Expr::symbol(format!("__test_atom_{next_atom}")));
            if let Some(radicand) = radicand {
                let relation = (atom.clone(), radicand);
                assert!(quadratic.as_ref().is_none_or(|known| known == &relation));
                quadratic = Some(relation);
            }
        }
    });
    let algebraic =
        RationalFunction::from_expr_algebraic(&substitute(&difference, &atoms).unwrap()).unwrap();
    let zero = algebraic.is_zero()
        || quadratic.is_some_and(|(root, radicand)| {
            let relation = Expr::add([pow(&root, 2), Expr::from_normalized_rational(-radicand)]);
            let (divisor, _) =
                CompactPoly::from_polynomial(&Polynomial::from_expr(&relation).unwrap());
            let (numerator, _) = CompactPoly::from_polynomial(algebraic.numerator());
            numerator.div_exact(&divisor).unwrap().is_some()
        });
    assert!(
        zero,
        "exact values differ: {actual} versus {expected} (residual {difference})"
    );
}
