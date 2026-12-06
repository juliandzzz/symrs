use std::{array, collections::HashMap, f64::consts::TAU, ops::Mul};

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::optimize_for_evaluation;
use symrs::real_geometry::{CadLimits, formula::RealFormula};
use symrs::{
    DomainCondition, Expr, Polynomial, RationalFunction, RealAlgebraic, Symbol, SymbolicExprMatrix,
    UniPolynomial,
};
use symrs_control::{
    ControlError,
    riccati::{lqr_family, solve_lqr, solve_lyapunov, verify_lqr_candidate},
    routh::RouthTable,
    state_space::StateSpace,
};

#[test]
fn routh_matches_independent_roots_and_exact_hurwitz_minors() {
    let cases: &[(&str, &[i64], usize, usize, usize)] = &[
        ("linear", &[1, 2], 0, 0, 0),
        ("stable complex", &[1, 8, 38, 98, 157, 130], 0, 0, 0),
        ("unstable complex", &[1, -3, 2, 16, -16], 3, 0, 0),
        ("initial zero pivot", &[1, 0, 2, 1, 1], 2, 0, 1),
        ("computed zero pivot", &[1, 1, 2, 2, 1], 2, 0, 1),
        ("zero row, off-axis", &[1, 2, -1, -2], 1, 0, 0),
        ("zero row, one axis pair", &[1, 2, 1, 2], 0, 2, 0),
        ("zero row, two axis pairs", &[1, 0, 5, 0, 4], 0, 4, 0),
        ("zero root", &[1, 3, 2, 0], 0, 1, 0),
        (
            "initial pivot and axis pair",
            &[1, 0, -4, -10, -11, -10, -6],
            1,
            2,
            1,
        ),
        (
            "computed pivot and axis pair",
            &[1, -2, 0, 0, 9, 2, 10],
            2,
            2,
            1,
        ),
    ];
    for &(name, coefficients, right, axis, pivots) in cases {
        let roots = durand_kerner(&coefficients.iter().map(|&c| c as f64).collect::<Vec<_>>());
        let (actual_right, actual_axis) = count_roots(&roots);
        assert_eq!(
            (actual_right, actual_axis),
            (right, axis),
            "root oracle: {name}"
        );
        let table = routh(coefficients);
        assert_eq!(table.infinitesimal_pivots().len(), pivots, "{name}");
        assert_eq!(routh_sign_changes(&table), right, "{name}");
        assert_eq!(
            table.is_stable_at(&[], CadLimits::default()).unwrap(),
            right == 0 && axis == 0,
            "{name}",
        );
        assert_eq!(
            table
                .stability_inequalities()
                .map(|entry| exact(entry, &[]))
                .collect::<Vec<_>>(),
            hurwitz_tests(&coefficients.iter().copied().map(q).collect::<Vec<_>>()),
            "{name}",
        );
    }
}

#[test]
fn simple_and_repeated_axis_poles_fail_strict_hurwitz_even_with_positive_display_rows() {
    for (coefficients, multiplicity) in [(&[1, 0, 5, 0, 4][..], 1), (&[1, 0, 2, 0, 1][..], 2)] {
        let mut polynomial = coefficients.to_vec();
        for _ in 0..multiplicity {
            assert_eq!(evaluate_at_i(&polynomial), [0, 0]);
            let degree = polynomial.len() - 1;
            polynomial = polynomial[..degree]
                .iter()
                .enumerate()
                .map(|(index, value)| value * (degree - index) as i64)
                .collect();
        }
        assert_ne!(evaluate_at_i(&polynomial), [0, 0]);
        let table = routh(coefficients);
        assert!(table.rows().all(|row| exact(&row[0], &[]).is_positive()));
        assert!(!table.is_stable_at(&[], CadLimits::default()).unwrap());
    }
}

#[test]
fn repeated_axis_eigenvalues_require_a_state_space_semisimplicity_check() {
    let semisimple = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]];
    let jordan = [[0, -1, 1, 0], [1, 0, 0, 1], [0, 0, 0, -1], [0, 0, 1, 0]];
    let s = Symbol::new("s");
    let axis_pair = Expr::add([
        Expr::pow(Expr::symbol(s.name()), 2).unwrap(),
        Expr::integer(1),
    ]);
    let expected = Polynomial::from_expr(&Expr::pow(axis_pair, 2).unwrap()).unwrap();
    for a in [semisimple, jordan] {
        let system = StateSpace::new(ints(a), ints([[0]; 4]), ints([[0; 4]]), ints([[0]])).unwrap();
        let characteristic = system.characteristic_polynomial(&s).unwrap();
        assert_eq!(Polynomial::from_expr(&characteristic).unwrap(), expected);
    }
    // A² + I annihilates the uncoupled oscillators. The coupled realization
    // needs (A² + I)² and therefore has Jordan blocks on the imaginary axis.
    let axis_factor = |a| {
        let a2 = square(a);
        array::from_fn(|i| array::from_fn(|j| a2[i][j] + i64::from(i == j)))
    };
    assert_eq!(axis_factor(semisimple), [[0; 4]; 4]);
    let nilpotent = axis_factor(jordan);
    assert_ne!(nilpotent, [[0; 4]; 4]);
    assert_eq!(square(nilpotent), [[0; 4]; 4]);
}

#[test]
fn nested_infinitesimals_preserve_axis_factors_and_strict_rhp_count() {
    // (s + 3)(s + 2)(s - 1)(s - 2)^2(s^2 + 4). The repeated positive root
    // belongs to the RHP twice; the exact axis pair contributes no signs.
    let table = routh(&[1, 0, -7, 6, -16, 0, 112, -96]);
    assert_eq!(table.infinitesimal_pivots().len(), 2);
    assert_eq!(routh_sign_changes(&table), 3);
    assert!(!table.is_stable_at(&[], CadLimits::default()).unwrap());
}

#[test]
fn exact_parameter_specialization_preserves_hurwitz_boundaries_and_input_domain() {
    let t = Expr::symbol("t");
    let scale = Expr::mul([Expr::symbol("a"), Expr::pow(Expr::symbol("b"), -1).unwrap()]);
    let table = RouthTable::new(
        &[
            Expr::integer(1),
            Expr::integer(2),
            Expr::integer(1),
            Expr::add([Expr::integer(2), t]),
        ]
        .map(|c| Expr::mul([c, scale.clone()])),
    )
    .unwrap();
    let eps = BigRational::new(1.into(), num_bigint::BigInt::from(10).pow(40));
    let limits = CadLimits::default();
    let names = ["a", "b", "t"].map(Symbol::new);
    for t in [-eps.clone(), q(0), eps.clone()] {
        let coefficients = [q(1), q(2), q(1), q(2) + &t];
        let strictly_hurwitz = hurwitz_tests(&coefficients).iter().all(Signed::is_positive);
        assert_eq!(strictly_hurwitz, t.is_negative());
        for (a, b) in [
            (eps.clone(), q(1)),
            (-eps.clone(), q(1)),
            (q(1), -eps.clone()),
            (q(0), q(1)),
            (q(1), q(0)),
        ] {
            let expected = strictly_hurwitz && !a.is_zero() && !b.is_zero();
            let sample = array::from_fn::<_, 3, _>(|i| (names[i].clone(), [&a, &b, &t][i].clone()));
            assert_eq!(
                table.is_stable_at(&sample, limits).unwrap(),
                expected,
                "{sample:?}"
            );
        }
    }
    assert!(matches!(
        table.is_stable_at(
            &[(names[0].clone(), q(1)), (names[1].clone(), q(1))],
            limits
        ),
        Err(ControlError::Geometry(_))
    ));
    let projected = table.project_stability(&names[..2], limits).unwrap();
    for (t, expected) in [(-eps.clone(), true), (q(0), false), (eps, false)] {
        assert_eq!(evaluate(&projected, &[(names[2].clone(), t)]), expected);
    }
}

#[test]
fn transfer_cancellation_does_not_remove_hidden_unstable_state_modes() {
    for (b, c, ranks) in [
        ([[1], [1]], [[0, 1]], (2, 1)),
        ([[0], [1]], [[1, 1]], (1, 2)),
    ] {
        let system =
            StateSpace::new(ints([[1, 0], [0, -2]]), ints(b), ints(c), ints([[0]])).unwrap();
        let s = Symbol::new("s");
        let transfer = system.transfer_matrix(&s).unwrap();
        // The canceled rational function extends through +1, but the realization
        // was built on the resolvent domain and must still exclude that point.
        assert_eq!(
            exact(&transfer.entry(0, 0).unwrap(), &[(s.clone(), q(1))]),
            q(1) / q(3)
        );
        assert!(domain_at(&transfer, &[(s.clone(), q(0))]));
        assert!(!domain_at(&transfer, &[(s.clone(), q(1))]));
        assert!(!domain_at(&transfer, &[(s.clone(), q(-2))]));
        assert_eq!(
            (
                system.controllability_rank().unwrap(),
                system.observability_rank().unwrap()
            ),
            ranks
        );
        let characteristic = system.characteristic_polynomial(&s).unwrap();
        let polynomial = Polynomial::from_expr(&characteristic).unwrap();
        let coefficients = UniPolynomial::from_polynomial(&polynomial, &s, 2).unwrap();
        assert_eq!(coefficients.degree(), Some(2));
        let monic = [2, 1, 0].map(|power| coefficients.coefficient(power).to_f64().unwrap());
        assert_eq!(monic, [1.0, 1.0, -2.0]);
        assert_eq!(count_roots(&durand_kerner(&monic)), (1, 0));
    }
}

#[test]
fn lyapunov_residual_is_exact_and_sylvester_checks_the_stability_precondition() {
    let a = [[-1, 2, 1], [0, -2, -1], [0, 0, -3]];
    let weight = [[4, 1, 1], [1, 3, -1], [1, -1, 2]];
    let p = entries(&solve_lyapunov(&ints(a), &ints(weight)).unwrap(), |entry| {
        exact(&entry, &[])
    });
    assert_eq!(
        lyapunov_residual(&a.map(|row| row.map(q)), &p, &weight.map(|row| row.map(q))),
        array::from_fn(|_| array::from_fn(|_| q(0)))
    );
    assert_eq!(p, array::from_fn(|i| array::from_fn(|j| p[j][i].clone())));
    assert!(sylvester_minors(&p).iter().all(Signed::is_positive));

    // A unique solution need not be positive definite when A is not Hurwitz.
    let a = [[2, 1], [0, -3]];
    let weight = [[1, 0], [0, 1]];
    let p = entries(&solve_lyapunov(&ints(a), &ints(weight)).unwrap(), |entry| {
        exact(&entry, &[])
    });
    assert_eq!(
        lyapunov_residual(&a.map(|row| row.map(q)), &p, &weight.map(|row| row.map(q))),
        array::from_fn(|_| array::from_fn(|_| q(0)))
    );
    assert!(sylvester_minors(&p)[0].is_negative());

    let t = Symbol::new("t");
    let p = solve_lyapunov(
        &expr_matrix([
            [Expr::integer(-1), Expr::integer(1)],
            [Expr::integer(0), Expr::symbol(t.name())],
        ]),
        &ints(weight),
    )
    .unwrap();
    for value in [-2, 2] {
        let sample = [(t.clone(), q(value))];
        assert!(domain_at(&p, &sample));
        let specialized = entries(&p, |entry| exact(&entry, &sample));
        let a = [[-1, 1], [0, value]].map(|row| row.map(q));
        assert_eq!(
            lyapunov_residual(&a, &specialized, &weight.map(|row| row.map(q))),
            array::from_fn(|_| array::from_fn(|_| q(0)))
        );
    }
    for value in [0, 1] {
        assert!(!domain_at(&p, &[(t.clone(), q(value))]));
        assert!(matches!(
            solve_lyapunov(&ints([[-1, 1], [0, value]]), &ints(weight)),
            Err(ControlError::Matrix(_))
        ));
    }
    assert!(matches!(
        solve_lyapunov(&ints([[0, -1], [1, 0]]), &ints(weight)),
        Err(ControlError::Matrix(_))
    ));
}

#[test]
fn care_solution_satisfies_direct_residual_sylvester_and_closed_loop_root_checks() {
    let cases = [
        ([[0, 1], [0, 0]], [0, 1], [[2, 0], [0, 1]], 1, true),
        ([[-1, 0], [0, -2]], [0, 0], [[0, 0], [0, 4]], 1, false),
    ];
    for (a, b, weight, r, positive_definite) in cases {
        let solution =
            solve_lqr(&ints(a), &ints(b.map(|v| [v])), &ints(weight), &ints([[r]])).unwrap();
        let p: [[f64; 2]; 2] = entries(solution.riccati_matrix(), numeric);
        let [k]: [[f64; 2]; 1] = entries(solution.feedback_gain(), numeric);
        let a = a.map(|row| row.map(|v| v as f64));
        let b = b.map(|v| v as f64);
        let r = r as f64;
        let weight = weight.map(|row| row.map(|v| v as f64));
        let pb = p.map(|row| row[0] * b[0] + row[1] * b[1]);
        assert!((p[0][1] - p[1][0]).abs() < 1e-12);
        let residual = lyapunov_residual(&a, &p, &weight);
        for i in 0..2 {
            assert!((k[i] - pb[i] / r).abs() < 1e-12);
            for j in 0..2 {
                let error = residual[i][j] - pb[i] * pb[j] / r;
                assert!(error.abs() < 1e-11, "CARE residual at ({i},{j}): {error:e}");
            }
        }
        assert!((p[0][0] > 1e-12 && det2(p) > 1e-12) == positive_definite);
        if !positive_definite {
            assert!(p[0][0].abs() < 1e-12 && det2(p).abs() < 1e-12 && p[1][1] > 0.0);
        }
        let closed: [[f64; 2]; 2] = array::from_fn(|i| array::from_fn(|j| a[i][j] - b[i] * k[j]));
        let roots = durand_kerner(&[1.0, -closed[0][0] - closed[1][1], det2(closed)]);
        assert_eq!(count_roots(&roots), (0, 0));
    }
}

#[test]
fn care_certificate_distinguishes_residual_from_valid_weights_and_stabilization() {
    let (a, b, zero, r) = (ints([[1]]), ints([[1]]), ints([[0]]), ints([[1]]));
    // Both P=0 and P=2 solve 2P-P²=0; only P=2 makes A-BK Hurwitz.
    assert_eq!(
        verify_lqr_candidate(&a, &b, &zero, &r, &zero).unwrap(),
        RealFormula::False
    );
    assert_eq!(
        verify_lqr_candidate(&a, &b, &zero, &r, &ints([[2]])).unwrap(),
        RealFormula::True
    );

    // Dense manufactured CARE: P=[[2, 1], [1, 2]] gives K=[1, 1]
    // and closed-loop poles −3 and −4. Verify the residual directly in Q.
    let dense_a = [[-2, 2], [1, -3]];
    let dense_q = [[9, 2], [2, 11]];
    let dense_p = [[2, 1], [1, 2]];
    let p_exact = dense_p.map(|row| row.map(q));
    let before_feedback = lyapunov_residual(
        &dense_a.map(|row| row.map(q)),
        &p_exact,
        &dense_q.map(|row| row.map(q)),
    );
    // P B R⁻¹ Bᵀ P is the all-3 matrix since P B=[3, 3]ᵀ and R=3.
    assert_eq!(
        before_feedback,
        array::from_fn(|_| array::from_fn(|_| q(3)))
    );
    assert_eq!(sylvester_minors(&p_exact), [q(2), q(3)]);
    assert_eq!(
        sylvester_minors(&dense_q.map(|row| row.map(q))),
        [q(9), q(95)]
    );
    assert_eq!(
        verify_lqr_candidate(
            &ints(dense_a),
            &ints([[1], [1]]),
            &ints(dense_q),
            &ints([[3]]),
            &ints(dense_p)
        )
        .unwrap(),
        RealFormula::True
    );

    // A=-I, B=0, P=Q/2 gives an exact residual but Q has eigenvalue -2.
    let weight = [[2, 4], [4, 2]];
    assert_eq!(
        sylvester_minors(&weight.map(|row| row.map(q))),
        [q(2), q(-12)]
    );
    assert_eq!(
        verify_lqr_candidate(
            &ints([[-1, 0], [0, -1]]),
            &ints([[0], [0]]),
            &ints(weight),
            &r,
            &ints([[1, 2], [2, 1]])
        )
        .unwrap(),
        RealFormula::False
    );
    assert_eq!(
        verify_lqr_candidate(&a, &b, &zero, &zero, &zero).unwrap(),
        RealFormula::False
    );
    assert!(matches!(
        solve_lqr(&zero, &zero, &zero, &r),
        Err(ControlError::NoStabilizingLqr)
    ));

    let name = Symbol::new("a");
    let family = lqr_family(&expr_matrix([[Expr::symbol(name.name())]]), &zero, &r, &r).unwrap();
    let region = family.stability_region(CadLimits::default()).unwrap();
    let eps = BigRational::new(1.into(), num_bigint::BigInt::from(10).pow(30));
    for (value, expected) in [(-eps.clone(), true), (q(0), false), (eps, false)] {
        assert_eq!(evaluate(&region, &[(name.clone(), value)]), expected);
    }
}

fn square<const N: usize>(a: [[i64; N]; N]) -> [[i64; N]; N] {
    array::from_fn(|i| array::from_fn(|j| (0..N).map(|k| a[i][k] * a[k][j]).sum()))
}

fn routh(coefficients: &[i64]) -> RouthTable {
    RouthTable::new(
        &coefficients
            .iter()
            .copied()
            .map(Expr::integer)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn routh_sign_changes(table: &RouthTable) -> usize {
    let signs = table
        .rows()
        .map(|row| {
            let value = RationalFunction::from_expr_algebraic(&row[0]).unwrap();
            leading_sign(value.numerator(), table.infinitesimal_pivots())
                == leading_sign(value.denominator(), table.infinitesimal_pivots())
        })
        .collect::<Vec<_>>();
    signs.windows(2).filter(|pair| pair[0] != pair[1]).count()
}

fn leading_sign(polynomial: &Polynomial, pivots: &[Symbol]) -> bool {
    let variables = polynomial.variables();
    let (_, coefficient) = polynomial
        .terms()
        .min_by_key(|(powers, _)| {
            pivots
                .iter()
                .rev()
                .map(|pivot| variables.binary_search(pivot).map_or(0, |i| powers[i]))
                .collect::<Vec<_>>()
        })
        .expect("the regularized first column is nonzero");
    coefficient.is_positive()
}

fn evaluate_at_i(coefficients: &[i64]) -> [i64; 2] {
    coefficients
        .iter()
        .fold([0, 0], |[re, im], value| [value - im, re])
}

fn hurwitz_tests(monic: &[BigRational]) -> Vec<BigRational> {
    let degree = monic.len() - 1;
    (1..degree)
        .map(|size| {
            determinant(size, |row, col| {
                (2 * row + 1)
                    .checked_sub(col)
                    .and_then(|i| monic.get(i))
                    .cloned()
                    .unwrap_or_else(BigRational::zero)
            })
        })
        .chain([monic[degree].clone()])
        .collect()
}

fn sylvester_minors<const N: usize>(matrix: &[[BigRational; N]; N]) -> Vec<BigRational> {
    (1..=N)
        .map(|size| determinant(size, |i, j| matrix[i][j].clone()))
        .collect()
}

fn determinant(size: usize, entry: impl Fn(usize, usize) -> BigRational) -> BigRational {
    let mut m: Vec<Vec<_>> = (0..size)
        .map(|i| (0..size).map(|j| entry(i, j)).collect())
        .collect();
    let mut determinant = BigRational::one();
    for k in 0..size {
        let Some(pivot) = (k..size).find(|&i| !m[i][k].is_zero()) else {
            return BigRational::zero();
        };
        if pivot != k {
            m.swap(k, pivot);
            determinant = -determinant;
        }
        let (done, rest) = m.split_at_mut(k + 1);
        let row = &done[k];
        determinant *= &row[k];
        for target in rest {
            let factor = &target[k] / &row[k];
            for j in k + 1..size {
                target[j] -= &factor * &row[j];
            }
        }
    }
    determinant
}

fn det2([[a, b], [c, d]]: [[f64; 2]; 2]) -> f64 {
    a * d - b * c
}

fn lyapunov_residual<T, const N: usize>(
    a: &[[T; N]; N],
    p: &[[T; N]; N],
    weight: &[[T; N]; N],
) -> [[T; N]; N]
where
    T: Clone + Mul<Output = T> + std::ops::Add<Output = T>,
{
    array::from_fn(|i| {
        array::from_fn(|j| {
            (0..N).fold(weight[i][j].clone(), |sum, k| {
                sum + a[k][i].clone() * p[k][j].clone() + p[i][k].clone() * a[k][j].clone()
            })
        })
    })
}

fn count_roots(roots: &[[f64; 2]]) -> (usize, usize) {
    const AXIS_TOLERANCE: f64 = 1e-9;
    (
        roots.iter().filter(|z| z[0] > AXIS_TOLERANCE).count(),
        roots
            .iter()
            .filter(|z| z[0].abs() <= AXIS_TOLERANCE)
            .count(),
    )
}

fn durand_kerner(monic: &[f64]) -> Vec<[f64; 2]> {
    let degree = monic.len() - 1;
    let radius = 1.0 + monic[1..].iter().map(|c| c.abs()).fold(0.0, f64::max);
    let mut roots: Vec<_> = (0..degree)
        .map(|k| {
            let (sin, cos) = (TAU * (k as f64 + 0.17) / degree as f64).sin_cos();
            [radius * cos, radius * sin]
        })
        .collect();
    for _ in 0..1_000 {
        let mut displacement: f64 = 0.0;
        for i in 0..degree {
            let [x, y] = roots[i];
            let [a, b] = monic.iter().fold([0.0, 0.0], |value, &c| {
                let [re, im] = cmul(value, [x, y]);
                [re + c, im]
            });
            let [c, d] = roots
                .iter()
                .enumerate()
                .filter(|&(j, _)| i != j)
                .fold([1.0, 0.0], |product, (_, &[re, im])| {
                    cmul(product, [x - re, y - im])
                });
            let norm = c * c + d * d;
            let dx = (a * c + b * d) / norm;
            let dy = (b * c - a * d) / norm;
            let step = dx.hypot(dy);
            assert!(
                step.is_finite(),
                "root oracle became singular for {monic:?}"
            );
            roots[i] = [x - dx, y - dy];
            displacement = displacement.max(step);
        }
        if displacement < 1e-13 {
            // Reconstruct p from the roots, so convergence alone cannot silently
            // accept spurious or missing roots.
            let mut reconstructed = vec![[1.0, 0.0]];
            for &[x, y] in &roots {
                reconstructed.push([0.0, 0.0]);
                for j in (1..reconstructed.len()).rev() {
                    let [re, im] = cmul(reconstructed[j - 1], [-x, -y]);
                    reconstructed[j][0] += re;
                    reconstructed[j][1] += im;
                }
            }
            for (&[re, im], &coefficient) in reconstructed.iter().zip(monic) {
                assert!(
                    (re - coefficient).hypot(im) < 1e-10 * coefficient.abs().max(1.0),
                    "root reconstruction: {monic:?}, {roots:?}"
                );
            }
            return roots;
        }
    }
    panic!("root oracle did not converge for {monic:?}: {roots:?}");
}

fn cmul([a, b]: [f64; 2], [c, d]: [f64; 2]) -> [f64; 2] {
    [a * c - b * d, a * d + b * c]
}

fn domain_at(matrix: &SymbolicExprMatrix, values: &[(Symbol, BigRational)]) -> bool {
    matrix
        .domain_conditions()
        .iter()
        .all(|condition| match condition {
            DomainCondition::NonZero(value) => !exact(value, values).is_zero(),
            other => panic!("unexpected matrix guard {other:?}"),
        })
}

fn evaluate(formula: &RealFormula, sample: &[(Symbol, BigRational)]) -> bool {
    let sample = sample
        .iter()
        .map(|(name, value)| {
            (
                name.clone(),
                RealAlgebraic::from_rational(value.clone()).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    formula.evaluate(&sample, CadLimits::default()).unwrap()
}

fn exact(expression: &Expr, values: &[(Symbol, BigRational)]) -> BigRational {
    RationalFunction::from_expr_algebraic(expression)
        .unwrap()
        .evaluate(&values.iter().cloned().collect::<HashMap<_, _>>())
        .unwrap()
}

fn numeric(expression: Expr) -> f64 {
    optimize_for_evaluation(&expression)
        .unwrap()
        .eval_point_f64(&[])
        .unwrap()
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

fn ints<const M: usize, const N: usize>(matrix: [[i64; N]; M]) -> SymbolicExprMatrix {
    expr_matrix(matrix.map(|row| row.map(Expr::integer)))
}

fn expr_matrix<const M: usize, const N: usize>(matrix: [[Expr; N]; M]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_triplets(
        M,
        N,
        matrix.into_iter().enumerate().flat_map(|(i, row)| {
            row.into_iter()
                .enumerate()
                .map(move |(j, value)| (i, j, value))
        }),
    )
    .unwrap()
}

fn entries<T, const M: usize, const N: usize>(
    matrix: &SymbolicExprMatrix,
    evaluate: impl Fn(Expr) -> T,
) -> [[T; N]; M] {
    assert_eq!(matrix.shape(), (M, N));
    array::from_fn(|i| array::from_fn(|j| evaluate(matrix.entry(i, j).unwrap())))
}
