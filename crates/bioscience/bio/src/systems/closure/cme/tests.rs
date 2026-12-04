use symrs_core::expand;

use super::*;

#[test]
fn closes_asymmetric_bimolecular_cross_moment_in_declared_state_order() {
    let states = [Symbol::new("z"), Symbol::new("a")];
    let (x, y, rate) = (Expr::symbol("z"), Expr::symbol("a"), Expr::symbol("k"));
    let condition = DomainCondition::NonZero(rate.clone());
    let propensity = Expr::mul([rate.clone(), x, y]).with_domain_condition(condition.clone());
    let process = PolynomialJumpProcess::new(
        &states,
        &[(vec![BigInt::from(-1), BigInt::from(2)], propensity)],
    )
    .unwrap();
    let mut lookups = BTreeMap::new();
    let actual = process
        .closed_moment_rhs(&[1, 1], 2, |powers| {
            assert!((1..=2).contains(&powers.iter().sum::<u32>()));
            assert!(lookups.insert(powers.to_vec(), ()).is_none());
            Some(moment(powers))
        })
        .unwrap();

    let (a, b) = (moment(&[1, 0]), moment(&[0, 1]));
    let (xx, xy, yy) = (moment(&[2, 0]), moment(&[1, 1]), moment(&[0, 2]));
    let m21 = gaussian_cubic(&a, &b, xx, &xy);
    let m12 = gaussian_cubic(&b, &a, yy, &xy);
    // (X - 1)(Y + 2) - XY = 2X - Y - 2, multiplied by kXY.
    let expected = Expr::mul([
        rate,
        Expr::add([term(2, [m21]), term(-1, [m12]), term(-2, [xy])]),
    ])
    .with_domain_condition(condition);
    assert_eq!(expand(&actual).unwrap(), expand(&expected).unwrap());
    assert_eq!(lookups.len(), 5);
}

#[test]
fn exact_integer_increment_and_normalized_constant_moment() {
    let step = BigInt::from(10u32).pow(40);
    let process = PolynomialJumpProcess::new(
        &[Symbol::new("x")],
        &[(vec![step.clone()], Expr::integer(1))],
    )
    .unwrap();
    let actual = process
        .closed_moment_rhs(&[2], 1, |powers| {
            assert_eq!(powers, [1]);
            Some(moment(powers))
        })
        .unwrap();
    let expected = Expr::add([
        Expr::integer(step.pow(2)),
        Expr::mul([Expr::integer(2 * step), moment(&[1])]),
    ]);
    assert_eq!(actual, expected);
    assert_eq!(
        process
            .closed_moment_rhs(&[0], 0, |_| unreachable!())
            .unwrap(),
        Expr::integer(0),
    );
}

#[test]
fn canceled_generator_rows_keep_parameter_guards_and_require_no_moments() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let condition = DomainCondition::NonZero(a.clone());
    let combined = Expr::mul([Expr::add([a.clone(), b.clone()]), x.clone()])
        .with_domain_condition(condition.clone());
    let process = PolynomialJumpProcess::new(
        &[Symbol::new("x")],
        &[
            (vec![1.into()], combined),
            (vec![(-1).into()], Expr::mul([a, x.clone()])),
            (vec![(-1).into()], Expr::mul([b, x])),
        ],
    )
    .unwrap();
    let guarded_zero = Expr::integer(0).with_domain_condition(condition);
    for powers in [[0], [1]] {
        assert_eq!(
            process
                .closed_moment_rhs(&powers, 1, |_| unreachable!())
                .unwrap(),
            guarded_zero,
        );
    }
}

#[test]
fn rejects_duplicate_states_and_mismatched_dimensions() {
    let x = Symbol::new("x");
    assert_eq!(
        PolynomialJumpProcess::new(&[x.clone(), x.clone()], &[]).unwrap_err(),
        CmeError::DuplicateState { state: x.clone() },
    );
    assert_eq!(
        PolynomialJumpProcess::new(std::slice::from_ref(&x), &[(vec![], Expr::integer(1))])
            .unwrap_err(),
        CmeError::JumpDimension {
            channel: 0,
            actual: 0,
            expected: 1,
        },
    );
    let process = PolynomialJumpProcess::new(&[x], &[]).unwrap();
    assert_eq!(
        process.closed_moment_rhs(&[], 2, |_| unreachable!()),
        Err(CmeError::MomentDimension {
            actual: 0,
            expected: 1,
        }),
    );
}

#[test]
fn rejects_nonpolynomial_values_and_nested_guards_referencing_state() {
    let x = Expr::symbol("x");
    let states = [Symbol::new("x")];
    assert!(matches!(
        PolynomialJumpProcess::new(&states, &[(vec![1.into()], Expr::apply("f", [x.clone()]))]),
        Err(CmeError::Propensity {
            channel: 0,
            source: PolynomialError::UnsupportedExpression(_),
        }),
    ));
    let nested_guard = Expr::symbol("p").with_domain_condition(DomainCondition::NonZero(x));
    let guard = DomainCondition::predicate("abstract.guard", [nested_guard]);
    let guarded_zero = Expr::integer(0).with_domain_condition(guard);
    assert_eq!(
        PolynomialJumpProcess::new(&states, &[(vec![1.into()], guarded_zero)]).unwrap_err(),
        CmeError::StateDependentGuard {
            channel: 0,
            state: states[0].clone(),
        },
    );
}

#[test]
fn bounds_expansion_and_preserves_closure_errors() {
    let states = [Symbol::new("x")];
    let wide_base = Expr::add([
        Expr::symbol("x"),
        Expr::symbol("a"),
        Expr::symbol("b"),
        Expr::integer(1),
    ]);
    let large = Expr::pow(wide_base, 32).unwrap();
    assert_eq!(
        PolynomialJumpProcess::new(&states, &[(vec![1.into()], large)]).unwrap_err(),
        CmeError::Limit {
            resource: "propensity expansion terms",
            limit: 256,
        },
    );
    let process =
        PolynomialJumpProcess::new(&states, &[(vec![1.into()], Expr::integer(1))]).unwrap();
    assert_eq!(
        process.closed_moment_rhs(&[4097], 1, |_| unreachable!()),
        Err(CmeError::Limit {
            resource: "generator term products",
            limit: 4096,
        }),
    );
    assert_eq!(
        process.closed_moment_rhs(&[2], 1, |_| None),
        Err(CmeError::Closure(ClosureError::MissingMoment {
            powers: vec![1],
        })),
    );
}

#[test]
fn rejects_generator_exponent_overflow_in_an_unshifted_coordinate() {
    let states = [Symbol::new("x"), Symbol::new("y")];
    let process =
        PolynomialJumpProcess::new(&states, &[(vec![1.into(), 0.into()], Expr::symbol("y"))])
            .unwrap();
    assert_eq!(
        process.closed_moment_rhs(&[1, u32::MAX], 2, |_| unreachable!()),
        Err(CmeError::ExponentOverflow),
    );
}

fn moment(powers: &[u32]) -> Expr {
    Expr::apply("abstract_moment", powers.iter().copied().map(Expr::integer))
}

fn gaussian_cubic(repeated: &Expr, other: &Expr, second: Expr, mixed: &Expr) -> Expr {
    Expr::add([
        term(1, [second, other.clone()]),
        term(2, [mixed.clone(), repeated.clone()]),
        term(-2, [Expr::pow(repeated.clone(), 2).unwrap(), other.clone()]),
    ])
}

fn term<const N: usize>(coefficient: i32, factors: [Expr; N]) -> Expr {
    Expr::mul(std::iter::once(Expr::integer(coefficient)).chain(factors))
}
