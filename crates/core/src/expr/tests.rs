use super::*;
use num_traits::{One, Zero};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::ops::Neg;

#[test]
fn arithmetic_operators_use_canonical_constructors() {
    let [a, b, x] = [sym("a"), sym("b"), sym("x")];
    let linear = Expr::add([Expr::mul([a.clone(), x.clone()]), b]);
    assert_eq!(&a * &x + sym("b"), linear);
    assert_eq!(
        2 * &x - 1,
        Expr::add([Expr::mul([int(2), x.clone()]), int(-1)])
    );
    assert_eq!(1 - &x, Expr::add([int(1), Expr::neg(x.clone())]));
    assert_eq!(-(&x), Expr::mul([int(-1), x.clone()]));
    assert_eq!(-x.clone(), Expr::neg(x));
}

#[test]
fn arithmetic_accepts_every_owned_borrowed_and_integer_pair() {
    let [x, y] = [sym("x"), sym("y")];
    let sum = Expr::add([x.clone(), y.clone()]);
    assert_eq!(
        [
            x.clone() + y.clone(),
            x.clone() + &y,
            &x + y.clone(),
            &x + &y
        ],
        [sum.clone(), sum.clone(), sum.clone(), sum]
    );
    let difference = Expr::add([x.clone(), Expr::neg(y.clone())]);
    assert_eq!(
        [
            x.clone() - y.clone(),
            x.clone() - &y,
            &x - y.clone(),
            &x - &y
        ],
        [
            difference.clone(),
            difference.clone(),
            difference.clone(),
            difference
        ]
    );
    let product = Expr::mul([x.clone(), y.clone()]);
    assert_eq!(
        [
            x.clone() * y.clone(),
            x.clone() * &y,
            &x * y.clone(),
            &x * &y
        ],
        [product.clone(), product.clone(), product.clone(), product]
    );

    let sum = Expr::add([x.clone(), int(i64::MIN)]);
    assert_eq!(
        [
            x.clone() + i64::MIN,
            &x + i64::MIN,
            i64::MIN + x.clone(),
            i64::MIN + &x
        ],
        [sum.clone(), sum.clone(), sum.clone(), sum]
    );
    let difference = Expr::add([x.clone(), Expr::neg(int(i64::MIN))]);
    assert_eq!(x.clone() - i64::MIN, difference);
    assert_eq!(&x - i64::MIN, difference);
    let reverse_difference = Expr::add([int(i64::MIN), Expr::neg(x.clone())]);
    assert_eq!(i64::MIN - x.clone(), reverse_difference);
    assert_eq!(i64::MIN - &x, reverse_difference);
    let product = Expr::mul([x.clone(), int(i64::MIN)]);
    assert_eq!(
        [
            x.clone() * i64::MIN,
            &x * i64::MIN,
            i64::MIN * x.clone(),
            i64::MIN * &x
        ],
        [product.clone(), product.clone(), product.clone(), product]
    );
}

#[test]
fn division_keeps_domain_conditions_through_cancellation() -> Result<(), ExprError> {
    let [x, y, z] = [sym("x"), sym("y"), sym("z")];
    let nonzero_z = DomainCondition::NonZero(z);
    let y = y.with_domain_condition(nonzero_z.clone());
    let quotient = x.div(&y)?;
    assert_eq!(quotient, Expr::mul([x, Expr::pow(y.clone(), -1)?]));
    let cancellation = y.div(&y)?;
    assert_eq!(cancellation.as_rational(), int(1).as_rational());
    assert_eq!(
        cancellation,
        int(1).with_conditions([
            DomainCondition::NonZero(sym("y")),
            DomainCondition::NonZero(y.clone()),
            nonzero_z
        ])
    );
    assert_eq!((&y - &y).domain_conditions(), y.domain_conditions());
    assert_eq!((int(0) * &y).domain_conditions(), y.domain_conditions());
    assert_eq!(y.div(&int(0)), Err(ExprError::UndefinedZeroPower));
    assert_eq!(rat(2, 4), Expr::rational(1, 2));
    assert_eq!(rat(1, 0), Err(ExprError::ZeroDenominator));
    Ok(())
}

fn hash(expr: &Expr) -> u64 {
    let mut hasher = DefaultHasher::new();
    expr.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn exact_rationals_reduce_and_reject_zero_denominators() {
    let reduced = BigRational::new((-3).into(), 4.into());
    let fraction = Expr::rational(6, -8).expect("valid denominator");
    assert_eq!(fraction.as_rational(), Some(&reduced));
    assert_eq!(Expr::rational(1, 0), Err(ExprError::ZeroDenominator));
    let raw = BigRational::new_raw(BigInt::from(6), BigInt::from(-8));
    assert_eq!(Expr::from_rational(raw), Ok(fraction));
    let raw_zero_denominator = BigRational::new_raw(BigInt::one(), BigInt::zero());
    assert_eq!(
        Expr::from_rational(raw_zero_denominator),
        Err(ExprError::ZeroDenominator)
    );
}

#[test]
fn named_exact_constants_are_distinct_and_roundtrip_without_approximation() {
    let constants = [
        (ExactConstant::EulerNumber, "E"),
        (ExactConstant::Pi, "Pi"),
        (ExactConstant::ImaginaryUnit, "I"),
    ];
    for (constant, name) in constants {
        let expression = Expr::exact_constant(constant);
        assert_eq!(expression, Expr::apply(name, []));
        assert_eq!(ExactConstant::from_name(name), Some(constant));
        assert_ne!(expression, Expr::symbol(name));
    }
    assert_ne!(
        Expr::exact_constant(ExactConstant::Pi),
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    );
    assert_eq!(ExactConstant::from_name("tau"), None);
}

#[test]
fn add_and_mul_are_canonical_and_collect_coefficients() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let xy = Expr::mul([x.clone(), y.clone()]);
    assert_eq!(
        Expr::add([x.clone(), x.clone()]),
        Expr::mul([Expr::integer(2), x.clone()])
    );
    assert_eq!(
        Expr::add([xy.clone(), Expr::mul([y.clone(), x.clone()])]),
        Expr::mul([Expr::integer(2), xy])
    );
    assert_eq!(
        Expr::mul([x.clone(), x.clone()]),
        Expr::pow(x.clone(), 2).expect("positive power")
    );
    assert_eq!(Expr::mul([Expr::integer(0), x.clone()]), Expr::integer(0));
    assert_eq!(
        Expr::add([y.clone(), x.clone()]),
        Expr::add([x.clone(), y.clone()])
    );
    let monomial = Expr::mul([int(2), x, y]);
    assert_eq!(Expr::add([monomial.clone()]), monomial);
}

#[test]
fn coefficient_cancellation_is_stable_under_reconstruction() {
    let x = Expr::symbol("x");
    let collected = Expr::add([
        Expr::mul([Expr::integer(2), x.clone()]),
        Expr::mul([Expr::integer(3), x.clone()]),
    ]);
    assert_eq!(collected, Expr::mul([Expr::integer(5), x.clone()]));
    assert_eq!(Expr::add([collected.clone()]), collected);

    let cancelled = Expr::add([
        Expr::mul([Expr::integer(1), x.clone()]),
        Expr::mul([Expr::integer(-1), x]),
    ]);
    assert_eq!(cancelled, Expr::integer(0));
    assert_eq!(Expr::add([cancelled.clone()]), cancelled);
}

#[test]
fn guards_do_not_prevent_value_normalization() {
    let x = Expr::symbol("x");
    let guarded_x = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
    let condition = DomainCondition::NonZero(x.clone());
    assert_eq!(
        Expr::add([x.clone(), guarded_x.clone()]),
        Expr::mul([Expr::integer(2), x.clone()]).with_domain_condition(condition.clone()),
    );
    assert_eq!(
        Expr::mul([x.clone(), guarded_x]),
        Expr::pow(x, 2)
            .expect("positive power")
            .with_domain_condition(condition),
    );
}

#[test]
fn exponent_cancellation_preserves_nonzero_domain() {
    let x = Expr::symbol("x");
    let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
    let product = Expr::mul([x.clone(), inverse]);
    assert_eq!(product.as_rational(), Some(&BigRational::one()));
    assert_eq!(
        product.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );
    assert_eq!(
        Expr::pow(x.clone(), 0)
            .expect("algebraic zero power")
            .domain_conditions(),
        &[]
    );
    assert_eq!(
        Expr::pow(Expr::integer(0), 0),
        Err(ExprError::UndefinedZeroPower)
    );
    assert_eq!(
        Expr::pow(Expr::integer(0), -3),
        Err(ExprError::UndefinedZeroPower)
    );

    let zero_times_inverse = Expr::mul([
        Expr::integer(0),
        Expr::pow(x.clone(), -1).expect("symbolic inverse"),
    ]);
    assert_eq!(zero_times_inverse.as_rational(), Some(&BigRational::zero()));
    assert_eq!(
        zero_times_inverse.domain_conditions(),
        &[DomainCondition::NonZero(x)]
    );
}

#[test]
fn guarded_exponent_cancellation_is_structurally_idempotent() {
    let x = Expr::symbol("x");
    let coefficient = Expr::integer(7);
    let product = Expr::mul([
        coefficient,
        Expr::pow(x.clone(), 2).expect("positive power"),
        Expr::pow(x.clone(), -2).expect("guarded inverse power"),
    ]);
    let rebuilt = Expr::mul([product.clone()]);

    assert_eq!(product, rebuilt);
    assert_eq!(
        product.as_rational(),
        Some(&BigRational::from_integer(7.into()))
    );
    assert_eq!(product.domain_conditions(), &[DomainCondition::NonZero(x)]);
}

#[test]
fn nested_integer_powers_preserve_the_original_domain() -> Result<(), ExprError> {
    let x = sym("x");
    let nonzero = DomainCondition::NonZero(x.clone());
    let sixth = x.pow_i64(6)?;
    assert_eq!(x.pow_i64(2)?.pow_i64(3)?, sixth);
    assert!(sixth.domain_conditions().is_empty());
    assert_eq!(x.pow_i64(3)?.pow_i64(-1)?, x.pow_i64(-3)?);
    assert_eq!(x.pow_i64(-2)?.pow_i64(3)?, x.pow_i64(-6)?);
    assert_eq!(
        x.pow_i64(-2)?.pow_i64(-3)?,
        sixth.with_domain_condition(nonzero.clone())
    );
    assert_eq!(
        x.pow_i64(-1)?.pow_i64(-1)?,
        x.with_domain_condition(nonzero)
    );
    Ok(())
}

#[test]
fn nested_powers_lift_existing_guards_off_the_base() -> Result<(), ExprError> {
    let x = sym("x");
    let guard = DomainCondition::NonZero(sym("y"));
    let guarded = x.with_domain_condition(guard.clone());
    assert_eq!(
        guarded.pow_i64(3)?.pow_i64(-1)?,
        x.pow_i64(-3)?.with_domain_condition(guard.clone())
    );
    let imported = Expr::from_structure(
        ExprStructure::Pow {
            base: guarded,
            exponent: 2.into(),
        },
        vec![],
    )
    .unwrap();
    assert_eq!(
        imported.pow_i64(3)?,
        x.pow_i64(6)?.with_domain_condition(guard)
    );
    Ok(())
}

#[test]
fn division_by_powers_cancels_without_simplification() -> Result<(), ExprError> {
    let [m, r] = [sym("M"), sym("r")];
    let cube = r.pow_i64(3)?;
    let reciprocal = int(1).div(&cube)?;
    let nonzero = DomainCondition::NonZero(r.clone());
    assert_eq!(reciprocal, r.pow_i64(-3)?);
    assert_eq!(
        reciprocal.domain_conditions(),
        std::slice::from_ref(&nonzero)
    );
    assert_eq!(
        m.div(&cube)? - &m * r.pow_i64(-3)?,
        int(0).with_domain_condition(nonzero.clone())
    );
    let square = r.pow_i64(2)?;
    assert_eq!(
        square.pow_i64(-1)? * square,
        int(1).with_domain_condition(nonzero)
    );
    Ok(())
}

#[test]
fn integer_powers_do_not_flatten_across_square_roots() -> Result<(), ExprError> {
    let x = sym("x");
    let half = BigRational::new(1.into(), 2.into());
    let square = x.pow_i64(2)?;
    let root_of_square = Expr::pow_rational(square.clone(), half.clone())?;
    assert!(matches!(root_of_square.view(), ExprView::RationalPow { base, .. } if base == &square));
    let root = Expr::pow_rational(x, half)?;
    let square_of_root = root.pow_i64(2)?;
    assert!(matches!(square_of_root.view(), ExprView::Pow { base, .. } if base == &root));
    assert_eq!(square_of_root.domain_conditions(), root.domain_conditions());
    Ok(())
}

#[test]
fn nested_powers_multiply_arbitrary_precision_exponents() -> Result<(), ExprError> {
    let huge = BigInt::from(10).pow(100);
    let combined = -BigInt::from(10).pow(200);
    for base in [sym("x"), int(2)] {
        let power = Expr::pow(base.clone(), huge.clone())?;
        let nested = Expr::pow(power, -huge.clone())?;
        assert_eq!(nested, Expr::pow(base, combined.clone())?);
    }
    Ok(())
}

#[test]
fn rational_powers_fold_exact_real_roots_without_approximation() {
    let cube_root = Expr::pow_rational(Expr::integer(-8), BigRational::new(1.into(), 3.into()))
        .expect("odd real cube root");
    assert_eq!(
        cube_root.as_rational(),
        Some(&BigRational::from_integer((-2).into()))
    );
    let two_thirds = Expr::pow_rational(Expr::integer(-8), BigRational::new(2.into(), 3.into()))
        .expect("even numerator over odd denominator");
    assert_eq!(
        two_thirds.as_rational(),
        Some(&BigRational::from_integer(4.into()))
    );
    let three_fourths = Expr::pow_rational(
        Expr::rational(81, 16).expect("positive rational"),
        BigRational::new(3.into(), 4.into()),
    )
    .expect("exact rational fourth root");
    assert_eq!(
        three_fourths.as_rational(),
        Some(&BigRational::new(27.into(), 8.into()))
    );
    let zero = Expr::pow_rational(Expr::integer(0), BigRational::new(2.into(), 3.into()))
        .expect("positive power of zero");
    assert_eq!(zero.as_rational(), Some(&BigRational::zero()));
    let negative_cube_power =
        Expr::pow_rational(Expr::integer(-8), BigRational::new((-1).into(), 3.into()))
            .expect("negative odd-root power");
    assert_eq!(
        negative_cube_power.as_rational(),
        Some(&BigRational::new((-1).into(), 2.into()))
    );
    assert_eq!(
        Expr::pow_rational(Expr::integer(0), BigRational::new((-1).into(), 3.into())),
        Err(ExprError::UndefinedZeroPower)
    );

    let irrational = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 2.into()))
        .expect("non-perfect root stays exact");
    assert!(matches!(
        irrational.view(),
        ExprView::RationalPow { base, exponent }
            if base == &int(2) && exponent == &BigRational::new(1.into(), 2.into())
    ));
}

#[test]
fn rational_power_exponents_canonicalize_and_preserve_real_domains() {
    let x = Expr::symbol("x");
    let exponent = BigRational::new_raw(2.into(), 6.into());
    let power = Expr::pow_rational(x.clone(), exponent).expect("reduced exponent");
    let same_power = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 3.into()))
        .expect("canonical exponent");
    assert_eq!(power, same_power);
    assert_eq!(hash(&power), hash(&same_power));
    assert_eq!(
        power.domain_conditions(),
        &[DomainCondition::predicate(
            REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
            [x.clone(), rat(1, 3).unwrap()]
        )]
    );
    assert!(
        matches!(power.view(), ExprView::RationalPow { exponent, .. } if exponent == &BigRational::new(1.into(), 3.into()))
    );

    let guarded = x
        .clone()
        .with_domain_condition(DomainCondition::NonZero(x.clone()));
    let zero_exponent = Expr::pow_rational(guarded, BigRational::zero())
        .expect("zero exponent preserves integer-power semantics");
    assert_eq!(zero_exponent.as_rational(), Some(&BigRational::one()));
    assert!(
        zero_exponent
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
    assert_eq!(
        Expr::pow_rational(Expr::integer(0), BigRational::zero()),
        Err(ExprError::UndefinedZeroPower)
    );
    assert_eq!(
        Expr::pow_rational(Expr::integer(-8), BigRational::new(1.into(), 2.into())),
        Err(ExprError::NegativeBaseEvenDenominator)
    );
}

#[test]
fn rational_powers_preserve_nesting_and_support_substitution() {
    let x = Expr::symbol("x");
    let inner = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 3.into()))
        .expect("odd-root power");
    let outer = Expr::pow_rational(inner.clone(), BigRational::new(3.into(), 2.into()))
        .expect("outer even-root power");
    assert!(matches!(outer.view(), ExprView::RationalPow { base, .. } if base == &inner));
    let flattened_candidate =
        Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).expect("square root");
    assert_ne!(outer, flattened_candidate);
    assert_eq!(outer.children(), std::slice::from_ref(&inner));

    let replacements = HashMap::from([(x, Expr::integer(-8))]);
    let substituted = crate::traversal::substitute(&inner, &replacements)
        .expect("substitution preserves exact rational-power construction");
    assert_eq!(
        substituted.as_rational(),
        Some(&BigRational::from_integer((-2).into()))
    );
}

#[test]
fn independently_built_shared_dags_compare_by_value_and_guards() {
    fn dag() -> Expr {
        (0..40).fold(sym("x"), |x, _| Expr::apply("f", [x.clone(), x]))
    }
    let (a, b) = (dag(), dag());
    assert!(!a.shares_value_node(&b));
    assert!(a == b);
    assert_eq!(a.cmp(&b), Ordering::Equal);
    assert_eq!(a.partial_cmp(&b), Some(Ordering::Equal));
    let wrap = |expr| (0..5).fold(expr, |x, _| Expr::apply("h", [x]));
    let shared = wrap(Expr::apply("g", [a.clone(), a.clone()]));
    let split = wrap(Expr::apply("g", [b.clone(), sym("z")]));
    assert!(shared != split);
    assert!(shared > split);
    let left = Expr::apply("g", [a, int(1)]);
    let right = Expr::apply("g", [b, int(2)]);
    assert!(left != right);
    assert!(left < right);
    let guarded = |arg| sym("x").with_domain_condition(DomainCondition::predicate("p", [arg]));
    assert!(guarded(left) < guarded(right));
}

#[test]
fn equality_hash_and_arc_sharing_are_consistent() {
    let x = Expr::symbol("x");
    let f = Expr::apply("f", [x.clone()]);
    let left = Expr::add([f.clone(), x.clone()]);
    let right = Expr::add([x.clone(), f]);
    assert_eq!(left, right);
    assert_eq!(hash(&left), hash(&right));
    let cloned = left.clone();
    assert!(left.shares_value_node(&cloned));
    assert!(!left.shares_value_node(&right));
    let x_from_left = left
        .children()
        .iter()
        .find(|child| child.as_symbol().is_some())
        .expect("symbol child");
    let function_arg = match left
        .children()
        .iter()
        .find(|child| matches!(child.view(), ExprView::Function { .. }))
        .expect("function child")
        .view()
    {
        ExprView::Function { args, .. } => &args[0],
        _ => unreachable!(),
    };
    assert!(x_from_left.shares_value_node(function_arg));
}

#[test]
fn function_construction_is_explicit_and_does_not_evaluate() {
    let x = Expr::symbol("x");
    let f = Expr::apply("f", [x.clone()]);
    assert!(matches!(
        f.view(),
        ExprView::Function { function, args: [arg] } if function.name() == "f" && arg == &x
    ));
    assert_eq!(Expr::apply("f", [x]), f);
}

#[test]
fn active_inverse_heads_attach_their_exact_real_domain_predicates() {
    let x = Expr::symbol("x");
    let active_heads = [
        ("ArcTan", Expr::arctan(x.clone())),
        ("ArcCot", Expr::arccot(x.clone())),
        ("ArcTanh", Expr::arctanh(x.clone())),
        ("ArcCoth", Expr::arccoth(x.clone())),
    ];
    for (expected_name, expression) in active_heads {
        let ExprView::Function { function, args } = expression.view() else {
            panic!("inverse constructor must produce a function node");
        };
        assert_eq!(function.name(), expected_name);
        assert_eq!(args, std::slice::from_ref(&x));
    }

    let all_real = [-2, -1, 0, 1, 2].map(Expr::integer);
    for argument in &all_real {
        assert!(
            Expr::arctan(argument.clone())
                .domain_conditions()
                .is_empty()
        );
        assert!(
            Expr::arccot(argument.clone())
                .domain_conditions()
                .is_empty()
        );
    }

    for value in [-2, -1, 0, 1, 2] {
        let argument = Expr::integer(value);
        assert_eq!(
            Expr::arctanh(argument.clone()).domain_conditions(),
            &[DomainCondition::predicate(
                REAL_OPEN_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument.clone()],
            )]
        );
        assert_eq!(
            Expr::arccoth(argument.clone()).domain_conditions(),
            &[DomainCondition::predicate(
                REAL_OUTSIDE_CLOSED_UNIT_INTERVAL_DOMAIN_PREDICATE,
                [argument],
            )]
        );
    }

    assert_eq!(Expr::apply("ArcTanh", [x.clone()]), Expr::arctanh(x));
}

#[test]
fn package_domains_compose_across_partial_function_applications() {
    let x = Expr::symbol("x");
    let sqrt_without_package_domain = Expr::apply("sqrt", [x.clone()]);
    assert!(sqrt_without_package_domain.domain_conditions().is_empty());

    let nonnegative_x = DomainCondition::predicate("real.nonnegative", [x.clone()]);
    let sqrt = sqrt_without_package_domain.with_domain_condition(nonnegative_x.clone());
    let positive_sqrt = DomainCondition::predicate("real.positive", [sqrt.clone()]);
    let log_of_sqrt = Expr::apply("log", [sqrt]).with_domain_condition(positive_sqrt.clone());

    assert!(log_of_sqrt.domain_conditions().contains(&nonnegative_x));
    assert!(log_of_sqrt.domain_conditions().contains(&positive_sqrt));
}

fn assuming_nonzero(value: Expr) -> Expr {
    int(1).with_domain_condition(DomainCondition::NonZero(value))
}

#[test]
fn nonzero_guards_split_products_and_keep_contradictions() -> Result<(), ExprError> {
    use DomainCondition::NonZero;
    let [x, y] = [sym("x"), sym("y")];
    assert_eq!(assuming_nonzero(int(3)), int(1));
    assert_eq!(
        assuming_nonzero(int(0)).domain_conditions(),
        &[NonZero(int(0))]
    );
    for scaled in [2 * &x, -&x, rat(-3, 5)? * &x] {
        assert_eq!(
            assuming_nonzero(scaled).domain_conditions(),
            &[NonZero(x.clone())]
        );
    }
    assert_eq!(
        assuming_nonzero(&x * y.pow_i64(3)?).domain_conditions(),
        &[NonZero(x.clone()), NonZero(y)]
    );
    let root = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into()))?;
    let guarded = assuming_nonzero(root.clone());
    assert_eq!(
        guarded,
        assuming_nonzero(x).with_conditions(root.domain_conditions().iter().cloned())
    );
    Ok(())
}

#[test]
fn nonzero_sums_remove_rational_content_and_common_laurent_factors() -> Result<(), ExprError> {
    use DomainCondition::NonZero;
    let [m, r] = [sym("M"), sym("r")];
    let linear = 2 * &m - &r;
    let expected = assuming_nonzero(linear.clone());
    assert_eq!(expected.domain_conditions(), &[NonZero(linear)]);
    for sum in [
        &m - rat(1, 2)? * &r,
        -&r + 2 * &m,
        &r - 2 * &m,
        rat(-2, 3)? * &m + rat(1, 3)? * &r,
    ] {
        assert_eq!(assuming_nonzero(sum), expected);
    }
    let restricted = expected.with_domain_condition(NonZero(r.clone()));
    for sum in [
        1 - 2 * &m * r.pow_i64(-1)?,
        rat(-1, 2)? * r.pow_i64(2)? + &m * &r,
    ] {
        assert_eq!(assuming_nonzero(sum), restricted);
    }
    let square = Expr::apply("cos", [sym("theta")]).pow_i64(2)?;
    assert_eq!(assuming_nonzero(-1 + &square), assuming_nonzero(1 - square));
    assert_eq!(assuming_nonzero(&m - &r), assuming_nonzero(&r - &m));
    Ok(())
}

#[test]
fn clearing_composite_denominators_recollects_their_coefficients() -> Result<(), ExprError> {
    let [x, y] = [sym("x"), sym("y")];
    let denominator = 2 * &x;
    let sum = int(1).div(&denominator)? + rat(1, 2)? * &y;
    let expected = assuming_nonzero(1 + &x * y).with_domain_condition(DomainCondition::NonZero(x));
    assert_eq!(assuming_nonzero(sum), expected);
    Ok(())
}

#[test]
fn nonzero_laurent_guards_use_exact_unbounded_exponents() -> Result<(), ExprError> {
    let [x, y] = [sym("x"), sym("y")];
    let n = BigInt::one() << 128usize;
    let sum = Expr::pow(x.clone(), -&n)? + &y * Expr::pow(x.clone(), -&n + 1)?;
    let expected = assuming_nonzero(1 + &x * y).with_domain_condition(DomainCondition::NonZero(x));
    assert_eq!(assuming_nonzero(sum.without_conditions()), expected);
    assert_eq!(
        expected.with_conditions(expected.domain_conditions().iter().cloned()),
        expected
    );
    Ok(())
}

#[test]
fn inherited_predicates_use_stripped_keys_but_preserve_unique_wrappers() {
    let [x, y] = [sym("x"), sym("y")];
    let guard = |symbol| DomainCondition::NonZero(symbol);
    let predicate = |arg| DomainCondition::predicate("positive", [arg]);
    let wrapped = |s| predicate(x.with_domain_condition(guard(s)));
    let a = int(1).with_domain_condition(wrapped(x.clone()));
    let b = int(1).with_domain_condition(wrapped(y.clone()));
    let same = Expr::apply("f", [a.clone(), a.clone()]);
    assert_eq!(
        same.domain_conditions(),
        &[guard(x.clone()), wrapped(x.clone())]
    );
    let expected = [guard(x.clone()), guard(y.clone()), predicate(x.clone())];
    for combined in [
        Expr::apply("f", [a.clone(), b.clone()]),
        &b + &a,
        &a * &b,
        a.with_domain_condition(wrapped(y)),
    ] {
        assert_eq!(combined.domain_conditions(), &expected);
    }
}

#[test]
fn primitive_binomial_guards_reuse_the_sum_across_parents() {
    let sum = 1 + sym("x").pow_i64(2).unwrap();
    let guarded = assuming_nonzero(sum.clone());
    let parent = Expr::apply("f", [guarded.clone()]) * sym("y") + guarded;
    let [DomainCondition::NonZero(value)] = parent.domain_conditions() else {
        panic!("expected one nonzero restriction");
    };
    assert_eq!(value.value_node_id(), sum.value_node_id());
}

#[test]
fn canonical_conditions_deduplicates_operands_with_distinct_nested_guards() {
    let x = Expr::symbol("x");
    let d = Expr::symbol("D");
    let guard_a = DomainCondition::predicate("test.a", [d.clone()]);
    let guard_b = DomainCondition::predicate("test.b", [d.clone()]);
    let arg_a = x.with_domain_condition(guard_a.clone());
    let arg_b = x.with_domain_condition(guard_b.clone());
    let combined = Expr::integer(1).with_conditions([
        DomainCondition::NonZero(arg_a),
        DomainCondition::NonZero(arg_b),
        DomainCondition::NonZero(x.clone()),
    ]);
    assert_eq!(
        combined.domain_conditions(),
        &[DomainCondition::NonZero(x), guard_a, guard_b]
    );
}

#[test]
fn immutable_handles_are_safe_for_concurrent_read_only_use() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Expr>();

    let x = Expr::symbol("x");
    let expression = Expr::add((0..128).map(|i| Expr::apply(format!("f{i}"), [x.clone()])));
    let expected_nodes = expression.node_count();
    std::thread::scope(|scope| {
        let handles = (0..8)
            .map(|_| {
                let expression = expression.clone();
                scope.spawn(move || {
                    for _ in 0..20 {
                        assert_eq!(expression.node_count(), expected_nodes);
                    }
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            handle.join().expect("reader thread should complete");
        }
    });
}

#[test]
fn adding_domain_metadata_does_not_mutate_shared_values() {
    let x = Expr::symbol("x");
    let guarded = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
    assert!(x.domain_conditions().is_empty());
    assert_eq!(
        guarded.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );
    assert!(!x.shares_value_node(&guarded));
    assert!(x.shares_value_node(&x.clone()));
}

#[test]
fn conditions_include_restrictions_of_their_operands() {
    let x = Expr::symbol("x");
    let restricted = Expr::integer(2).with_domain_condition(DomainCondition::NonZero(x.clone()));
    let guarded = Expr::integer(1).with_domain_condition(DomainCondition::NonZero(restricted));
    assert!(
        guarded
            .domain_conditions()
            .contains(&DomainCondition::NonZero(x))
    );
}

#[test]
fn add_collects_guarded_unit_and_nonunit_products_while_preserving_guards() {
    let x = Expr::symbol("x");
    let c = Expr::symbol("C");
    let inv_x = Expr::pow(x.clone(), -1).expect("negative power");
    let pos = Expr::mul([c.clone(), inv_x.clone()]);
    let neg = Expr::mul([Expr::integer(-1), c, inv_x.clone()]);
    let sum = Expr::add([pos, neg]);
    assert_eq!(Expr::value_only(&sum), Expr::integer(0));
    assert_eq!(
        sum.domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
    );

    let unit_cancel = Expr::add([inv_x.clone(), Expr::mul([Expr::integer(-1), inv_x])]);
    assert_eq!(Expr::value_only(&unit_cancel), Expr::integer(0));
    assert_eq!(
        unit_cancel.domain_conditions(),
        &[DomainCondition::NonZero(x)]
    );
}

#[test]
fn atom_kind_classifies_leaves_sums_products_powers_and_functions() {
    assert_eq!(Expr::integer(1).atom_kind(), AtomKind::Num);
    assert_eq!(Expr::rational(1, 2).unwrap().atom_kind(), AtomKind::Num);
    assert_eq!(Expr::symbol("x").atom_kind(), AtomKind::Var);
    assert_eq!(
        Expr::add([Expr::symbol("x"), Expr::integer(1)]).atom_kind(),
        AtomKind::Add
    );
    assert_eq!(
        Expr::mul([Expr::symbol("x"), Expr::integer(2)]).atom_kind(),
        AtomKind::Mul
    );
    assert_eq!(
        Expr::pow(Expr::symbol("x"), 2).unwrap().atom_kind(),
        AtomKind::Pow
    );
    assert_eq!(
        Expr::apply("f", [Expr::symbol("x")]).atom_kind(),
        AtomKind::Fn
    );
    assert_eq!(atom_kind(&Expr::symbol("x")), AtomKind::Var);
}

#[test]
fn rational_power_products_fold_resulting_rationals() {
    let coeff = Expr::rational(-1, 35).expect("rational");
    let radical = Expr::pow_rational(Expr::integer(70), BigRational::new(1.into(), 2.into()))
        .expect("square root");
    let w = Expr::mul([coeff, radical]);
    let squared = Expr::mul([w.clone(), w]);
    assert_eq!(
        squared.as_rational(),
        Some(&BigRational::new(2.into(), 35.into())),
    );
}

#[test]
fn from_structure_preserves_huge_pow_and_stripped_guards_without_evaluating() {
    let huge = BigInt::from(10u8).pow(100);
    let pow = Expr::from_structure(
        ExprStructure::Pow {
            base: Expr::integer(2),
            exponent: huge.clone(),
        },
        Vec::new(),
    )
    .expect("huge pow reconstructs safely");
    match pow.view() {
        ExprView::Pow { base, exponent } => {
            assert_eq!(*base, Expr::integer(2));
            assert_eq!(*exponent, huge);
        }
        other => panic!("expected Pow, got {other:?}"),
    }

    let stripped = Expr::from_structure(
        ExprStructure::Function {
            function: FunctionSymbol::new(ARCTANH_FUNCTION_NAME),
            args: vec![Expr::symbol("x")],
        },
        Vec::new(),
    )
    .expect("stripped arctanh reconstructs");
    assert!(stripped.domain_conditions().is_empty());
}

#[test]
fn from_structure_rejects_invalid_structural_invariants() {
    assert_eq!(
        Expr::from_structure(ExprStructure::Add(vec![Expr::symbol("x")]), Vec::new()),
        Err(ExprStructureError::ArityTooSmall { kind: "Add" })
    );
    assert_eq!(
        Expr::from_structure(
            ExprStructure::Pow {
                base: Expr::symbol("x"),
                exponent: BigInt::from(1),
            },
            Vec::new(),
        ),
        Err(ExprStructureError::TrivialIntegerPower)
    );
    assert_eq!(
        Expr::from_structure(
            ExprStructure::RationalPow {
                base: Expr::symbol("x"),
                exponent: BigRational::from_integer(BigInt::from(2)),
            },
            Vec::new(),
        ),
        Err(ExprStructureError::IntegerRationalPower)
    );
}

#[test]
fn from_structure_rejects_undefined_numeric_powers() {
    assert_eq!(
        Expr::from_structure(
            ExprStructure::RationalPow {
                base: Expr::integer(-1),
                exponent: BigRational::new(BigInt::from(1), BigInt::from(2)),
            },
            Vec::new(),
        ),
        Err(ExprStructureError::InvalidNumericPower)
    );
    assert_eq!(
        Expr::from_structure(
            ExprStructure::RationalPow {
                base: Expr::integer(0),
                exponent: BigRational::new(BigInt::from(-1), BigInt::from(3)),
            },
            Vec::new(),
        ),
        Err(ExprStructureError::InvalidNumericPower)
    );
    assert_eq!(
        Expr::from_structure(
            ExprStructure::Pow {
                base: Expr::integer(0),
                exponent: BigInt::from(-2),
            },
            Vec::new(),
        ),
        Err(ExprStructureError::InvalidNumericPower)
    );
    assert_eq!(
        Expr::from_structure(
            ExprStructure::Pow {
                base: Expr::integer(0),
                exponent: BigInt::from(3),
            },
            Vec::new(),
        ),
        Err(ExprStructureError::InvalidNumericPower)
    );
}

#[test]
fn expr_ord_and_hash_avoid_recursive_ratio_stack_overflow() {
    let mut f0 = BigInt::from(1u8);
    let mut f1 = BigInt::from(1u8);
    for _ in 0..25_000 {
        let next = &f0 + &f1;
        f0 = f1;
        f1 = next;
    }
    let f2 = &f0 + &f1;
    let r1 = Expr::from_normalized_rational(BigRational::new(f0, f1.clone()));
    let r2 = Expr::from_normalized_rational(BigRational::new(f1, f2));
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || {
            assert_eq!(r1.cmp(&r2), std::cmp::Ordering::Greater);
            let mut set = std::collections::HashSet::new();
            set.insert(r1.clone());
            set.insert(r2.clone());
            assert_eq!(set.len(), 2);
        })
        .expect("spawn small-stack thread");
    handle
        .join()
        .expect("small-stack cmp/hash must not overflow");
}

#[test]
fn from_polynomial_terms_matches_canonical_add_and_handles_edge_cases() {
    let vars = [Symbol::new("z"), Symbol::new("a"), Symbol::new("m")];
    let terms_owned: Vec<(Vec<u32>, BigRational)> = vec![
        (
            vec![0, 0, 0],
            BigRational::new(BigInt::from(-3), BigInt::from(4)),
        ),
        (vec![0, 1, 0], BigRational::one()),
        (vec![1, 0, 2], BigRational::from_integer(BigInt::from(5))),
        (vec![2, 1, 70], BigRational::one()),
        (vec![3, 2, 0], BigRational::from_integer(BigInt::from(-2))),
    ];
    let fast =
        Expr::from_polynomial_terms(&vars, terms_owned.iter().map(|(e, c)| (e.as_slice(), c)));
    let reference = Expr::add(terms_owned.iter().map(|(exps, coeff)| {
        let powers = vars
            .iter()
            .zip(exps)
            .filter(|&(_, &e)| e > 0)
            .map(|(s, &e)| Expr::pow(Expr::symbol(s.name()), BigInt::from(e)).unwrap());
        Expr::mul(std::iter::once(Expr::from_normalized_rational(coeff.clone())).chain(powers))
    }));
    assert_eq!(fast, reference);

    // Descending order (as in CompactPoly) also takes fast canonical path.
    let fast_desc = Expr::from_polynomial_terms(
        &vars,
        terms_owned.iter().rev().map(|(e, c)| (e.as_slice(), c)),
    );
    assert_eq!(fast_desc, reference);

    // Duplicate monomials fall back cleanly to Expr::add.
    let dup = [
        ([1u32, 0, 0], BigRational::from_integer(BigInt::from(2))),
        ([1u32, 0, 0], BigRational::from_integer(BigInt::from(3))),
    ];
    let dup_expr = Expr::from_polynomial_terms(&vars, dup.iter().map(|(e, c)| (e.as_slice(), c)));
    assert_eq!(dup_expr, 5 * sym("z"));

    // Empty / all-zero returns 0.
    let zero = BigRational::zero();
    assert_eq!(
        Expr::from_polynomial_terms(&vars, [(vec![0u32, 0, 0].as_slice(), &zero)]),
        int(0)
    );
}

#[test]
fn integer_symbol_and_exponent_caches_respect_exact_keys() {
    for n in [-1024, -1, 0, 1, 4096] {
        let value = Expr::from_i64(n);
        let ratio = BigRational::from_integer(n.into());
        assert_eq!(value.as_rational(), Some(&ratio));
        assert!(value.shares_value_node(&Expr::integer(n)));
        assert!(value.shares_value_node(&Expr::from_normalized_rational(ratio)));
        assert_eq!(value.shared_node_id(), None);
    }
    for n in [i64::MIN, -1025, 4097, i64::MAX] {
        let value = Expr::from_i64(n);
        let other = Expr::integer(n);
        assert_eq!(value, other);
        assert_ne!(value.value_node_id(), other.value_node_id());
        assert_eq!(
            value.as_rational(),
            Some(&BigRational::from_integer(n.into()))
        );
    }
    for name in ["a", "z", "A", "Z", "x0", "x31", "y0", "y15"] {
        let value = sym(name);
        assert!(value.shares_value_node(&sym(name)));
        assert_eq!(value.as_symbol().unwrap().name(), name);
        assert_eq!(value.shared_node_id(), None);
    }
    for name in ["", "x00", "x32", "y16", "y01", "x+1", "ξ"] {
        assert_eq!(sym(name).as_symbol().unwrap().name(), name);
    }
    for exponent in [-128, 2, 1024] {
        let a = Expr::pow(sym("a"), exponent).unwrap();
        let b = Expr::pow(sym("b"), exponent).unwrap();
        let (
            ExprView::Pow { exponent: left, .. },
            ExprView::Pow {
                exponent: right, ..
            },
        ) = (a.view(), b.view())
        else {
            panic!("expected powers");
        };
        assert!(std::ptr::eq(left, right));
    }
}

#[test]
fn rayon_clone_drop_and_hash_are_consistent() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let leaf = sym("long_variable_name");
    let heap = Expr::apply("sin", [leaf.clone(), int(-1024)])
        .with_domain_condition(DomainCondition::NonZero(sym("x31")));
    let expected = hash(
        &Expr::apply("sin", [leaf.clone(), int(-1024)])
            .with_domain_condition(DomainCondition::NonZero(sym("x31"))),
    );
    pool.install(|| {
        (0..8192).into_par_iter().for_each(|_| {
            let owned = heap.clone();
            assert_eq!(owned.value_node_id(), heap.value_node_id());
            assert_eq!(hash(&owned), expected);
            assert!(
                owned.children()[1]
                    .clone()
                    .shares_value_node(&Expr::from_i64(-1024))
            );
            assert!(sym("x31").clone().shares_value_node(&sym("x31")));
            let local = Expr::apply("cos", [owned.clone(), owned]);
            assert_eq!(local.children()[0].value_node_id(), heap.value_node_id());
        })
    });
    assert_eq!(heap.shared_node_id(), None);
    drop(heap);
    assert_eq!(leaf.shared_node_id(), None);
}

#[test]
fn bloom_masks_include_hidden_guards_and_never_decide_equality() {
    let value = Expr::pow(sym("a"), 2).unwrap() + sym("b");
    assert!(value.is_unguarded_polynomial());
    let guarded = value.with_conditions([
        DomainCondition::NonZero(sym("c")),
        DomainCondition::predicate("test", [Expr::apply("g", [sym("δ")])]),
    ]);
    assert!(guarded.unconditioned().shares_value_node(&value));
    assert!(!guarded.shares_value_node(&value));
    let nested = Expr::from_structure(
        ExprStructure::Add(vec![
            int(1),
            Expr::from_structure(
                ExprStructure::Function {
                    function: FunctionSymbol::new("f"),
                    args: vec![guarded],
                },
                vec![],
            )
            .unwrap(),
        ]),
        vec![],
    )
    .unwrap();
    assert!(nested.domain_conditions().is_empty());
    assert!(!nested.is_unguarded_polynomial());
    for name in ["a", "b", "c", "δ"] {
        let symbol = Symbol::new(name);
        assert_eq!(symbol.bloom_mask().count_ones(), 2);
        assert!(nested.may_contain_symbol(&symbol));
        assert!(nested.contains_symbol(&symbol));
    }
    assert!(!nested.contains_symbol(&Symbol::new("absent")));
    assert!(
        !nested
            .without_conditions()
            .contains_symbol(&Symbol::new("δ"))
    );
    let mut seen = HashMap::new();
    for i in 0..=2016 {
        let symbol = Symbol::new(format!("collision{i}"));
        if let Some(other) = seen.insert(symbol.bloom_mask(), symbol.clone()) {
            let expr = Expr::from(other);
            assert!(expr.may_contain_symbol(&symbol));
            assert!(!expr.contains_symbol(&symbol));
            assert_ne!(expr, Expr::from(symbol));
            return;
        }
    }
    unreachable!("at most 64 choose 2 distinct masks");
}

#[test]
fn binary_arithmetic_matches_full_normalization_even_on_structural_imports() {
    let x = sym("x");
    let inverse = Expr::pow(x.clone(), -1).unwrap();
    let stripped = inverse.without_conditions();
    assert!(!stripped.is_unguarded_polynomial());
    let xy = &x * sym("y");
    assert!(Expr::mul([int(1), xy.clone()]).shares_value_node(&xy));
    let inputs = [
        int(0),
        int(1),
        int(-1),
        rat(-3, 5).unwrap(),
        x.clone(),
        sym("y"),
        Expr::apply("sin", [x.clone()]),
        &x + int(1),
        xy,
        int(2) * &x,
        Expr::pow(x.clone(), 2).unwrap(),
        inverse,
        stripped,
        Expr::pow_rational(x.clone(), BigRational::new(1.into(), 3.into())).unwrap(),
        x.with_domain_condition(DomainCondition::NonZero(sym("z"))),
        Expr::from_structure(ExprStructure::Mul(vec![x.clone(), x]), vec![]).unwrap(),
        Expr::from_structure(
            ExprStructure::Pow {
                base: int(2),
                exponent: 3.into(),
            },
            vec![],
        )
        .unwrap(),
    ];
    for a in &inputs {
        for b in &inputs {
            assert_eq!(
                a + b,
                Expr::normalize_sum(vec![a.clone(), b.clone()]),
                "{a} + {b}"
            );
            assert_eq!(
                a * b,
                Expr::normalize_product(vec![a.clone(), b.clone()]),
                "{a} * {b}"
            );
        }
    }
}

#[test]
fn stripping_nested_guards_preserves_shared_subgraphs() {
    let guarded = sym("x").with_domain_condition(DomainCondition::NonZero(sym("a")));
    let mut node = guarded;
    for _ in 0..40 {
        node = Expr::from_structure(
            ExprStructure::Function {
                function: FunctionSymbol::new("f"),
                args: vec![node.clone(), node],
            },
            vec![],
        )
        .unwrap();
    }
    let stripped = node.without_conditions();
    assert!(stripped.conditions_free());
    assert_eq!(stripped.node_count(), 41);
}

#[test]
fn shuffled_support_reuses_low_and_sparse_high_powers_per_chunk() {
    let vars = [Symbol::new("x"), Symbol::new("a"), Symbol::new("b")];
    for len in [512usize, 4096, 8192] {
        let mut terms: Vec<_> = (0..len as u32).map(|k| [k, 2, u32::MAX]).collect();
        let build = |terms: &[[u32; 3]]| {
            Expr::from_polynomial_coeff_terms(
                &vars,
                terms.iter().map(|e| (e.as_slice(), PolyTermCoeff::Int(1))),
            )
        };
        let sorted = build(&terms);
        terms.sort_unstable_by_key(|e| e[0].reverse_bits());
        let shuffled = build(&terms);
        assert_eq!(shuffled, sorted);
        assert_eq!(shuffled.children().len(), len);
        for var in &vars[1..] {
            let count = shuffled.subexprs().filter(|node| {
                matches!(node.view(), ExprView::Pow { base, .. } if base.as_symbol() == Some(var))
            }).count();
            assert_eq!(count, len.div_ceil(2048));
        }
    }
}

#[test]
fn mixed_polynomial_coefficients_and_parallel_chunks_are_canonical() {
    use PolyTermCoeff::{Int, Rational};
    let vars = [Symbol::new("zeta"), Symbol::new("x")];
    let half = BigRational::new(1.into(), 2.into());
    let mixed = Expr::from_polynomial_coeff_terms(
        &vars,
        [
            (&[0, 0][..], Int(i64::MIN)),
            (&[0, 1], Rational(&half)),
            (&[1, 0], Int(0)),
            (&[2, 1], Int(-3)),
        ],
    );
    let x = sym("x");
    assert_eq!(
        mixed,
        Expr::add([
            int(i64::MIN),
            rat(1, 2).unwrap() * &x,
            -3 * &x * Expr::pow(sym("zeta"), 2).unwrap()
        ])
    );
    assert_eq!(
        Expr::from_polynomial_coeff_terms(&vars, [(&[0, 1][..], Int(4)), (&[0, 1], Int(-4))]),
        int(0)
    );
    let terms: Vec<_> = (0..4097).map(|e| [2u32, e]).collect();
    let polynomial =
        Expr::from_polynomial_coeff_terms(&vars, terms.iter().map(|e| (e.as_slice(), Int(2))));
    let reversed = Expr::from_polynomial_coeff_terms(
        &vars,
        terms.iter().rev().map(|e| (e.as_slice(), Int(2))),
    );
    assert_eq!(polynomial, reversed);
    assert_eq!(polynomial.children().len(), terms.len());
    assert!(polynomial.is_unguarded_polynomial());
    assert!(
        polynomial
            .children()
            .windows(2)
            .all(|pair| pair[0] < pair[1])
    );
}

#[test]
fn iterative_drop_releases_every_edge_on_a_small_stack() {
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            let leaf = Expr::symbol("shared_leaf");
            let mut chain = leaf.clone();
            for index in 0..50_000 {
                chain = match index % 5 {
                    0 => Expr::apply("f", [chain, leaf.clone()]),
                    1 => Expr::power_node(chain, 17.into()),
                    2 => Expr::power_node(chain, 1025.into()),
                    3 => Expr::rational_power_node(chain, BigRational::new(1.into(), 3.into())),
                    _ => Expr::inline_node(Inline::Add, 2, [leaf.clone(), chain]),
                };
            }
            let root = Expr::from_i64(1).with_canonical_conditions(vec![
                DomainCondition::NonZero(chain.clone()),
                DomainCondition::predicate("last_edge", [chain]),
            ]);
            assert_eq!(leaf.shared_node_id(), Some(leaf.value_node_id()));
            drop(root);
            assert_eq!(leaf.shared_node_id(), None);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn structural_features_include_values_and_guards() {
    let flags = |expr: &Expr| {
        [
            expr.has_function(),
            expr.has_rational_pow(),
            expr.has_imaginary_unit(),
            expr.may_have_algebraic_constants(),
            expr.has_underscore_symbol(),
        ]
    };
    let x = sym("x");
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let sqrt = Expr::apply("sqrt", [int(2)]);
    let root = Expr::pow_rational(int(3), BigRational::new(1.into(), 3.into())).unwrap();
    for plain in [int(1), sym("I"), x.clone(), 1 + x.pow_i64(2).unwrap()] {
        assert_eq!(flags(&plain), [false; 5]);
    }
    for f in [
        Expr::apply("I", [int(1)]),
        Expr::apply("sqrt", []),
        Expr::apply("sin", [x.clone()]),
    ] {
        assert_eq!(flags(&f), [true, false, false, false, false]);
    }
    assert_eq!(flags(&sqrt), [true, false, false, true, false]);
    assert_eq!(flags(&i), [true, false, true, true, false]);
    assert_eq!(flags(&root), [false, true, false, true, false]);
    let indexed_root = Expr::apply("Root", [x.pow_i64(4).unwrap() + &x + int(1), int(0)]);
    let complex_root = Expr::apply("ComplexRoot", [x.pow_i64(2).unwrap() + int(1), int(0)]);
    assert!(indexed_root.has_root_head());
    assert!(complex_root.has_root_head());
    assert!(!sqrt.has_root_head());
    assert_eq!(flags(&indexed_root), [true, false, false, true, false]);
    assert_eq!(flags(&complex_root), [true, false, false, true, false]);
    let composite = &i + &sqrt * sym("_a");
    for exponent in [BigInt::from(2), BigInt::one() << 100usize] {
        let power = Expr::pow(composite.clone(), exponent).unwrap();
        assert_eq!(flags(&power), [true, false, true, true, true]);
        let nested = Expr::rational_power_node(power, BigRational::new(1.into(), 3.into()));
        assert_eq!(flags(&nested), [true; 5]);
    }
    for operand in [i, sqrt, root, sym("_alpha0")] {
        let guarded =
            x.with_domain_condition(DomainCondition::predicate("guard", [operand.clone()]));
        assert_eq!(flags(&guarded), flags(&operand));
        assert_eq!(flags(&guarded.without_conditions()), [false; 5]);
        let imported =
            Expr::from_structure(ExprStructure::Add(vec![int(2), guarded]), vec![]).unwrap();
        assert_eq!(flags(&imported), flags(&operand));
        assert_eq!(flags(&imported.without_conditions()), [false; 5]);
    }
}

#[test]
fn guarded_allocations_share_inner_storage_and_track_children() {
    let inner = Expr::apply("shared", [sym("x")]);
    let guarded = inner.with_domain_condition(DomainCondition::NonZero(sym("a")));
    let shared = Expr::from_structure(
        ExprStructure::Function {
            function: FunctionSymbol::new("f"),
            args: vec![inner.clone(), guarded.clone()],
        },
        vec![],
    )
    .unwrap();
    let split = Expr::from_structure(
        ExprStructure::Function {
            function: FunctionSymbol::new("f"),
            args: vec![Expr::apply("shared", [sym("x")]), guarded],
        },
        vec![],
    )
    .unwrap();
    assert_eq!(shared, split);
    assert_eq!(
        split.estimated_size_bytes() - shared.estimated_size_bytes(),
        inner.node_storage_bytes()
    );
    let nested_guard = Expr::from_structure(
        ExprStructure::Mul(vec![
            int(2),
            sym("x").with_domain_condition(DomainCondition::NonZero(sym("y"))),
        ]),
        vec![],
    )
    .unwrap();
    assert!(!nested_guard.is_unguarded_polynomial());
    assert!(nested_guard.without_conditions().is_unguarded_polynomial());
}

#[test]
fn rational_ordering_handles_signed_machine_boundaries_and_equal_denominators() {
    let large = (BigInt::one() << 140usize) + BigInt::one();
    let a = Expr::rational(1, large.clone()).unwrap();
    let b = Expr::rational(2, large).unwrap();
    assert!(a < b);
    let a = rat(i64::MIN, i64::MAX).unwrap();
    let b = rat(-i64::MAX, i64::MAX - 1).unwrap();
    assert!(a > b);
    assert!(b < int(-1));
    assert!(a < int(0));
    let _ = (hash(&a), hash(&b));
    assert_ne!(a, b);
}
