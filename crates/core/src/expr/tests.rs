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
    assert_eq!(
        Expr::rational(6, -8)
            .expect("valid denominator")
            .to_string(),
        "-3/4"
    );
    assert_eq!(Expr::rational(1, 0), Err(ExprError::ZeroDenominator));
    let raw = BigRational::new_raw(BigInt::from(6), BigInt::from(-8));
    assert_eq!(
        Expr::from_rational(raw)
            .expect("raw rational is valid after reduction")
            .to_string(),
        "-3/4"
    );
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
        assert_eq!(expression.to_string(), name);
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
    assert_eq!(Expr::add([y.clone(), x.clone()]), Expr::add([x, y]));
    assert_eq!(
        Expr::add([Expr::mul([
            Expr::integer(2),
            Expr::symbol("x"),
            Expr::symbol("y")
        ])])
        .to_string(),
        "2*x*y"
    );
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
    assert_eq!(product.to_string(), "1 where nonzero(x)");
    assert_eq!(
        Expr::pow(x.clone(), 0)
            .expect("guarded zero power")
            .domain_conditions(),
        &[DomainCondition::NonZero(x.clone())]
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
    assert_eq!(product.to_string(), "7 where nonzero(x)");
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
    assert!(matches!(irrational.view(), ExprView::RationalPow { .. }));
    assert_eq!(irrational.to_string(), "2^(1/2)");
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
        power.to_string(),
        "x^(1/3) where symrs::math::real_rational_power_domain(x, 1/3)"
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
    assert_eq!(f.to_string(), "f(x)");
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
