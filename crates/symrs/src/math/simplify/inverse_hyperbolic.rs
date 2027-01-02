//! Exact guarded logarithmic forms for real inverse-hyperbolic functions.

use thiserror::Error;

use crate::math::PredicateDecision;
use crate::{Assumptions, DomainCondition, Expr, ExprError, ExprView, Predicate};

/// Predicate name for a nonnegative real square-root argument.
pub const REAL_NONNEGATIVE_DOMAIN_PREDICATE: &str = "real.nonnegative";
/// Predicate name for a strictly positive real logarithm argument.
pub const REAL_POSITIVE_DOMAIN_PREDICATE: &str = "real.positive";

const ARCSINH: &str = "ArcSinh";
const ARCCOSH: &str = "ArcCosh";
const ARCTANH: &str = "ArcTanh";
const ARCCOTH: &str = "ArcCoth";

/// A refusal while applying a guarded inverse-hyperbolic identity.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum InverseHyperbolicError {
    /// The expression is not a supported inverse-hyperbolic function.
    #[error("unsupported inverse-hyperbolic function head {function}")]
    UnsupportedFunction { function: String },
    /// A supported function application has the wrong argument count.
    #[error("function {function} expects {expected} argument, received {actual}")]
    UnsupportedFunctionArity {
        /// Function name.
        function: String,
        /// Required number of arguments.
        expected: usize,
        /// Supplied number of arguments.
        actual: usize,
    },
    /// A real-domain guard is known to be false.
    #[error("cannot rewrite {function}: guard is false: {guard:?}")]
    GuardFalse {
        /// Function being rewritten.
        function: String,
        /// Exact failed condition.
        guard: Predicate,
    },
    /// A real-domain guard cannot be proved from the supplied exact facts.
    #[error("cannot rewrite {function}: guard is unknown: {guard:?}")]
    GuardUnknown {
        /// Function being rewritten.
        function: String,
        /// Exact condition that needs a proof.
        guard: Predicate,
    },
    /// No reciprocal-argument relation is implemented for the function head.
    #[error("no reciprocal-argument relation is supported for {function}")]
    UnsupportedReciprocalRelation { function: String },
    /// An exact expression constructor rejected a generated power.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Expands ArcSinh, ArcCosh, ArcTanh, or ArcCoth to an exact logarithmic form.
///
/// ArcSinh is defined for every real argument and expands unconditionally.
/// ArcCosh requires u >= 1, ArcTanh requires 1-u^2 > 0, and ArcCoth requires
/// u^2-1 > 0. Those guards must be proven by assumptions; false or unknown
/// guards return typed errors. The source restrictions are retained, and each
/// generated square root and logarithm carries its real-domain requirement.
pub fn expand_real_inverse_hyperbolic(
    expression: &Expr,
    assumptions: &Assumptions,
) -> Result<Expr, InverseHyperbolicError> {
    let (function, argument) = unary_function(expression)?;
    let guard = match function {
        ARCSINH => None,
        ARCCOSH => Some(Predicate::nonnegative(Expr::add([
            argument.clone(),
            Expr::integer(-1),
        ]))),
        ARCTANH => Some(Predicate::positive(Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), square(argument.clone())?]),
        ]))),
        ARCCOTH => Some(Predicate::positive(Expr::add([
            square(argument.clone())?,
            Expr::integer(-1),
        ]))),
        _ => {
            return Err(InverseHyperbolicError::UnsupportedFunction {
                function: function.to_owned(),
            });
        }
    };
    if let Some(guard) = guard
        && !(function == ARCTANH && proves_arctanh_log_arguments(argument, assumptions))
    {
        require_guard(function, assumptions, guard)?;
    }
    let expanded = match function {
        ARCSINH => expand_arcsinh(argument.clone())?,
        ARCCOSH => expand_arccosh(argument.clone())?,
        ARCTANH => expand_arctanh(argument.clone())?,
        ARCCOTH => expand_arccoth(argument.clone())?,
        _ => unreachable!("the function head was checked above"),
    };
    Ok(expanded.with_conditions(expression.domain_conditions().iter().cloned()))
}

/// Rewrites ArcCoth(u) to ArcTanh(1/u), or ArcTanh(u) to ArcCoth(1/u).
///
/// The first direction requires u^2-1 > 0. The second requires both
/// 1-u^2 > 0 and u != 0. Every guard must be proved; false and unknown cases
/// are refused. Source and generated reciprocal-function guards are retained.
pub fn rewrite_inverse_hyperbolic_reciprocal_argument(
    expression: &Expr,
    assumptions: &Assumptions,
) -> Result<Expr, InverseHyperbolicError> {
    let (function, argument) = unary_function(expression)?;
    let (target, guards) = match function {
        ARCCOTH => (
            ARCTANH,
            vec![Predicate::positive(Expr::add([
                square(argument.clone())?,
                Expr::integer(-1),
            ]))],
        ),
        ARCTANH => (
            ARCCOTH,
            vec![
                Predicate::positive(Expr::add([
                    Expr::integer(1),
                    Expr::mul([Expr::integer(-1), square(argument.clone())?]),
                ])),
                Predicate::not_equal(argument.clone(), Expr::integer(0)),
            ],
        ),
        _ => {
            return Err(InverseHyperbolicError::UnsupportedReciprocalRelation {
                function: function.to_owned(),
            });
        }
    };
    for guard in guards {
        require_guard(function, assumptions, guard)?;
    }
    let reciprocal = Expr::pow(argument.clone(), -1)?;
    let rewritten = if target == ARCTANH {
        Expr::arctanh(reciprocal)
    } else {
        Expr::arccoth(reciprocal)
    };
    Ok(rewritten.with_conditions(expression.domain_conditions().iter().cloned()))
}

fn unary_function(expression: &Expr) -> Result<(&str, &Expr), InverseHyperbolicError> {
    match expression.view() {
        ExprView::Function { function, args } => {
            if args.len() != 1 {
                return Err(InverseHyperbolicError::UnsupportedFunctionArity {
                    function: function.name().to_owned(),
                    expected: 1,
                    actual: args.len(),
                });
            }
            Ok((function.name(), &args[0]))
        }
        _ => Err(InverseHyperbolicError::UnsupportedFunction {
            function: "<non-function expression>".to_owned(),
        }),
    }
}

fn require_guard(
    function: &str,
    assumptions: &Assumptions,
    guard: Predicate,
) -> Result<(), InverseHyperbolicError> {
    match assumptions.decide(&guard) {
        PredicateDecision::True => Ok(()),
        PredicateDecision::False => Err(InverseHyperbolicError::GuardFalse {
            function: function.to_owned(),
            guard,
        }),
        PredicateDecision::Unknown => Err(InverseHyperbolicError::GuardUnknown {
            function: function.to_owned(),
            guard,
        }),
    }
}

fn square(argument: Expr) -> Result<Expr, ExprError> {
    Expr::pow(argument, 2)
}

fn guarded_sqrt(radicand: Expr, nonnegative: bool) -> Expr {
    let predicate = if nonnegative {
        REAL_NONNEGATIVE_DOMAIN_PREDICATE
    } else {
        REAL_POSITIVE_DOMAIN_PREDICATE
    };
    Expr::apply("sqrt", [radicand.clone()])
        .with_domain_condition(DomainCondition::predicate(predicate, [radicand]))
}

fn guarded_log(argument: Expr) -> Expr {
    Expr::apply("log", [argument.clone()]).with_domain_condition(DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [argument],
    ))
}

fn expand_arcsinh(argument: Expr) -> Result<Expr, ExprError> {
    let radicand = Expr::add([Expr::integer(1), square(argument.clone())?]);
    let root = guarded_sqrt(radicand, true);
    let log_argument = Expr::add([argument, root]);
    Ok(guarded_log(log_argument))
}

fn expand_arccosh(argument: Expr) -> Result<Expr, ExprError> {
    let radicand = Expr::add([square(argument.clone())?, Expr::integer(-1)]);
    let root = guarded_sqrt(radicand, true);
    let log_argument = Expr::add([argument, root]);
    Ok(guarded_log(log_argument))
}

fn proves_arctanh_log_arguments(argument: &Expr, assumptions: &Assumptions) -> bool {
    let argument = argument.without_conditions();
    arctanh_log_arguments(argument)
        .into_iter()
        .all(|value| assumptions.decide(&Predicate::positive(value)) == PredicateDecision::True)
}

fn arctanh_log_arguments(argument: Expr) -> [Expr; 2] {
    [
        Expr::add([Expr::integer(1), argument.clone()]),
        Expr::add([Expr::integer(1), -argument]),
    ]
}

fn expand_arctanh(argument: Expr) -> Result<Expr, ExprError> {
    let [plus, minus] = arctanh_log_arguments(argument);
    let difference = Expr::add([
        guarded_log(plus),
        Expr::mul([Expr::integer(-1), guarded_log(minus)]),
    ]);
    Ok(Expr::mul([difference, Expr::pow(Expr::integer(2), -1)?]))
}

fn expand_arccoth(argument: Expr) -> Result<Expr, ExprError> {
    let numerator = Expr::add([argument.clone(), Expr::integer(1)]);
    let denominator = Expr::add([argument, Expr::integer(-1)]);
    let ratio = Expr::mul([numerator, Expr::pow(denominator, -1)?]);
    Ok(Expr::mul([
        guarded_log(ratio),
        Expr::pow(Expr::integer(2), -1)?,
    ]))
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use crate::math::{DifferentiationError, PredicateDecision};
    use crate::{Assumptions, DomainCondition, Expr, ExprView, Predicate, Symbol, differentiate};

    use super::{
        InverseHyperbolicError, REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
        expand_real_inverse_hyperbolic, rewrite_inverse_hyperbolic_reciprocal_argument,
    };

    fn power(base: Expr, exponent: i64) -> Expr {
        Expr::pow(base, BigInt::from(exponent)).expect("test power is defined")
    }

    fn assert_power_value(expression: &Expr, expected_base: &Expr, expected_exponent: i64) {
        match expression.view() {
            ExprView::Pow { base, exponent } => {
                assert_eq!(base, expected_base);
                assert_eq!(exponent, &BigInt::from(expected_exponent));
            }
            other => panic!("expected a power node, found {other:?}"),
        }
    }

    fn assert_rational_power_value(
        expression: &Expr,
        expected_base: &Expr,
        expected_exponent: num_rational::BigRational,
    ) {
        match expression.view() {
            ExprView::RationalPow { base, exponent } => {
                assert_eq!(base, expected_base);
                assert_eq!(exponent, &expected_exponent);
            }
            other => panic!("expected a rational-power node, found {other:?}"),
        }
    }

    fn positive(argument: Expr) -> DomainCondition {
        DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [argument])
    }

    fn nonnegative(argument: Expr) -> DomainCondition {
        DomainCondition::predicate(REAL_NONNEGATIVE_DOMAIN_PREDICATE, [argument])
    }

    fn assumptions(predicate: Predicate) -> Assumptions {
        let mut result = Assumptions::new();
        result
            .assume(predicate, true)
            .expect("test fact is consistent");
        result
    }

    #[test]
    fn logarithmic_forms_retain_exact_generated_domain_guards() {
        let x = Expr::symbol("x");
        let arcsinh = Expr::apply("ArcSinh", [x.clone()]);
        let actual = expand_real_inverse_hyperbolic(&arcsinh, &Assumptions::new()).unwrap();
        let radicand = Expr::add([Expr::integer(1), power(x.clone(), 2)]);
        let root =
            Expr::apply("sqrt", [radicand.clone()]).with_domain_condition(nonnegative(radicand));
        let log_argument = Expr::add([x.clone(), root]);
        let expected = Expr::apply("log", [log_argument.clone()])
            .with_domain_condition(positive(log_argument));
        assert_eq!(actual, expected);

        let x_minus_one = Expr::add([x.clone(), Expr::integer(-1)]);
        let arccosh = Expr::apply("ArcCosh", [x.clone()]);
        let actual = expand_real_inverse_hyperbolic(
            &arccosh,
            &assumptions(Predicate::nonnegative(x_minus_one)),
        )
        .unwrap();
        let radicand = Expr::add([power(x.clone(), 2), Expr::integer(-1)]);
        let root =
            Expr::apply("sqrt", [radicand.clone()]).with_domain_condition(nonnegative(radicand));
        let log_argument = Expr::add([x.clone(), root]);
        let expected = Expr::apply("log", [log_argument.clone()])
            .with_domain_condition(positive(log_argument));
        assert_eq!(actual, expected);

        let guard = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), power(x.clone(), 2)]),
        ]);
        let atanh = Expr::arctanh(x.clone());
        let actual =
            expand_real_inverse_hyperbolic(&atanh, &assumptions(Predicate::positive(guard)))
                .unwrap();
        let plus = Expr::add([Expr::integer(1), x.clone()]);
        let minus = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), x.clone()])]);
        let expected = Expr::mul([
            Expr::add([
                Expr::apply("log", [plus.clone()]).with_domain_condition(positive(plus)),
                Expr::mul([
                    Expr::integer(-1),
                    Expr::apply("log", [minus.clone()]).with_domain_condition(positive(minus)),
                ]),
            ]),
            power(Expr::integer(2), -1),
        ])
        .with_conditions(atanh.domain_conditions().iter().cloned());
        assert_eq!(actual, expected);

        let guard = Expr::add([power(x.clone(), 2), Expr::integer(-1)]);
        let acoth = Expr::arccoth(x.clone());
        let actual =
            expand_real_inverse_hyperbolic(&acoth, &assumptions(Predicate::positive(guard)))
                .unwrap();
        let numerator = Expr::add([x.clone(), Expr::integer(1)]);
        let denominator = Expr::add([x, Expr::integer(-1)]);
        let ratio = Expr::mul([numerator, power(denominator, -1)]);
        let expected = Expr::mul([
            Expr::apply("log", [ratio.clone()]).with_domain_condition(positive(ratio)),
            power(Expr::integer(2), -1),
        ])
        .with_conditions(acoth.domain_conditions().iter().cloned());
        assert_eq!(actual, expected);
    }

    #[test]
    fn false_unknown_and_malformed_guards_return_typed_errors() {
        let x = Expr::symbol("x");
        let empty = Assumptions::new();
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::apply("ArcCosh", [Expr::integer(0)]), &empty),
            Err(InverseHyperbolicError::GuardFalse { function, .. }) if function == "ArcCosh"
        ));
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::apply("ArcCosh", [x.clone()]), &empty),
            Err(InverseHyperbolicError::GuardUnknown { function, .. }) if function == "ArcCosh"
        ));
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::arctanh(Expr::integer(1)), &empty),
            Err(InverseHyperbolicError::GuardFalse { function, .. }) if function == "ArcTanh"
        ));
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::arccoth(Expr::integer(0)), &empty),
            Err(InverseHyperbolicError::GuardFalse { function, .. }) if function == "ArcCoth"
        ));
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::arctanh(x.clone()), &empty),
            Err(InverseHyperbolicError::GuardUnknown { function, .. }) if function == "ArcTanh"
        ));
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::apply("ArcSinh", [x.clone(), x.clone()]), &empty),
            Err(InverseHyperbolicError::UnsupportedFunctionArity {
                expected: 1,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            expand_real_inverse_hyperbolic(&Expr::apply("ArcSin", [x]), &empty),
            Err(InverseHyperbolicError::UnsupportedFunction { function }) if function == "ArcSin"
        ));
    }

    #[test]
    fn reciprocal_argument_relations_require_proven_domains() {
        let half = Expr::from_rational(num_rational::BigRational::new(1.into(), 2.into())).unwrap();
        let atanh = Expr::arctanh(half.clone());
        let result =
            rewrite_inverse_hyperbolic_reciprocal_argument(&atanh, &Assumptions::new()).unwrap();
        let expected = Expr::arccoth(Expr::integer(2))
            .with_conditions(atanh.domain_conditions().iter().cloned());
        assert_eq!(result, expected);

        let x = Expr::symbol("x");
        let inside_unit_interval = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), power(x.clone(), 2)]),
        ]);
        let assumptions = assumptions(Predicate::positive(inside_unit_interval))
            .with_assumption(Predicate::not_equal(x.clone(), Expr::integer(0)), true)
            .unwrap();
        let symbolic_atanh = Expr::arctanh(x.clone());
        let symbolic_result =
            rewrite_inverse_hyperbolic_reciprocal_argument(&symbolic_atanh, &assumptions).unwrap();
        let expected = Expr::arccoth(power(x.clone(), -1))
            .with_conditions(symbolic_atanh.domain_conditions().iter().cloned());
        assert_eq!(symbolic_result, expected);
        assert!(
            symbolic_result
                .domain_conditions()
                .contains(&DomainCondition::NonZero(x))
        );

        let acoth = Expr::arccoth(Expr::integer(-2));
        let result =
            rewrite_inverse_hyperbolic_reciprocal_argument(&acoth, &Assumptions::new()).unwrap();
        let reciprocal =
            Expr::from_rational(num_rational::BigRational::new((-1).into(), 2.into())).unwrap();
        let expected =
            Expr::arctanh(reciprocal).with_conditions(acoth.domain_conditions().iter().cloned());
        assert_eq!(result, expected);

        assert!(matches!(
            rewrite_inverse_hyperbolic_reciprocal_argument(
                &Expr::arctanh(Expr::integer(0)),
                &Assumptions::new()
            ),
            Err(InverseHyperbolicError::GuardFalse { .. })
        ));
        assert!(matches!(
            rewrite_inverse_hyperbolic_reciprocal_argument(
                &Expr::arctanh(Expr::symbol("x")),
                &Assumptions::new()
            ),
            Err(InverseHyperbolicError::GuardUnknown { .. })
        ));
        assert!(matches!(
            rewrite_inverse_hyperbolic_reciprocal_argument(
                &Expr::apply("ArcSinh", [Expr::integer(2)]),
                &Assumptions::new()
            ),
            Err(InverseHyperbolicError::UnsupportedReciprocalRelation { .. })
        ));
    }

    #[test]
    fn existing_inverse_hyperbolic_derivatives_remain_formal_and_guarded() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let arcsinh = crate::math::real_arcsinh(x.clone());
        let arcsinh_radicand = Expr::add([Expr::integer(1), power(x.clone(), 2)]);
        let derivative = differentiate(&arcsinh, &variable).expect("ArcSinh derivative");
        assert_rational_power_value(
            &derivative,
            &arcsinh_radicand,
            num_rational::BigRational::new((-1).into(), 2.into()),
        );
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
                    [arcsinh_radicand.clone()],
                ))
        );
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(arcsinh_radicand.clone()))
        );
        for condition in arcsinh.domain_conditions() {
            assert!(derivative.domain_conditions().contains(condition));
        }

        let arccosh = crate::math::real_arccosh(x.clone());
        let arccosh_radicand = Expr::add([power(x.clone(), 2), Expr::integer(-1)]);
        let derivative_guard = DomainCondition::predicate(
            crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
            [Expr::add([x.clone(), Expr::integer(-1)])],
        );
        let derivative = differentiate(&arccosh, &variable).expect("ArcCosh derivative");
        assert_rational_power_value(
            &derivative,
            &arccosh_radicand,
            num_rational::BigRational::new((-1).into(), 2.into()),
        );
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    crate::math::REAL_POSITIVE_DOMAIN_PREDICATE,
                    [arccosh_radicand.clone()],
                ))
        );
        assert!(
            derivative
                .domain_conditions()
                .contains(&DomainCondition::NonZero(arccosh_radicand.clone()))
        );
        assert!(derivative.domain_conditions().contains(&derivative_guard));
        for condition in arccosh.domain_conditions() {
            assert!(derivative.domain_conditions().contains(condition));
        }

        let one_minus_square = Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), power(x.clone(), 2)]),
        ]);
        for source in [Expr::arctanh(x.clone()), Expr::arccoth(x.clone())] {
            let derivative = differentiate(&source, &variable).expect("inverse derivative");
            assert_power_value(&derivative, &one_minus_square, -1);
            assert!(
                derivative
                    .domain_conditions()
                    .contains(&DomainCondition::NonZero(arccosh_radicand.clone()))
            );
            for condition in source.domain_conditions() {
                assert!(derivative.domain_conditions().contains(condition));
            }
        }
        let malformed = Expr::apply("ArcCoth", [x.clone(), x]);
        assert!(matches!(
            differentiate(&malformed, &variable),
            Err(DifferentiationError::UnsupportedFunctionArity {
                expected: 1,
                actual: 2,
                ..
            })
        ));
    }

    fn encode(expression: &Expr) -> String {
        match expression.view() {
            ExprView::Rational(value) => {
                format!(r#"{{"r":["{}","{}"]}}"#, value.numer(), value.denom())
            }
            ExprView::Symbol(symbol) => format!(r#"{{"s":"{}"}}"#, symbol.name()),
            ExprView::Add(children) => format!(
                r#"{{"a":[{}]}}"#,
                children.iter().map(encode).collect::<Vec<_>>().join(",")
            ),
            ExprView::Mul(children) => format!(
                r#"{{"m":[{}]}}"#,
                children.iter().map(encode).collect::<Vec<_>>().join(",")
            ),
            ExprView::Pow { base, exponent } => {
                format!(r#"{{"p":[{},{{"r":["{}","1"]}}]}}"#, encode(base), exponent)
            }
            ExprView::RationalPow { base, exponent } => format!(
                r#"{{"p":[{},{{"r":["{}","{}"]}}]}}"#,
                encode(base),
                exponent.numer(),
                exponent.denom()
            ),
            ExprView::Function { function, args } => format!(
                r#"{{"f":"{}","args":[{}]}}"#,
                function.name(),
                args.iter().map(encode).collect::<Vec<_>>().join(",")
            ),
        }
    }

    fn emit(label: &str, expression: &Expr) {
        println!("M02_PROBE\t{label}\t{}", encode(expression));
    }

    #[test]
    fn emit_sympy_probe_values() {
        let x = Expr::symbol("x");
        let variable = Symbol::new("x");
        let acosh_assumptions = assumptions(Predicate::nonnegative(Expr::add([
            x.clone(),
            Expr::integer(-1),
        ])));
        let atanh_assumptions = assumptions(Predicate::positive(Expr::add([
            Expr::integer(1),
            Expr::mul([Expr::integer(-1), power(x.clone(), 2)]),
        ])));
        let acoth_assumptions = assumptions(Predicate::positive(Expr::add([
            power(x.clone(), 2),
            Expr::integer(-1),
        ])));
        let expressions = [
            ("arcsinh", crate::math::real_arcsinh(x.clone())),
            ("arccosh", crate::math::real_arccosh(x.clone())),
            ("arctanh", Expr::arctanh(x.clone())),
            ("arccoth", Expr::arccoth(x.clone())),
        ];
        for (label, expression) in expressions {
            emit(
                &format!("derivative_{label}"),
                &differentiate(&expression, &variable).unwrap(),
            );
        }
        emit(
            "expansion_arcsinh",
            &expand_real_inverse_hyperbolic(
                &Expr::apply("ArcSinh", [x.clone()]),
                &Assumptions::new(),
            )
            .unwrap(),
        );
        emit(
            "expansion_arccosh",
            &expand_real_inverse_hyperbolic(
                &Expr::apply("ArcCosh", [x.clone()]),
                &acosh_assumptions,
            )
            .unwrap(),
        );
        emit(
            "expansion_arctanh",
            &expand_real_inverse_hyperbolic(&Expr::arctanh(x.clone()), &atanh_assumptions).unwrap(),
        );
        emit(
            "expansion_arccoth",
            &expand_real_inverse_hyperbolic(&Expr::arccoth(x.clone()), &acoth_assumptions).unwrap(),
        );
        let reciprocal_atanh_assumptions = atanh_assumptions
            .with_assumption(Predicate::not_equal(x.clone(), Expr::integer(0)), true)
            .unwrap();
        emit(
            "reciprocal_arctanh",
            &rewrite_inverse_hyperbolic_reciprocal_argument(
                &Expr::arctanh(x.clone()),
                &reciprocal_atanh_assumptions,
            )
            .unwrap(),
        );
        emit(
            "reciprocal_arccoth",
            &rewrite_inverse_hyperbolic_reciprocal_argument(
                &Expr::arccoth(x.clone()),
                &acoth_assumptions,
            )
            .unwrap(),
        );
        assert_eq!(
            acoth_assumptions.decide(&Predicate::positive(Expr::integer(1))),
            PredicateDecision::True
        );
    }
}
