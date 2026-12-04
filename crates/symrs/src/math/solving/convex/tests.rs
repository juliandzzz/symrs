use num_rational::BigRational;
use symrs_core::{Expr, Symbol};

use super::dcp::{Curvature, Monotonicity, Sign, analyze_dcp};
use super::*;
use crate::math::reasoning::elementary_simplification::simplify_elementary;
use crate::math::simplify_full;

fn q(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}
fn ratio(numerator: i32, denominator: i32) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
fn limits() -> ConvexLimits {
    ConvexLimits::default()
}

fn holds(formula: &RealFormula, variables: &[Symbol], values: &[BigRational]) -> bool {
    let equalities = variables.iter().zip(values).map(|(variable, value)| {
        RealFormula::expr_eq(
            &Expr::symbol(variable.clone()),
            &Expr::from_normalized_rational(value.clone()),
        )
        .unwrap()
    });
    let pinned = formula.clone() & RealFormula::and_all(equalities);
    let closed = variables.iter().cloned().fold(pinned, |formula, variable| {
        RealFormula::exists(variable, formula)
    });
    closed.decide_with_limits(limits().cad).unwrap().is_true()
}

fn explicit_at(
    conjugate: &ConvexValue,
    variables: &[Symbol],
    values: &[BigRational],
) -> Option<Expr> {
    let ConvexValue::Explicit(branches) = conjugate else {
        panic!("expected an explicit conjugate: {conjugate:?}")
    };
    let values_expr: Vec<_> = values
        .iter()
        .cloned()
        .map(Expr::from_normalized_rational)
        .collect();
    let selected: Vec<_> = branches
        .iter()
        .filter(|branch| holds(&branch.guard, variables, values))
        .collect();
    assert!(selected.len() <= 1);
    selected.first().map(|branch| {
        let value = replace(&branch.value, variables, &values_expr).unwrap();
        let elementary = simplify_elementary(&value).unwrap();
        simplify_full(&elementary, None).without_conditions()
    })
}

fn explicit_prox(
    function: ConvexFunction<'_>,
    variables: &[Symbol],
    point: &[BigRational],
    step: &BigRational,
) -> Vec<Expr> {
    let ProximalPoint::Explicit(result) =
        proximal(function, variables, point, step, limits()).unwrap()
    else {
        panic!("expected an explicit proximal map")
    };
    result
}

#[test]
fn coupled_singular_quadratic_conjugate_has_exact_range() {
    let primal = [Symbol::new("x"), Symbol::new("y")];
    let dual = [Symbol::new("s"), Symbol::new("t")];
    let x = symbols(&primal);
    let f = Expr::add([
        square(Expr::add(x.iter().cloned())),
        Expr::mul([Expr::integer(2), x[0].clone()]),
        Expr::integer(1),
    ]);
    let result =
        fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap();
    assert_eq!(
        explicit_at(&result, &dual, &[q(6), q(4)]),
        Some(Expr::integer(3))
    );
    assert_eq!(explicit_at(&result, &dual, &[q(6), q(3)]), None);
}

#[test]
fn exponential_conjugate_keeps_the_unattained_finite_boundary() {
    let primal = [Symbol::new("x"), Symbol::new("y")];
    let dual = [Symbol::new("s"), Symbol::new("t")];
    let [x, y] = symbols(&primal).try_into().unwrap();
    let argument = Expr::add([Expr::mul([Expr::integer(-2), x]), Expr::integer(4)]);
    let f = Expr::add([
        Expr::mul([Expr::integer(3), Expr::apply("exp", [argument])]),
        y,
        Expr::integer(5),
    ]);
    let result =
        fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap();
    assert_eq!(
        explicit_at(&result, &dual, &[q(0), q(1)]),
        Some(Expr::integer(-5))
    );
    assert_eq!(
        explicit_at(&result, &dual, &[q(-6), q(1)]),
        Some(Expr::integer(-20))
    );
    assert_eq!(explicit_at(&result, &dual, &[q(1), q(1)]), None);
    assert_eq!(explicit_at(&result, &dual, &[q(0), q(0)]), None);
}

#[test]
fn log_entropy_and_half_line_power_preserve_the_real_domain() {
    let primal = [Symbol::new("x")];
    let dual = [Symbol::new("s")];
    let x = Expr::symbol(primal[0].clone());
    let log = Expr::apply("log", [x.clone()]);
    let barrier = Expr::mul([Expr::integer(-1), log.clone()]);
    let entropy = Expr::mul([x.clone(), log]);
    let power = Expr::pow_rational(x, ratio(3, 2)).unwrap();
    for (f, cases) in [
        (barrier, vec![(-1, Some(q(-1))), (0, None)]),
        (entropy, vec![(1, Some(q(1)))]),
        (power, vec![(-2, Some(q(0))), (3, Some(q(4)))]),
    ] {
        let result =
            fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap();
        for (s, expected) in cases {
            assert_eq!(
                explicit_at(&result, &dual, &[q(s)]),
                expected.map(Expr::from_normalized_rational)
            );
        }
    }
}

#[test]
fn higher_degree_conjugate_returns_a_certified_inverse_gradient_graph() {
    let primal = [Symbol::new("x"), Symbol::new("y")];
    let dual = [Symbol::new("s"), Symbol::new("t")];
    let x = symbols(&primal);
    let f = Expr::add([
        Expr::pow(x[0].clone(), 4).unwrap(),
        square(x[0].clone()),
        square(x[1].clone()),
    ]);
    let ConvexValue::Graph {
        value,
        formula,
        otherwise: ExtendedInfinity::Positive,
    } = fenchel_conjugate(ConvexFunction::Expression(&f), &primal, &dual, limits()).unwrap()
    else {
        panic!("expected a gradient graph")
    };
    assert!(holds(
        &formula,
        &[dual[0].clone(), dual[1].clone(), value.clone()],
        &[q(6), q(2), q(5)]
    ));
    assert!(!holds(
        &formula,
        &[dual[0].clone(), dual[1].clone(), value],
        &[q(6), q(2), q(6)]
    ));
}

#[test]
fn support_functions_and_subgradients_track_faces() {
    let primal = [Symbol::new("x"), Symbol::new("y")];
    let dual = [Symbol::new("s"), Symbol::new("t")];
    let box_fun = ConvexFunction::BoxIndicator {
        lower: &[q(-1), q(0)],
        upper: &[q(3), q(5)],
    };
    let box_conjugate = fenchel_conjugate(box_fun, &primal, &dual, limits()).unwrap();
    assert_eq!(
        explicit_at(&box_conjugate, &dual, &[q(-2), q(3)]),
        Some(Expr::integer(17))
    );
    let simplex = ConvexFunction::SimplexIndicator;
    let simplex_conjugate = fenchel_conjugate(simplex, &primal, &dual, limits()).unwrap();
    assert_eq!(
        explicit_at(&simplex_conjugate, &dual, &[q(-2), q(-3)]),
        Some(Expr::integer(-2))
    );
    let Subdifferential::Region(normal) =
        subdifferential(simplex, &primal, &[q(1), q(0)], &dual, limits()).unwrap()
    else {
        panic!("expected simplex normal cone")
    };
    assert!(holds(&normal, &dual, &[q(-1), q(-2)]));
    assert!(!holds(&normal, &dual, &[q(-2), q(-1)]));
    assert_eq!(
        subdifferential(box_fun, &primal, &[q(4), q(0)], &dual, limits()).unwrap(),
        Subdifferential::Empty
    );
}

#[test]
fn moreau_decomposition_holds_exactly_for_dual_norm_balls() {
    let primal = [Symbol::new("x"), Symbol::new("y"), Symbol::new("z")];
    let dual = [Symbol::new("s"), Symbol::new("t"), Symbol::new("u")];
    let point = [q(3), q(-4), q(0)];
    let lambda = q(2);
    let dual_point: Vec<_> = point.iter().map(|x| x / &lambda).collect();
    for norm in [Norm::L1, Norm::L2, Norm::LInf] {
        let f = ConvexFunction::Norm(norm);
        let conjugate = fenchel_conjugate(f, &primal, &dual, limits()).unwrap();
        assert_eq!(
            explicit_at(&conjugate, &dual, &[q(0), q(0), q(0)]),
            Some(Expr::integer(0))
        );
        assert_eq!(explicit_at(&conjugate, &dual, &[q(2), q(0), q(0)]), None);
        let left = explicit_prox(f, &primal, &point, &lambda);
        let right = explicit_prox(
            ConvexFunction::UnitBallIndicator(norm.dual()),
            &dual,
            &dual_point,
            &lambda.recip(),
        );
        for (i, (a, b)) in left.into_iter().zip(right).enumerate() {
            assert_eq!(
                Expr::add([
                    a,
                    Expr::mul([Expr::from_normalized_rational(lambda.clone()), b])
                ]),
                Expr::from_normalized_rational(point[i].clone())
            );
        }
    }
}

#[test]
fn proximal_perspective_and_convolution_preserve_exact_arithmetic() {
    let primal = [Symbol::new("x")];
    let scale = Symbol::new("t");
    let x = Expr::symbol(primal[0].clone());
    let f = square(x.clone());
    let g = Expr::mul([Expr::integer(2), f.clone()]);
    let result = infimal_convolution(&f, &g, &primal, limits()).unwrap();
    assert_eq!(
        explicit_at(&result, &primal, &[q(3)]),
        Some(Expr::integer(6))
    );
    assert_eq!(
        explicit_prox(
            ConvexFunction::Expression(&f),
            &primal,
            &[q(4)],
            &ratio(1, 2)
        ),
        vec![Expr::integer(2)]
    );
    let bound = perspective(&f, &primal, &scale, limits()).unwrap();
    let input = [primal[0].clone(), scale];
    assert!(holds(&bound.guard, &input, &[q(4), q(2)]));
    assert!(!holds(&bound.guard, &input, &[q(4), q(0)]));
    assert_eq!(
        replace(&bound.value, &input, &[Expr::integer(4), Expr::integer(2)])
            .unwrap()
            .without_conditions(),
        Expr::integer(8)
    );
    let ConvexValue::Graph {
        value,
        formula,
        otherwise: ExtendedInfinity::Negative,
    } = infimal_convolution(&x, &Expr::integer(0), &primal, limits()).unwrap()
    else {
        panic!("expected an improper convolution graph")
    };
    assert!(formula.free_variables().is_empty());
    assert!(!holds(&formula, &[value], &[q(0)]));
}

#[test]
fn dcp_composition_and_hessian_certification_distinguish_curvature_from_sign() {
    let primal = [Symbol::new("x"), Symbol::new("y")];
    let x = symbols(&primal);
    let f = Expr::add([
        Expr::apply("exp", [square(x[0].clone())]),
        Expr::apply("exp", [subtract(Expr::integer(0), x[1].clone())]),
    ]);
    let dcp = analyze_dcp(&f, &primal, limits()).unwrap();
    assert_eq!(dcp.curvature, Curvature::Convex);
    assert_eq!(dcp.sign, Sign::Nonnegative);
    assert_eq!(
        dcp.monotonicity,
        vec![Monotonicity::Unknown, Monotonicity::Nonincreasing]
    );
    let polynomial = Expr::add([
        Expr::pow(x[0].clone(), 4).unwrap(),
        square(x[0].clone()),
        square(x[1].clone()),
    ]);
    assert!(hessian_is_psd(&polynomial, &primal, limits()).unwrap());
    assert!(is_strongly_convex(&polynomial, &primal, &q(2), limits()).unwrap());
    assert!(!is_strongly_convex(&polynomial, &primal, &q(3), limits()).unwrap());
    let cross = Expr::mul([x[0].clone(), x[1].clone()]);
    assert!(!hessian_is_psd(&cross, &primal, limits()).unwrap());
}

#[test]
fn resource_and_input_boundaries_report_typed_errors() {
    let primal = [Symbol::new("x")];
    let dual = [Symbol::new("s")];
    let x = Expr::symbol(primal[0].clone());
    assert!(matches!(
        hessian_is_psd(&Expr::pow(x.clone(), 20).unwrap(), &primal, limits()),
        Err(ConvexError::ResourceLimit(ConvexResource::Degree))
    ));
    assert!(matches!(
        fenchel_conjugate(ConvexFunction::Expression(&x), &primal, &primal, limits()),
        Err(ConvexError::RepeatedSymbol(_))
    ));
    assert!(matches!(
        fenchel_conjugate(
            ConvexFunction::Expression(&Expr::apply("exp", [x])),
            &primal,
            &dual,
            limits().with_max_branches(1)
        ),
        Err(ConvexError::ResourceLimit(ConvexResource::Branches))
    ));
    assert!(matches!(
        proximal(
            ConvexFunction::Norm(Norm::L1),
            &primal,
            &[q(2)],
            &q(0),
            limits()
        ),
        Err(ConvexError::NonPositiveParameter)
    ));
}

#[test]
fn nested_domain_conditions_are_not_lost_during_recognition() {
    use symrs_core::{ExprStructure, FunctionSymbol};
    let primal = [Symbol::new("x")];
    let dual = [Symbol::new("y")];
    let x = Expr::symbol(primal[0].clone());
    let guarded_x = x.with_domain_condition(DomainCondition::NonZero(x.clone()));
    let raw = Expr::from_structure(
        ExprStructure::Function {
            function: FunctionSymbol::new("exp"),
            args: vec![guarded_x.clone()],
        },
        vec![],
    )
    .unwrap();
    assert!(matches!(
        fenchel_conjugate(ConvexFunction::Expression(&raw), &primal, &dual, limits()),
        Err(ConvexError::UnsupportedExpression)
    ));
    assert_eq!(
        analyze_dcp(&raw, &primal, limits()).unwrap().curvature,
        Curvature::Unknown
    );
    let polynomial = Expr::from_structure(
        ExprStructure::Pow {
            base: guarded_x,
            exponent: 2.into(),
        },
        vec![],
    )
    .unwrap();
    assert_eq!(
        hessian_is_psd(&polynomial, &primal, limits()),
        Err(ConvexError::UnsupportedExpression)
    );
}
