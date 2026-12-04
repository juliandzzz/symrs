use num_traits::ToPrimitive;
use symrs_core::ExprView;

use super::*;
use crate::hyperlog::numeric::evaluate_real;

#[test]
fn collapsing_letters_on_both_ends_have_signed_dlogs() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let one = Expr::integer(1);
    let left = HyperlogWord::new([Expr::mul([Expr::integer(-2), x.clone()])]);
    let right = HyperlogWord::new([Expr::add([
        one.clone(),
        Expr::mul([Expr::integer(2), x.clone()]),
    ])]);
    let logarithm = Expr::apply("Log", [Expr::rational(1, 2).unwrap()]);
    let expected = vec![
        term([], vec![logarithm], 1),
        term([Expr::rational(-1, 2).unwrap()], vec![], 1),
        term([Expr::integer(0)], vec![], -1),
    ];
    assert_eq!(
        change_fibration_basis(&left, &one, variable).unwrap(),
        expected
    );
    let right = change_fibration_basis(&right, &one, variable).unwrap();
    for x in [0.125_f64, 0.4] {
        assert_near(evaluate_basis(&right, x), (2.0 * x / (1.0 + 2.0 * x)).ln());
    }
}

#[test]
fn distinct_valuation_scales_give_a_nonzero_weight_two_boundary() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let one = Expr::integer(1);
    let word = HyperlogWord::new([
        Expr::mul([Expr::integer(-1), x.clone()]),
        Expr::mul([
            Expr::integer(-1),
            Expr::pow(x.clone(), 2).unwrap(),
            Expr::pow(
                Expr::add([one.clone(), Expr::mul([Expr::integer(2), x.clone()])]),
                -1,
            )
            .unwrap(),
        ]),
    ]);
    let terms = change_fibration_basis(&word, &one, variable).unwrap();
    let boundary = terms
        .iter()
        .filter(|term| term.word.is_empty())
        .collect::<Vec<_>>();
    let zeta = Expr::apply("G", [Expr::integer(0), one.clone(), one]);
    assert_eq!(boundary, [&term([], vec![zeta], 1)]);
    for x in [0.125_f64, 0.4] {
        assert_near(
            evaluate_basis(&terms, x),
            numeric_word(&[-x, -x * x / (1.0 + 2.0 * x)], 1.0),
        );
    }
}

#[test]
fn moving_argument_with_clusters_on_both_ends() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let one = Expr::integer(1);
    let endpoint = Expr::pow(Expr::add([one.clone(), x.clone()]), -1).unwrap();
    let word = HyperlogWord::new([
        Expr::mul([
            Expr::add([one, Expr::mul([Expr::integer(2), x.clone()])]),
            endpoint.clone(),
        ]),
        Expr::mul([Expr::integer(-1), x.clone(), endpoint.clone()]),
    ]);
    let terms = change_fibration_basis(&word, &endpoint, variable).unwrap();
    for x in [0.125_f64, 0.4] {
        let z = (1.0 + x).recip();
        assert_near(
            evaluate_basis(&terms, x),
            numeric_word(&[(1.0 + 2.0 * x) * z, -x * z], z),
        );
    }
}

#[test]
fn diverging_letters_repeated_letters_and_exact_endpoint_are_distinguished() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let one = Expr::integer(1);
    let negative = Expr::mul([Expr::integer(-1), x.clone()]);
    let diverging = Expr::mul([Expr::integer(-1), Expr::pow(x.clone(), -1).unwrap()]);
    let word = HyperlogWord::new([diverging, negative.clone()]);
    let terms = change_fibration_basis(&word, &one, variable).unwrap();
    assert!(terms.iter().all(|term| !term.word.is_empty()));
    for x in [0.125_f64, 0.4] {
        assert_near(
            evaluate_basis(&terms, x),
            numeric_word(&[-x.recip(), -x], 1.0),
        );
    }
    let word = HyperlogWord::new([negative.clone(), negative.clone()]);
    let terms = change_fibration_basis(&word, &one, variable).unwrap();
    assert_near(
        evaluate_basis(&terms, 0.4),
        numeric_word(&[-0.4, -0.4], 1.0),
    );
    let word = HyperlogWord::new([negative, one.clone()]);
    let terms = change_fibration_basis(&word, &one, variable).unwrap();
    assert_near(evaluate_basis(&terms, 0.4), numeric_word(&[-0.4, 1.0], 1.0));
}

#[test]
fn argument_scaling_preserves_the_trailing_zero_tangent() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let zero = Expr::integer(0);
    let word = HyperlogWord::new([zero.clone(), zero.clone()]);
    let endpoint = Expr::mul([Expr::integer(2), x.clone()]);
    let terms = change_fibration_basis(&word, &endpoint, variable).unwrap();
    let log_two = Expr::apply("Log", [Expr::integer(2)]);
    assert_eq!(
        terms,
        [
            FibrationTerm {
                constants: vec![log_two.clone(), log_two.clone()],
                word: HyperlogWord::new([]),
                coefficient: integer(2).reciprocal().unwrap()
            },
            term([zero.clone()], vec![log_two], 1),
            term([zero.clone(), zero], vec![], 1),
        ]
    );
    let word = HyperlogWord::new([x.clone()]);
    let endpoint = Expr::mul([Expr::integer(-1), x.clone()]);
    let terms = change_fibration_basis(&word, &endpoint, variable).unwrap();
    assert_near(evaluate_basis(&terms, 0.4), 2_f64.ln());
}

#[test]
fn ambiguous_germs_are_explicit_errors() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let one = Expr::integer(1);
    let word = HyperlogWord::new([x.clone()]);
    assert!(matches!(
        change_fibration_basis(&word, &one, variable),
        Err(FibrationError::InteriorLetter(_))
    ));
    assert!(matches!(
        change_fibration_basis(&word, &x, variable),
        Err(FibrationError::LeadingEndpointLetter)
    ));
    let word = HyperlogWord::new([Expr::integer(0)]);
    assert!(matches!(
        change_fibration_basis(&word, &Expr::integer(-1), variable),
        Err(FibrationError::NonpositiveArgument(_))
    ));
}

#[test]
fn summed_dlogs_cancel_before_quadratic_factorization() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let (a, b) = cancelling_letters(&x);
    let a = HyperlogWord::new([a]);
    let b = HyperlogWord::new([b]);
    assert!(matches!(
        change_fibration_basis(&a, &Expr::integer(1), variable),
        Err(FibrationError::Kernel(RationalKernelError::Nonlinear(_)))
    ));
    assert_eq!(
        change_unit_endpoint_sum_basis(&[(a, integer(1)), (b, integer(-1))], variable, &[])
            .unwrap(),
        [term([Expr::integer(-1)], vec![], 1)]
    );
}

#[test]
fn summed_differential_drops_zero_multipliers_before_rebasing_short_words() {
    let x = Expr::symbol("x");
    let variable = x.as_symbol().unwrap();
    let (a, b) = cancelling_letters(&x);
    let c = Expr::integer(-2);
    // The shuffle of [a] with [c], minus the shuffle of [b] with [c].
    // Neither [a] nor [b] itself has a linear dlog alphabet.
    let source = [
        (HyperlogWord::new([a.clone(), c.clone()]), integer(1)),
        (HyperlogWord::new([c.clone(), a]), integer(1)),
        (HyperlogWord::new([b.clone(), c.clone()]), integer(-1)),
        (HyperlogWord::new([c, b]), integer(-1)),
    ];
    let logarithm = Expr::apply("Log", [Expr::rational(3, 2).unwrap()]);
    assert_eq!(
        change_unit_endpoint_sum_basis(&source, variable, &[]).unwrap(),
        [term([Expr::integer(-1)], vec![logarithm], 1)]
    );
}

#[test]
fn summed_basis_rejects_variable_dependent_weights() {
    let x = Symbol::new("x");
    let source = [(HyperlogWord::new([]), RationalFunction::variable(x.clone()))];
    assert!(matches!(
        change_unit_endpoint_sum_basis(&source, &x, &[]),
        Err(FibrationError::DependentWeight(_))
    ));
}

fn cancelling_letters(x: &Expr) -> (Expr, Expr) {
    // Their logarithm arguments are q and q/(1+x), where q = 2+x^2.
    let x2 = Expr::pow(x.clone(), 2).unwrap();
    let a = Expr::mul([
        Expr::integer(-1),
        Expr::pow(Expr::add([Expr::integer(1), x2.clone()]), -1).unwrap(),
    ]);
    let b = Expr::mul([
        Expr::add([Expr::integer(-1), Expr::mul([Expr::integer(-1), x.clone()])]),
        Expr::pow(
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-1), x.clone()]),
                x2,
            ]),
            -1,
        )
        .unwrap(),
    ]);
    (a, b)
}

fn term<const N: usize>(
    letters: [Expr; N],
    constants: Vec<Expr>,
    coefficient: i64,
) -> FibrationTerm {
    FibrationTerm {
        constants,
        word: HyperlogWord::new(letters),
        coefficient: integer(coefficient),
    }
}

fn evaluate_basis(terms: &[FibrationTerm], x: f64) -> f64 {
    terms
        .iter()
        .map(|term| {
            let letters = term.word.letters().iter().map(real).collect::<Vec<_>>();
            let factors: f64 = term.constants.iter().map(real).product();
            term.coefficient.as_rational().unwrap().to_f64().unwrap()
                * factors
                * numeric_word(&letters, x)
        })
        .sum()
}

fn real(expression: &Expr) -> f64 {
    match expression.view() {
        ExprView::Rational(r) => r.to_f64().unwrap(),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Log", [argument]) => real(argument).ln(),
            ("G", [..]) => {
                let (point, letters) = args.split_last().unwrap();
                let letters = letters.iter().map(real).collect::<Vec<_>>();
                numeric_word(&letters, real(point))
            }
            _ => panic!("cannot evaluate {expression}"),
        },
        _ => panic!("cannot evaluate {expression}"),
    }
}

fn numeric_word(letters: &[f64], x: f64) -> f64 {
    let value = evaluate_real(letters, x)
        .expect("real off-path hyperlogarithm")
        .value;
    assert!(value.im.abs() < 1e-12);
    value.re
}

fn assert_near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}
