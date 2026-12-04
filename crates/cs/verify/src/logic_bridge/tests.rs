use super::*;
use crate::test_support::{n, p, pow, v};
use symrs::Expr;

#[test]
fn integer_comparisons_and_connectives_keep_strictness_and_sign() {
    let x = p(v("x"));
    let bound = p(n(-1));
    let comparisons = [
        (SmtFormula::lt(&x, &bound), false),
        (SmtFormula::le(&x, &bound), true),
        (SmtFormula::gt(&x, &bound), false),
        (SmtFormula::ge(&x, &bound), true),
        (SmtFormula::eq(&x, &bound), true),
        (SmtFormula::ne(&x, &bound), false),
    ];
    let all = comparisons.map(|(comparison, expected)| {
        SmtFormula::Iff(
            Box::new(comparison),
            Box::new(if expected {
                SmtFormula::True
            } else {
                SmtFormula::False
            }),
        )
    });
    let sentence = SmtFormula::eq(&x, &bound).implies(SmtFormula::and_all(all));
    assert!(
        decide_presburger_formula(
            &sentence,
            &[(QuantifierKind::ForAll, Symbol::new("x"))],
            &LogicLimits::default(),
        )
        .unwrap()
    );
}

#[test]
fn lia_rejects_non_affine_nonintegral_and_free_inputs() {
    let x = Symbol::new("x");
    let prefix = [(QuantifierKind::Exists, x)];
    let limits = LogicLimits::default();
    let zero = p(n(0));
    let nonlinear = SmtFormula::gt(&p(pow(v("x"), 2)), &zero);
    let rational = SmtFormula::gt(
        &p(Expr::mul([Expr::rational(1, 2).unwrap(), v("x")])),
        &zero,
    );
    let open = SmtFormula::gt(&p(v("y")), &zero);
    assert!(matches!(
        decide_presburger_formula(&nonlinear, &prefix, &limits),
        Err(LogicBridgeError::NonlinearPolynomial)
    ));
    assert!(matches!(
        decide_presburger_formula(&rational, &prefix, &limits),
        Err(LogicBridgeError::NonintegerCoefficient)
    ));
    assert!(matches!(
        decide_presburger_formula(&open, &prefix, &limits),
        Err(LogicBridgeError::Logic(LogicError::InvalidInput(_)))
    ));
    assert!(matches!(
        eliminate_presburger_quantifiers(&SmtFormula::Prop("flag".into()), &[], &limits),
        Err(LogicBridgeError::PropositionInIntegerFormula(_))
    ));
}

#[test]
fn iff_lowering_respects_limits_before_expansion() {
    let formula = (0..20).fold(SmtFormula::False, |formula, _| {
        SmtFormula::Iff(Box::new(formula), Box::new(SmtFormula::False))
    });
    let limits = LogicLimits {
        max_nodes: 256,
        ..LogicLimits::default()
    };
    assert!(matches!(
        decide_presburger_formula(&formula, &[], &limits),
        Err(LogicBridgeError::Logic(LogicError::LimitExceeded(_)))
    ));
}

#[test]
fn interpolation_keeps_opaque_atoms_distinct_from_proposition_names() {
    let limits = LogicLimits::default();
    let prop = SmtFormula::Prop("0".into());
    let comparison = SmtFormula::eq(&p(v("x")), &p(n(0)));
    let premise = prop.clone() & comparison.clone();
    let result = craig_interpolant_formula(&premise, &comparison, &limits).unwrap();
    assert_eq!(result, comparison);
    assert!(verify_interpolant_formula(&premise, &comparison, &result, &limits).unwrap());
    assert!(!verify_interpolant_formula(&premise, &comparison, &prop, &limits).unwrap());
    let arithmetic_only = SmtFormula::ge(&p(v("x")), &p(n(0)));
    assert!(matches!(
        craig_interpolant_formula(&comparison, &arithmetic_only, &limits),
        Err(LogicBridgeError::Logic(LogicError::InvalidInput(_)))
    ));
}
