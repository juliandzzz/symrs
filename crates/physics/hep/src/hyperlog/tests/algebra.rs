use super::*;

use std::collections::BTreeMap;

use num_traits::ToPrimitive;

fn integer(value: i64) -> Expr {
    Expr::integer(value)
}

fn word(letters: &[i64]) -> HyperlogWord {
    HyperlogWord::new(letters.iter().map(|letter| integer(*letter)))
}

fn symbol(name: &str) -> Expr {
    Expr::symbol(name)
}

#[test]
fn word_preserves_letters_and_weight() {
    let letters = vec![integer(0), integer(1), symbol("a")];
    let value = HyperlogWord::new(letters.clone());
    assert_eq!(value.letters(), letters.as_slice());
    assert_eq!(value.weight(), 3);
    assert!(!value.is_empty());
    assert!(HyperlogWord::new([]).is_empty());
}

#[test]
fn shuffle_enumerates_interleavings() {
    let left = word(&[1]);
    let right = word(&[0]);
    let shuffled = left.shuffle(&right).collect::<Vec<_>>();
    assert_eq!(shuffled.len(), 2);
    assert!(shuffled.contains(&word(&[0, 1])));
    assert!(shuffled.contains(&word(&[1, 0])));
}

#[test]
fn shuffle_keeps_multiplicity_of_equal_letters() {
    let mut product = HyperlogExpr::from_word(word(&[0]))
        .shuffle(&HyperlogExpr::from_word(word(&[0])))
        .expect("shuffle");
    assert_eq!(product.terms().count(), 1);
    let (shuffled, coefficient) = product.terms().next().expect("term");
    assert_eq!(shuffled, &word(&[0, 0]));
    assert_eq!(coefficient, &integer(2));
    let shuffled = HyperlogExpr::from_word(word(&[1]))
        .shuffle(&HyperlogExpr::from_word(word(&[1])))
        .expect("shuffle");
    assert_eq!(shuffled.terms().count(), 1);
    assert_eq!(shuffled.terms().next().expect("term").1, &integer(2));
    product = HyperlogExpr::new();
    assert!(product.terms().next().is_none());
}

#[test]
fn shuffle_with_empty_word_is_identity() {
    let shuffled = word(&[1, 2])
        .shuffle(&HyperlogWord::new([]))
        .collect::<Vec<_>>();
    assert_eq!(shuffled, vec![word(&[1, 2])]);
}

#[test]
fn coefficients_are_canonical_rational_functions() {
    let mut expression = HyperlogExpr::new();
    expression
        .add_term(word(&[1]), symbol("x"))
        .expect("rational coefficient")
        .add_term(word(&[1]), negate(symbol("x")))
        .expect("rational coefficient");
    assert!(expression.terms().next().is_none());
    let error = expression.add_term(word(&[1]), Expr::apply("Log", [symbol("x")]));
    assert!(matches!(
        error,
        Err(HyperlogError::NonRationalCoefficient(_))
    ));
}

#[test]
fn regularization_moves_zero_letters_to_log_powers() {
    let terms = word(&[1, 0]).regularize();
    assert_eq!(terms.len(), 2);
    assert_eq!(
        (
            terms[0].log_power(),
            terms[0].word(),
            terms[0].coefficient()
        ),
        (0, &word(&[0, 1]), &integer(-1))
    );
    assert_eq!(
        (
            terms[1].log_power(),
            terms[1].word(),
            terms[1].coefficient()
        ),
        (1, &word(&[1]), &integer(1))
    );
    let all_zero = word(&[0, 0]).regularize();
    assert_eq!(all_zero.len(), 1);
    assert_eq!(
        (all_zero[0].log_power(), all_zero[0].word()),
        (2, &HyperlogWord::new([]))
    );
}

#[test]
fn regularization_of_three_letters() {
    let terms = word(&[1, 0, 0]).regularize();
    assert_eq!(terms.len(), 3);
    assert_eq!(
        (
            terms[0].log_power(),
            terms[0].word(),
            terms[0].coefficient()
        ),
        (0, &word(&[0, 0, 1]), &integer(1))
    );
    assert_eq!(
        (
            terms[1].log_power(),
            terms[1].word(),
            terms[1].coefficient()
        ),
        (1, &word(&[0, 1]), &integer(-1))
    );
    assert_eq!(
        (
            terms[2].log_power(),
            terms[2].word(),
            terms[2].coefficient()
        ),
        (2, &word(&[1]), &integer(1))
    );
}

#[test]
fn regularization_expands_back_to_the_word() {
    for letters in [
        &[1, 0][..],
        &[0, 1, 0],
        &[1, 2, 0, 0],
        &[0, 0, 0],
        &[0, 1, 0, 0],
    ] {
        let original = word(letters);
        let mut expanded = BTreeMap::<HyperlogWord, i64>::new();
        for term in original.regularize() {
            let zeros = HyperlogWord::new((0..term.log_power()).map(|_| integer(0)));
            let coefficient = term
                .coefficient()
                .as_rational()
                .and_then(|value| value.to_integer().to_i64())
                .expect("integer regularization coefficient");
            for shuffled in zeros.shuffle(term.word()) {
                *expanded.entry(shuffled).or_insert(0) += coefficient;
            }
        }
        expanded.retain(|_, coefficient| *coefficient != 0);
        assert_eq!(expanded, BTreeMap::from([(original, 1)]));
    }
}

#[test]
fn derivative_of_single_letter() {
    let variable = Symbol::new("z");
    let derivative = word(&[1]).derivative(&variable).expect("derivative");
    assert_eq!(derivative.terms().count(), 1);
    let (derived_word, coefficient) = derivative.terms().next().expect("term");
    assert!(derived_word.is_empty());
    let endpoint = symbol("z");
    let denominator = Expr::add([endpoint, integer(-1)]);
    assert_eq!(coefficient, &Expr::pow(denominator, -1).expect("inverse"));
}

#[test]
fn derivative_removes_the_first_letter() {
    let variable = Symbol::new("z");
    let derivative = word(&[1, 2]).derivative(&variable).expect("derivative");
    let (derived_word, _) = derivative.terms().next().expect("term");
    assert_eq!(derived_word, &word(&[2]));
}

#[test]
fn derivative_refuses_argument_dependent_letters() {
    let variable = Symbol::new("z");
    let value = HyperlogWord::new([symbol("z"), integer(1)]);
    assert!(matches!(
        value.derivative(&variable),
        Err(HyperlogError::ArgumentDependentLetter { .. })
    ));
}

#[test]
fn derivative_applies_the_product_rule_to_coefficients() {
    let variable = Symbol::new("z");
    let mut expression = HyperlogExpr::new();
    expression
        .add_term(word(&[1]), symbol("z"))
        .expect("rational coefficient");
    let derivative = expression.derivative(&variable).expect("derivative");
    assert_eq!(derivative.terms().count(), 2);
}

#[test]
fn classical_logarithm_and_polylogs() {
    let argument = symbol("x");
    assert_eq!(HyperlogWord::new([]).to_expr(&argument), integer(1));
    assert_eq!(
        word(&[0]).to_expr(&argument),
        Expr::apply("Log", [argument.clone()])
    );
    assert_eq!(
        word(&[1]).to_expr(&argument),
        Expr::apply("Log", [Expr::add([integer(1), negate(argument.clone())])])
    );
    assert_eq!(
        word(&[0, 1]).to_expr(&argument),
        negate(polylog(2, argument.clone()))
    );
    assert_eq!(
        word(&[0, 0, 1]).to_expr(&argument),
        negate(polylog(3, argument.clone()))
    );
    let scaled = Expr::mul([
        argument.clone(),
        Expr::pow(integer(2), -1).expect("nonzero denominator"),
    ]);
    assert_eq!(word(&[0, 2]).to_expr(&argument), negate(polylog(2, scaled)));
    assert_eq!(word(&[0, 2]).to_expr(&integer(2)), negate(zeta_value(2)));
    assert_eq!(word(&[0, 0]).to_expr(&integer(1)), integer(0));
    assert_eq!(word(&[1]).to_expr(&integer(0)), integer(0));
}

#[test]
fn zeta_values_at_one() {
    let one = integer(1);
    assert_eq!(word(&[0, 1]).to_expr(&one), negate(zeta_value(2)));
    assert_eq!(word(&[0, 0, 1]).to_expr(&one), negate(zeta_value(3)));
    assert_eq!(word(&[1, 0]).to_expr(&one), zeta_value(2));
}

#[test]
fn formal_g_output_preserves_word_order() {
    let argument = symbol("x");
    assert_eq!(
        word(&[0, 1, 0]).to_expr(&argument),
        Expr::apply("G", [integer(0), integer(1), integer(0), argument])
    );
}

#[test]
fn normalized_argument_scales_letters() {
    let variable = Symbol::new("x");
    let argument = Expr::mul([integer(2), symbol("x")]);
    let (normalized, endpoint) = word(&[2, 4])
        .normalize_argument(&argument, &variable)
        .expect("normalization");
    assert_eq!(normalized, word(&[1, 2]));
    assert_eq!(endpoint, symbol("x"));
    assert!(matches!(
        word(&[1]).normalize_argument(&symbol("y"), &variable),
        Err(HyperlogError::UnnormalizedArgument { .. })
    ));
    assert!(matches!(
        word(&[0]).normalize_argument(&argument, &variable),
        Err(HyperlogError::TrailingZeroScaling { .. })
    ));
    let (identity, _) = word(&[0])
        .normalize_argument(&symbol("x"), &variable)
        .expect("identity scaling");
    assert_eq!(identity, word(&[0]));
}

#[test]
fn unit_endpoint_scaling_preserves_the_exact_word() {
    assert_eq!(
        word(&[0, 4]).normalize_to_one(&integer(2)).unwrap(),
        word(&[0, 2])
    );
    assert!(matches!(
        word(&[1, 0]).normalize_to_one(&integer(2)),
        Err(HyperlogError::TrailingZeroScaling { .. })
    ));
    assert!(word(&[1]).normalize_to_one(&integer(0)).is_err());
}

#[test]
fn expression_to_expr_sums_terms() {
    let argument = symbol("x");
    let mut expression = HyperlogExpr::new();
    expression.add_term(word(&[0]), integer(2)).expect("term");
    let expected = Expr::mul([integer(2), Expr::apply("Log", [argument.clone()])]);
    assert_eq!(expression.to_expr(&argument), expected);
}
