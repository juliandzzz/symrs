use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction};
use symrs_core::{Expr, Symbol};
use symrs_hep::hyperlog::algebra::{HyperlogExpr, HyperlogWord};
use symrs_hep::hyperlog::fubini::{
    LinearReducibilityError, LinearReducibilityOptions, find_linear_integration_order,
};
use symrs_hep::hyperlog::integrate::{
    IntegrationError, IntegrationOptions, IntegrationSettings,
    integrate_parametric_auto_with_settings, integrate_zero_to_infinity,
    integrate_zero_to_infinity_with_settings,
};
use symrs_hep::hyperlog::rationalize::{QuadraticRationalization, RationalizationHint};
use symrs_hep::hyperlog::symbol::{SymbolExpr, SymbolWord, classical_polylog_symbol};

#[test]
fn classical_li_two_and_three_have_the_exact_symbol() {
    let z = Expr::symbol("z");
    for weight in [2, 3] {
        let mut entries = vec![z.clone(); weight];
        entries[0] = sub(Expr::integer(1), z.clone());
        let expected = signed(&SymbolExpr::from_tensor(entries).unwrap(), -1);
        assert_eq!(classical_polylog_symbol(weight, &z).unwrap(), expected);

        let mut letters = vec![Expr::integer(0); weight];
        letters[weight - 1] = Expr::integer(1);
        let g = HyperlogWord::new(letters);
        assert_eq!(g.symbol(&z).unwrap(), signed(&expected, -1));
    }
}

#[test]
fn abel_five_term_dilogarithm_identity_vanishes() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let xy = Expr::mul([x.clone(), y.clone()]);
    let one = Expr::integer(1);
    let denominator = sub(one.clone(), xy.clone());
    let u = divide(sub(one.clone(), x.clone()), denominator.clone());
    let v = divide(sub(one, y.clone()), denominator);
    let first = SymbolExpr::from_tensor([u.clone()]).unwrap();
    let second = SymbolExpr::from_tensor([v.clone()]).unwrap();
    let mut relation = signed(&first.shuffle(&second), -1);
    let terms = [
        (x.clone(), 1),
        (y.clone(), 1),
        (xy, -1),
        (Expr::mul([x, v]), -1),
        (Expr::mul([y, u]), -1),
    ];
    for (argument, sign) in terms {
        add_scaled(
            &mut relation,
            &classical_polylog_symbol(2, &argument).unwrap(),
            sign,
        );
    }
    assert!(relation.is_zero(), "{relation:?}");
}

#[test]
fn multiplicative_slots_factor_exactly_even_in_denominators() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let diff = sub(x.clone(), y.clone());
    let sum = Expr::add([x.clone(), y.clone()]);
    let difference_of_squares = sub(Expr::pow(x.clone(), 2).unwrap(), Expr::pow(y, 2).unwrap());
    let inverse_square = Expr::pow(difference_of_squares, -2).unwrap();
    let mut expected = SymbolExpr::new();
    for factor in [diff, sum] {
        add_scaled(
            &mut expected,
            &SymbolExpr::from_tensor([z.clone(), factor]).unwrap(),
            -2,
        );
    }
    assert_eq!(
        SymbolExpr::from_tensor([z.clone(), inverse_square]).unwrap(),
        expected
    );
    assert!(
        SymbolExpr::from_tensor([x, Expr::integer(-7), z])
            .unwrap()
            .is_zero()
    );
    assert!(SymbolExpr::from_tensor([Expr::integer(0)]).is_err());
}

#[test]
fn shuffle_homomorphism_in_weights_two_through_four() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let left = HyperlogExpr::from_word(HyperlogWord::new([y.clone()]));
    for letters in [
        vec![Expr::integer(0)],
        vec![y.clone(), Expr::integer(0)],
        vec![Expr::integer(-1), y.clone(), y],
    ] {
        let right = HyperlogExpr::from_word(HyperlogWord::new(letters));
        let product = left.shuffle(&right).unwrap().symbol(&x).unwrap();
        let tensor_shuffle = left.symbol(&x).unwrap().shuffle(&right.symbol(&x).unwrap());
        assert!(!product.is_zero());
        assert_eq!(product, tensor_shuffle);
        assert!(
            product
                .is_integrable(&[Symbol::new("x"), Symbol::new("y")])
                .unwrap()
        );
    }
}

#[test]
fn integrability_groups_exact_wedges_with_their_residual_word() {
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let sum = Expr::add([x.clone(), y.clone()]);
    let vars = ["x", "y", "z"].map(Symbol::new);
    let synthetic = SymbolExpr::from_tensor([x.clone(), sum.clone()]).unwrap();
    assert!(!synthetic.is_integrable(&vars).unwrap());
    assert!(synthetic.is_integrable(&vars[..1]).unwrap());
    let true_symbol = HyperlogWord::new([y.clone(), sum.clone(), Expr::integer(0)])
        .symbol(&z)
        .unwrap();
    assert!(true_symbol.is_integrable(&vars).unwrap());

    let mut opposite_wedges_different_residuals =
        SymbolExpr::from_tensor([x.clone(), sum.clone(), x.clone()]).unwrap();
    add_scaled(
        &mut opposite_wedges_different_residuals,
        &SymbolExpr::from_tensor([sum, x, y]).unwrap(),
        1,
    );
    assert!(
        !opposite_wedges_different_residuals
            .is_integrable(&vars)
            .unwrap()
    );
}

#[test]
fn first_entry_and_weight_one_projections_are_ordered() {
    let z = Expr::symbol("z");
    let threshold = sub(Expr::integer(1), z.clone());
    let symbol = classical_polylog_symbol(3, &z).unwrap();
    assert!(
        symbol
            .first_entries_allowed(std::slice::from_ref(&threshold))
            .unwrap()
    );
    assert!(
        !symbol
            .first_entries_allowed(std::slice::from_ref(&z))
            .unwrap()
    );

    let delta = symbol.deconcatenate();
    assert_eq!(delta.terms().count(), 4);
    let right_one = delta.project(2, 1);
    let left_one = delta.project(1, 2);
    let coefficient = q(-1);
    let threshold_word = SymbolWord::new([threshold.clone()]).unwrap();
    let z_word = SymbolWord::new([z.clone()]).unwrap();
    let tail = SymbolWord::new([z.clone(), z.clone()]).unwrap();
    let head = SymbolWord::new([threshold, z]).unwrap();
    assert_eq!(
        right_one.terms().collect::<Vec<_>>(),
        vec![(&(head, z_word), &coefficient)]
    );
    assert_eq!(
        left_one.terms().collect::<Vec<_>>(),
        vec![(&(threshold_word, tail), &coefficient)]
    );
}

#[test]
fn named_threshold_chart_rationalizes_the_equal_mass_radical() {
    let [s, w, mass] = ["s", "w", "m"].map(Symbol::new);
    let m2 = RationalFunction::variable(mass).pow(2).unwrap();
    let upper = m2.mul(&RationalFunction::from_rational(q(4))).unwrap();
    let chart =
        QuadraticRationalization::threshold(&s, &w, &RationalFunction::zero(), &upper).unwrap();
    let w = RationalFunction::variable(w);
    let one_minus_w = RationalFunction::one().sub(&w).unwrap();
    let expected = m2
        .mul(&one_minus_w.pow(2).unwrap())
        .unwrap()
        .div(&w)
        .unwrap()
        .neg();
    assert_eq!(chart.variable_map(), &expected);
    assert_eq!(
        chart.pullback(chart.radicand()).unwrap(),
        chart.root_map().pow(2).unwrap()
    );
    let expected_root = m2
        .mul(&RationalFunction::one().sub(&w.pow(2).unwrap()).unwrap())
        .unwrap()
        .div(&w)
        .unwrap();
    assert_eq!(
        chart.root_map().pow(2).unwrap(),
        expected_root.pow(2).unwrap()
    );
}

#[test]
fn opt_in_chart_integrates_a_radical_with_the_endpoint_jacobian() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let radicand = Expr::add([Expr::pow(x.clone(), 2).unwrap(), Expr::integer(1)]);
    let root = Expr::pow_rational(radicand, BigRational::new(1.into(), 2.into())).unwrap();
    let integrand = divide(
        Expr::integer(1),
        Expr::mul([root.clone(), Expr::add([x, root])]),
    );
    assert!(
        integrate_zero_to_infinity(&integrand, &variable, &IntegrationOptions::default()).is_err()
    );
    let settings = IntegrationSettings {
        rationalize: true,
        ..IntegrationSettings::default()
    };
    let result =
        integrate_zero_to_infinity_with_settings(&integrand, &variable, &settings).unwrap();
    assert_eq!(result, Expr::integer(1));
    let result = integrate_parametric_auto_with_settings(
        &integrand,
        &[variable, Symbol::new("gauge")],
        &settings,
        &LinearReducibilityOptions::default(),
    )
    .unwrap();
    assert_eq!(result, Expr::integer(1));
}

#[test]
fn weight_ceiling_can_exceed_ten_without_changing_the_legacy_default() {
    let variable = Symbol::new("x");
    let x = Expr::symbol(variable.name());
    let word = HyperlogWord::new(vec![Expr::integer(-1); 11]).to_formal_expr(&x);
    let integrand = divide(
        word,
        Expr::pow(Expr::add([Expr::integer(1), x]), 2).unwrap(),
    );
    assert!(matches!(
        integrate_zero_to_infinity(&integrand, &variable, &IntegrationOptions::default()),
        Err(IntegrationError::WeightLimit)
    ));
    let settings = IntegrationSettings {
        max_weight: 12,
        ..IntegrationSettings::default()
    };
    assert_eq!(
        integrate_zero_to_infinity_with_settings(&integrand, &variable, &settings).unwrap(),
        Expr::integer(1)
    );
}

#[test]
fn reduction_distinguishes_budget_limits_and_quadratic_or_higher_candidates() {
    let x = Expr::symbol("x");
    let symbols = ["x", "w"].map(Symbol::new);
    let quadratic = Polynomial::from_expr(&Expr::add([
        Expr::pow(x.clone(), 2).unwrap(),
        Expr::integer(1),
    ]))
    .unwrap();
    let cubic = Polynomial::from_expr(&Expr::add([
        Expr::pow(x.clone(), 3).unwrap(),
        x.clone(),
        Expr::integer(1),
    ]))
    .unwrap();
    let report = find_linear_integration_order(
        &[quadratic, cubic],
        &symbols[..1],
        &LinearReducibilityOptions::default(),
    )
    .unwrap();
    let hints = report
        .order
        .rationalization_hints(&symbols[0], &symbols[1])
        .unwrap();
    assert!(
        hints
            .iter()
            .any(|hint| matches!(hint, RationalizationHint::Quadratic { .. }))
    );
    assert!(
        hints
            .iter()
            .any(|hint| matches!(hint, RationalizationHint::HigherDegree { degree: 3, .. }))
    );

    let linear =
        Polynomial::from_expr(&Expr::add([x, Expr::symbol("w"), Expr::integer(1)])).unwrap();
    let exhausted = LinearReducibilityOptions {
        max_graph_projections: 0,
        ..LinearReducibilityOptions::default()
    };
    assert!(matches!(
        find_linear_integration_order(&[linear], &symbols, &exhausted),
        Err(LinearReducibilityError::ProjectionBudgetExhausted { limit: 0 })
    ));
}

#[test]
fn compatibility_graph_retries_a_quadratic_discriminant_chart() {
    let [x, y] = ["x", "y"].map(Expr::symbol);
    let shifted_x = Expr::add([
        x.clone(),
        Expr::mul([Expr::rational(5, 4).unwrap(), y.clone()]),
        Expr::integer(2),
    ]);
    let square = Expr::pow(shifted_x.clone(), 2).unwrap();
    let discriminant_quarter = Expr::mul([y.clone(), Expr::add([y, Expr::integer(2)])]);
    let polynomial = sub(square, discriminant_quarter);
    let denominator = Expr::pow(polynomial, 2).unwrap();
    let integrand = divide(Expr::mul([Expr::integer(2), shifted_x]), denominator);
    let vars = ["x", "y", "gauge"].map(Symbol::new);
    let search = LinearReducibilityOptions::default();
    assert!(matches!(
        integrate_parametric_auto_with_settings(
            &integrand,
            &vars,
            &IntegrationSettings::default(),
            &search
        ),
        Err(IntegrationError::ObstructedOrder(_))
    ));
    let options = IntegrationSettings {
        rationalize: true,
        ..IntegrationSettings::default()
    };
    let result =
        integrate_parametric_auto_with_settings(&integrand, &vars, &options, &search).unwrap();
    assert_eq!(result, Expr::rational(2, 3).unwrap());
}

#[test]
fn goncharov_coproduct_uses_subsequences_not_only_splits() {
    use symrs_hep::hyperlog::coproduct::IteratedIntegral;

    let zero = Expr::integer(0);
    let [a, b, c, z] = ["a", "b", "c", "z"].map(Expr::symbol);
    let word = HyperlogWord::new([a.clone(), b.clone(), c.clone()]);
    let full = word.coproduct(&z);
    assert_eq!(full.terms().count(), 8);
    let component = full.project(1, 2);
    let left = IteratedIntegral::new(zero.clone(), [b.clone()], z.clone());
    let before = IteratedIntegral::new(zero, [c], b.clone());
    let after = IteratedIntegral::new(b, [a], z);
    assert!(
        component
            .terms()
            .any(|(term, coefficient)| term.left() == Some(&left)
                && term.right().len() == 2
                && term.right().contains(&before)
                && term.right().contains(&after)
                && coefficient == &q(1))
    );
}

fn q(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn sub(lhs: Expr, rhs: Expr) -> Expr {
    Expr::add([lhs, Expr::mul([Expr::integer(-1), rhs])])
}

fn divide(numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([numerator, Expr::pow(denominator, -1).unwrap()])
}

fn signed(expr: &SymbolExpr, scale: i32) -> SymbolExpr {
    let mut scaled = SymbolExpr::new();
    add_scaled(&mut scaled, expr, scale);
    scaled
}

fn add_scaled(output: &mut SymbolExpr, input: &SymbolExpr, scale: i32) {
    let scale = q(scale);
    for (word, coefficient) in input.terms() {
        output.add_term(word.clone(), coefficient * &scale);
    }
}
