use std::cmp::Ordering;

use num_rational::BigRational;

use crate::math::solving::real_algebraic::{RealAlgebraic, real_roots};
use crate::{Expr, Polynomial, PolynomialError, Symbol};

use super::cad::{CadCellKind, cylindrical_algebraic_decomposition};
use super::formula::{Quantifier, RealFormula, RelationOp};
use super::limits::{CadLimits, GeometryError, GeometryResource};
use super::qe::{decide_real_sentence, eliminate_quantifiers};
use super::sos::{SosCertificate, SosDecomposition, try_decompose_sos, verify_sos_certificate};
use super::sturm_habicht::{
    SturmEndpoint, count_real_roots, count_real_roots_in_open_interval, sturm_habicht_sequence,
    tarski_query,
};
use super::wu::{WuProofResult, characteristic_set, pseudo_rem, wu_prove_theorem};

#[test]
fn formula_dsl_flattens_boolean_chains_and_decides_exactly() {
    let x = p(v("x"));
    let zero = Polynomial::zero();
    let one = Polynomial::one();
    let eq = RealFormula::eq(&x, &one);
    let le = RealFormula::le(&zero, &x);
    let gt = RealFormula::gt(&x, &zero);
    let conjunction = eq.clone() & le.clone() & gt.clone();
    assert_eq!(
        conjunction,
        RealFormula::And(vec![eq.clone(), le.clone(), gt.clone()])
    );
    assert_eq!(
        eq.clone() | le.clone() | !gt.clone(),
        RealFormula::Or(vec![eq.clone(), le, RealFormula::Not(Box::new(gt))])
    );
    assert_eq!(!(!eq.clone()), eq);
    assert_eq!(RealFormula::and_all([]), RealFormula::True);
    assert_eq!(RealFormula::or_all([]), RealFormula::False);
    assert_eq!(
        RealFormula::eq_zero(x),
        RealFormula::expr_eq(&v("x"), &int(0)).unwrap()
    );

    let variable = Symbol::new("x");
    let sentence = RealFormula::exists(variable.clone(), conjunction.clone());
    let decision = sentence.decide().unwrap();
    assert!(decision.is_true());
    assert!(!decision.is_false());
    let evidence = decision.evidence().unwrap();
    assert_eq!(evidence[0].0, variable);
    assert!(
        conjunction
            .evaluate(evidence, CadLimits::default())
            .unwrap()
    );

    let universal = RealFormula::forall(variable, conjunction.clone())
        .decide()
        .unwrap();
    assert!(universal.is_false());
    assert!(
        !conjunction
            .evaluate(universal.evidence().unwrap(), CadLimits::default())
            .unwrap()
    );
    assert!(matches!(
        conjunction.decide(),
        Err(GeometryError::OpenFormula)
    ));
    assert!(matches!(
        sentence.decide_with_limits(CadLimits::default().with_max_steps(0)),
        Err(GeometryError::ResourceLimit { .. })
    ));
}

#[test]
fn formula_dsl_eliminates_quantifiers_without_closing_free_variables() {
    let square = pow(v("x"), 2);
    let formula = RealFormula::exists(
        Symbol::new("x"),
        RealFormula::expr_eq(&square, &v("y")).unwrap(),
    );
    let reduced = formula.eliminate_quantifiers().unwrap();
    assert_eq!(reduced.free_variables(), [Symbol::new("y")].into());
    assert_at(&reduced, &[("y", -1)], false);
    assert_at(&reduced, &[("y", 0)], true);
    assert_at(&reduced, &[("y", 1)], true);
    assert!(matches!(
        formula.eliminate_quantifiers_with_limits(CadLimits::default().with_max_steps(0)),
        Err(GeometryError::ResourceLimit { .. })
    ));
}

#[test]
fn expression_relations_reject_guarded_and_non_polynomial_operands() {
    let x = v("x");
    let quotient = mul([x.clone(), Expr::pow(x.clone(), -1).unwrap()]);
    assert!(matches!(
        RealFormula::expr_eq(&quotient, &quotient),
        Err(GeometryError::Polynomial(PolynomialError::DomainRestricted))
    ));
    let unsupported = Expr::apply("unknown", [x]);
    assert!(matches!(
        RealFormula::expr_eq(&unsupported, &unsupported),
        Err(GeometryError::Polynomial(
            PolynomialError::UnsupportedExpression(_)
        ))
    ));
}

#[test]
fn formula_prenex_avoids_capture_and_dualizes_implication() {
    let x = Symbol::new("x");
    let x_poly = p(v("x"));
    let formula = RealFormula::Implies(
        Box::new(exists("x", atom(sub(v("x"), int(1)), RelationOp::Eq))),
        Box::new(RealFormula::atom(x_poly, RelationOp::Gt)),
    );
    assert!(formula.free_variables().iter().eq(std::iter::once(&x)));
    let (prefix, matrix) = formula.prenex_normal_form(CadLimits::default()).unwrap();
    let [Quantifier::ForAll(bound)] = prefix.as_slice() else {
        panic!("expected a dualized existential")
    };
    assert_ne!(bound, &x);
    assert!(matrix.free_variables().contains(bound));
    let result = eliminate_quantifiers(&formula, CadLimits::default()).unwrap();
    assert_at(&result, &[("x", -1)], false);
    assert_at(&result, &[("x", 0)], false);
    assert_at(&result, &[("x", 1)], true);
}

#[test]
fn exact_formula_sign_at_dependent_algebraic_coordinates() {
    let x = real_roots(&p(sub(pow(v("x"), 2), int(2))))
        .unwrap()
        .pop()
        .unwrap();
    let y = real_roots(&p(sub(pow(v("y"), 4), int(2))))
        .unwrap()
        .pop()
        .unwrap();
    let formula = atom(sub(v("x"), pow(v("y"), 2)), RelationOp::Eq);
    let sample = [(Symbol::new("x"), x), (Symbol::new("y"), y)];
    assert!(formula.evaluate(&sample, CadLimits::default()).unwrap());
    assert!(matches!(
        formula.evaluate(&sample[..1], CadLimits::default()),
        Err(GeometryError::MissingVariable(_))
    ));
}

#[test]
fn bounded_sine_proves_global_quadratic_inequality_without_assuming_converse() {
    let x = v("x");
    let sine = Expr::apply("sin", [x.clone()]);
    let lhs = add([pow(x.clone(), 2), int(1)]);
    let rhs = mul([int(2), x.clone(), sine.clone()]);
    let limits = CadLimits::default().with_max_cells(0);
    assert!(RealFormula::proves_bounded_comparison(&lhs, &rhs, RelationOp::Ge, limits).unwrap());
    assert!(RealFormula::proves_bounded_comparison(&rhs, &lhs, RelationOp::Le, limits).unwrap());
    assert!(!RealFormula::proves_bounded_comparison(&x, &sine, RelationOp::Ge, limits).unwrap());
    let partial = Expr::apply("sin", [Expr::pow(x, -1).unwrap()]);
    assert!(
        !RealFormula::proves_bounded_comparison(&int(1), &partial, RelationOp::Ge, limits).unwrap()
    );
}

#[test]
fn habicht_coefficients_and_one_sided_variations() {
    let x = Symbol::new("x");
    let polynomial = p(sub(pow(v("x"), 3), v("x")));
    let limits = CadLimits::default();
    let sequence = sturm_habicht_sequence(&polynomial, &x, limits).unwrap();
    assert_eq!(sequence.member(3), Some(&polynomial));
    assert_eq!(
        sequence.member(2),
        Some(&p(sub(mul([int(3), pow(v("x"), 2)]), int(1))))
    );
    assert_eq!(sequence.member(1), Some(&p(mul([int(6), v("x")]))));
    assert_eq!(sequence.member(0), Some(&p(int(4))));
    let left = sequence
        .variations(&SturmEndpoint::Below(q(0)), limits)
        .unwrap();
    let right = sequence
        .variations(&SturmEndpoint::Above(q(0)), limits)
        .unwrap();
    assert_eq!(left - right, 1);
    assert_eq!(count_real_roots(&polynomial, &x, limits).unwrap(), 3);
}

#[test]
fn habicht_open_interval_excludes_repeated_endpoint_roots() {
    let x = Symbol::new("x");
    let limits = CadLimits::default();
    let irrational = p(sub(pow(v("x"), 2), int(2)));
    assert_eq!(
        count_real_roots_in_open_interval(&irrational, &x, Some(q(0)), Some(q(2)), limits).unwrap(),
        1
    );

    let repeated = p(mul([
        pow(v("x"), 2),
        pow(sub(v("x"), int(1)), 4),
        pow(sub(v("x"), int(2)), 3),
    ]));
    for (lower, upper, count) in [
        (None, None, 3),
        (None, Some(q(2)), 2),
        (Some(q(0)), None, 2),
        (Some(q(0)), Some(q(2)), 1),
        (Some(q(1)), Some(q(1)), 0),
        (Some(q(2)), Some(q(1)), 0),
    ] {
        assert_eq!(
            count_real_roots_in_open_interval(&repeated, &x, lower, upper, limits).unwrap(),
            count
        );
    }
}

#[test]
fn tarski_counts_distinct_roots_and_ignores_zero_queries() {
    let x = Symbol::new("x");
    let polynomial = p(mul([
        pow(sub(v("x"), int(1)), 2),
        add([v("x"), int(2)]),
        v("x"),
    ]));
    let limits = CadLimits::default();
    assert_eq!(
        tarski_query(&polynomial, &p(v("x")), &x, limits).unwrap(),
        0
    );
    assert_eq!(
        tarski_query(&polynomial, &p(add([v("x"), int(1)])), &x, limits).unwrap(),
        1
    );
    assert_eq!(
        tarski_query(&polynomial, &polynomial, &x, limits).unwrap(),
        0
    );
    assert_eq!(count_real_roots(&polynomial, &x, limits).unwrap(), 3);
}

#[test]
fn cad_circle_has_thirteen_cells_with_exact_dimensions_and_signs() {
    let polynomial = p(sub(add([pow(v("x"), 2), pow(v("y"), 2)]), int(1)));
    let tree = cylindrical_algebraic_decomposition(
        &[polynomial],
        &order(&["x", "y"]),
        CadLimits::default(),
    )
    .unwrap();
    assert_eq!(tree.cells_at(1).count(), 5);
    let counts = tree.cells_at(2).fold([0; 3], |mut counts, cell| {
        counts[cell.dimension()] += 1;
        counts
    });
    assert_eq!(counts, [2, 6, 5]);
    assert_eq!(
        tree.cells_at(2)
            .filter(|c| c.sign_table() == [Some(Ordering::Equal)])
            .count(),
        4
    );
    assert_eq!(
        tree.cells_at(2)
            .filter(|c| c.sign_table() == [Some(Ordering::Less)])
            .count(),
        1
    );
    assert!(tree.cells_at(2).all(|c| c.kind() != CadCellKind::Root));
}

#[test]
fn cad_tangent_circles_and_umbrella_nullification() {
    let circle = |x: Expr| p(sub(add([pow(x, 2), pow(v("y"), 2)]), int(1)));
    let circles = [circle(v("x")), circle(sub(v("x"), int(2)))];
    let tree =
        cylindrical_algebraic_decomposition(&circles, &order(&["x", "y"]), CadLimits::default())
            .unwrap();
    assert_eq!(tree.cells_at(2).count(), 21);
    assert_eq!(
        tree.cells_at(2)
            .filter(|c| c.sign_table() == [Some(Ordering::Equal); 2])
            .count(),
        1
    );
    let umbrella = p(sub(pow(v("x"), 2), mul([pow(v("y"), 2), v("z")])));
    let decomposition = cylindrical_algebraic_decomposition(
        &[umbrella],
        &order(&["y", "z", "x"]),
        CadLimits::default(),
    )
    .unwrap();
    // The projected coordinate factor z still separates its fiber at y = 0.
    assert_eq!(decomposition.cells_at(3).count(), 27);
    assert_eq!(
        decomposition
            .cells_at(3)
            .filter(|c| c.sign_table() == [Some(Ordering::Equal)])
            .count(),
        9
    );
}

#[test]
fn cad_handles_degree_drop_and_discards_wrong_algebraic_conjugates() {
    let dropping = p(sub(add([mul([v("x"), pow(v("y"), 2)]), v("y")]), int(1)));
    let limits = CadLimits::default();
    let tree =
        cylindrical_algebraic_decomposition(&[dropping], &order(&["x", "y"]), limits).unwrap();
    assert_eq!(tree.cells_at(2).count(), 17);
    let base = p(sub(pow(v("x"), 2), int(2)));
    let line = p(sub(v("y"), v("x")));
    let tree =
        cylindrical_algebraic_decomposition(&[base, line], &order(&["x", "y"]), limits).unwrap();
    for base in tree.cells_at(1) {
        assert_eq!(base.children().len(), 3);
        assert_eq!(base.children()[1].sign_table()[1], Some(Ordering::Equal));
    }
}

#[test]
fn cad_ignores_identically_zero_other_conjugate_fibers() {
    let base = p(sub(pow(v("x"), 2), int(2)));
    let line = p(sub(v("y"), v("x")));
    let fiber = p(mul([add([v("x"), v("y")]), sub(v("z"), int(1))]));
    let input = [base, line, fiber];
    let tree =
        cylindrical_algebraic_decomposition(&input, &order(&["x", "y", "z"]), CadLimits::default())
            .unwrap();
    let dependent_sections: Vec<_> = tree
        .cells_at(2)
        .filter(|c| c.sign_table()[..2] == [Some(Ordering::Equal); 2])
        .collect();
    assert_eq!(dependent_sections.len(), 2);
    for cell in dependent_sections {
        assert_eq!(cell.children().len(), 3);
        assert_eq!(cell.children()[1].sign_table()[2], Some(Ordering::Equal));
    }
}

#[test]
fn cad_limits_fail_explicitly() {
    let polynomial = p(sub(pow(v("x"), 2), int(2)));
    let result = cylindrical_algebraic_decomposition(
        &[polynomial],
        &order(&["x"]),
        CadLimits::default().with_max_cells(2),
    );
    assert!(matches!(
        result,
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Cells,
            limit: 2
        })
    ));
}

#[test]
fn quadratic_qe_includes_linear_and_constant_strata() {
    let polynomial = add([mul([v("a"), pow(v("x"), 2)]), mul([v("b"), v("x")]), v("c")]);
    let result = eliminate_quantifiers(
        &exists("x", atom(polynomial, RelationOp::Eq)),
        CadLimits::default().with_max_cells(0),
    )
    .unwrap();
    for (a, b, c, want) in [
        (1, 0, 1, false),
        (-1, 0, 1, true),
        (1, 2, 1, true),
        (0, 1, 4, true),
        (0, 0, 0, true),
        (0, 0, 1, false),
    ] {
        assert_at(&result, &[("a", a), ("b", b), ("c", c)], want);
    }
}

#[test]
fn shifted_square_quartic_eliminates_without_projecting_parameters() {
    let limits = CadLimits::default().with_max_cells(0);
    let square = mul([pow(sub(v("x"), v("a")), 2), pow(sub(v("x"), v("b")), 2)]);
    let quartic = add([square, v("c")]);
    let result =
        eliminate_quantifiers(&forall("x", atom(quartic, RelationOp::Ge)), limits).unwrap();
    assert_eq!(result, atom(v("c"), RelationOp::Ge));
}

#[test]
fn shifted_square_quartic_counts_vertex_and_zero_minima() {
    let limits = CadLimits::default().with_max_cells(0);
    let square = pow(add([pow(v("x"), 2), v("a")]), 2);
    let quartic = sub(v("b"), square);
    let nonpositive =
        eliminate_quantifiers(&forall("x", atom(quartic.clone(), RelationOp::Le)), limits).unwrap();
    let has_root =
        eliminate_quantifiers(&exists("x", atom(quartic, RelationOp::Eq)), limits).unwrap();
    for a in -2i64..=2 {
        for b in -1..=5 {
            let point = [("a", a), ("b", b)];
            let bound = a.max(0).pow(2);
            assert_at(&nonpositive, &point, b <= bound);
            assert_at(&has_root, &point, b >= bound);
        }
    }
}

#[test]
fn guarded_linear_and_quadratic_virtual_substitution() {
    let limits = CadLimits::default().with_max_cells(0);
    let linear = exists(
        "x",
        RealFormula::And(vec![
            atom(sub(mul([int(-2), v("x")]), v("a")), RelationOp::Eq),
            atom(v("x"), RelationOp::Gt),
        ]),
    );
    let linear = eliminate_quantifiers(&linear, limits).unwrap();
    assert_at(&linear, &[("a", -1)], true);
    assert_at(&linear, &[("a", 0)], false);
    assert_at(&linear, &[("a", 1)], false);
    let quadratic = exists(
        "x",
        RealFormula::And(vec![
            atom(sub(v("a"), pow(v("x"), 2)), RelationOp::Eq),
            atom(sub(v("x"), int(1)), RelationOp::Gt),
        ]),
    );
    let quadratic = eliminate_quantifiers(&quadratic, limits).unwrap();
    for (a, expected) in [(-1, false), (0, false), (1, false), (2, true), (4, true)] {
        assert_at(&quadratic, &[("a", a)], expected);
    }
}

#[test]
fn general_cad_qe_describes_one_and_two_free_coordinates() {
    let limits = CadLimits::default();
    let region = add([pow(v("y"), 4), pow(v("x"), 2), int(-1)]);
    let sentence = exists(
        "y",
        RealFormula::And(vec![
            atom(region, RelationOp::Eq),
            atom(v("x"), RelationOp::Gt),
        ]),
    );
    let result = eliminate_quantifiers(&sentence, limits).unwrap();
    let RealFormula::And(interval) = &result else {
        panic!("expected a single interval")
    };
    assert_eq!(interval.len(), 2);
    for (x, expected) in [(-2, false), (-1, false), (0, false), (1, true), (2, false)] {
        assert_at(&result, &[("x", x)], expected);
    }
    let region = add([pow(v("z"), 4), pow(v("x"), 2), pow(v("y"), 2), int(-1)]);
    let result = eliminate_quantifiers(&exists("z", atom(region, RelationOp::Eq)), limits).unwrap();
    for (x, y, expected) in [
        (0, 0, true),
        (0, 1, true),
        (0, -1, true),
        (1, 1, false),
        (2, 0, false),
    ] {
        assert_at(&result, &[("x", x), ("y", y)], expected);
    }
}

#[test]
fn decides_alternating_sentences_with_counterexamples() {
    let limits = CadLimits::default();
    let cube = forall(
        "x",
        exists("y", atom(sub(pow(v("y"), 3), v("x")), RelationOp::Eq)),
    );
    assert!(decide_real_sentence(&cube, limits).unwrap().is_true());
    let inverse = forall(
        "x",
        exists(
            "y",
            atom(sub(mul([v("x"), v("y")]), int(1)), RelationOp::Eq),
        ),
    );
    let result = decide_real_sentence(&inverse, limits).unwrap();
    assert!(!result.is_true());
    assert!(result.evidence().unwrap()[0].1.is_zero());
    let exists = exists("x", atom(sub(pow(v("x"), 2), int(2)), RelationOp::Eq));
    let result = decide_real_sentence(&exists, limits).unwrap();
    assert!(result.is_true());
    let (_, matrix) = exists.prenex_normal_form(limits).unwrap();
    assert!(matrix.evaluate(result.evidence().unwrap(), limits).unwrap());
}

#[test]
fn sos_certificates_reproduce_the_polynomial_and_require_psd() {
    let limits = CadLimits::default();
    let x = order(&["x"]);
    let basis = vec![vec![0], vec![1]];
    let square = p(pow(add([v("x"), int(1)]), 2));
    let certificate = SosCertificate::from_gram(
        x.clone(),
        basis.clone(),
        vec![vec![q(1), q(1)], vec![q(1), q(1)]],
        limits,
    )
    .unwrap();
    assert!(verify_sos_certificate(&square, &certificate, limits).unwrap());
    assert!(certificate.verify(&square).unwrap());
    assert_eq!(
        certificate.weighted_squares(limits).unwrap().unwrap(),
        [(q(1), p(add([v("x"), int(1)])))]
    );
    assert!(!verify_sos_certificate(&p(v("x")), &certificate, limits).unwrap());
    assert!(!certificate.verify(&p(v("x"))).unwrap());
    let bad = SosCertificate::from_gram(x, basis, vec![vec![q(0), q(1)], vec![q(1), q(1)]], limits)
        .unwrap();
    assert!(
        !verify_sos_certificate(
            &p(add([pow(v("x"), 2), mul([int(2), v("x")])])),
            &bad,
            limits
        )
        .unwrap()
    );
}

#[test]
fn sos_univariate_factors_and_multivariate_gram_search() {
    let limits = CadLimits::default();
    let repeated = mul([pow(sub(v("x"), int(2)), 4), add([pow(v("x"), 2), int(3)])]);
    let quartic = add([
        pow(v("x"), 4),
        pow(v("y"), 4),
        mul([int(-1), pow(v("x"), 2), pow(v("y"), 2)]),
    ]);
    for polynomial in [p(repeated), p(quartic), p(int(0))] {
        let SosDecomposition::Certified(certificate) =
            try_decompose_sos(&polynomial, limits).unwrap()
        else {
            panic!("expected an SOS certificate for {}", polynomial.to_expr())
        };
        assert!(verify_sos_certificate(&polynomial, &certificate, limits).unwrap());
    }
    assert_eq!(
        try_decompose_sos(&p(sub(pow(v("x"), 2), int(2))), limits).unwrap(),
        SosDecomposition::NotSos
    );
    let nondominant = p(add([
        mul([int(8), pow(v("x"), 4)]),
        mul([int(24), pow(v("x"), 3)]),
        mul([int(35), pow(v("x"), 2)]),
        mul([int(24), v("x")]),
        int(8),
    ]));
    assert_eq!(
        try_decompose_sos(&nondominant, limits.with_sos_search(0, 0)).unwrap(),
        SosDecomposition::Undetermined
    );
    let SosDecomposition::Certified(certificate) = try_decompose_sos(&nondominant, limits).unwrap()
    else {
        panic!("the affine Gram search must move the conservative initial diagonal");
    };
    assert!(verify_sos_certificate(&nondominant, &certificate, limits).unwrap());
}

#[test]
fn sos_certifies_the_ternary_sextic_amgm_gap() {
    let [x, y, z] = [v("x"), v("y"), v("z")];
    let polynomial = p(sub(
        add([pow(x.clone(), 6), pow(y.clone(), 6), pow(z.clone(), 6)]),
        mul([int(3), pow(x, 2), pow(y, 2), pow(z, 2)]),
    ));
    // The rational-grid height is zero; only the algebraic search can find it.
    let limits = CadLimits::default().with_sos_search(4096, 0);
    let SosDecomposition::Certified(certificate) = try_decompose_sos(&polynomial, limits).unwrap()
    else {
        panic!("expected a binomial-square certificate");
    };
    assert!(certificate.verify(&polynomial).unwrap());
}

#[test]
fn motzkin_is_nonnegative_but_not_sos() {
    let motzkin = p(add([
        mul([pow(v("x"), 4), pow(v("y"), 2)]),
        mul([pow(v("x"), 2), pow(v("y"), 4)]),
        mul([int(-3), pow(v("x"), 2), pow(v("y"), 2)]),
        int(1),
    ]));
    assert_eq!(
        try_decompose_sos(&motzkin, CadLimits::default()).unwrap(),
        SosDecomposition::NotSos
    );
}

#[test]
fn wu_pseudo_remainder_uses_full_initial_power_and_builds_new_equations() {
    let polynomial = p(add([pow(v("x"), 4), int(1)]));
    let divisor = p(add([mul([v("a"), pow(v("x"), 2)]), int(1)]));
    let limits = CadLimits::default();
    let remainder = pseudo_rem(&polynomial, &divisor, &Symbol::new("x"), limits).unwrap();
    assert_eq!(remainder, p(add([pow(v("a"), 3), v("a")])));
    let hypotheses = [p(sub(v("y"), v("x"))), p(sub(v("y"), int(1)))];
    let set = characteristic_set(&hypotheses, &order(&["x", "y"]), limits).unwrap();
    assert_eq!(set.equations().count(), 2);
    asserted_proved(&hypotheses, &p(sub(v("x"), int(1))), &["x", "y"]);
}

#[test]
fn wu_proves_tangency_by_square_free_reduction_of_a_derived_equation() {
    let circle = p(sub(add([pow(v("x"), 2), pow(v("y"), 2)]), int(1)));
    let tangent = p(sub(v("y"), int(1)));
    let x = p(v("x"));
    let WuProofResult::Proved {
        characteristic_set,
        non_degeneracy_conditions,
    } = wu_prove_theorem(&[circle, tangent.clone()], &x, &order(&["y", "x"])).unwrap()
    else {
        panic!("expected a Wu proof");
    };
    assert!(non_degeneracy_conditions.is_empty());
    assert_eq!(
        characteristic_set.equations().collect::<Vec<_>>(),
        vec![&tangent, &x]
    );

    let powers = p(mul([
        pow(sub(v("x"), int(1)), 2),
        pow(add([v("x"), int(1)]), 3),
    ]));
    assert!(matches!(
        wu_prove_theorem(&[powers], &x, &order(&["x"])).unwrap(),
        WuProofResult::Disproved { .. }
    ));
}

#[test]
fn wu_proves_the_midpoint_and_thales_theorems() {
    let midpoint = |mid, endpoint| p(sub(mul([int(2), v(mid)]), v(endpoint)));
    let hypotheses = [
        midpoint("mx", "bx"),
        midpoint("my", "by"),
        midpoint("nx", "cx"),
        midpoint("ny", "cy"),
    ];
    let parallel = p(sub(
        mul([sub(v("nx"), v("mx")), sub(v("cy"), v("by"))]),
        mul([sub(v("ny"), v("my")), sub(v("cx"), v("bx"))]),
    ));
    asserted_proved(
        &hypotheses,
        &parallel,
        &["bx", "by", "cx", "cy", "mx", "my", "nx", "ny"],
    );
    let on_circle = p(sub(
        add([pow(sub(v("x"), v("m")), 2), pow(v("y"), 2)]),
        pow(v("m"), 2),
    ));
    let right_angle = p(add([mul([v("x"), sub(v("x"), v("b"))]), pow(v("y"), 2)]));
    asserted_proved(
        &[midpoint("m", "b"), on_circle],
        &right_angle,
        &["b", "x", "y", "m"],
    );
}

fn p(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).unwrap()
}
fn v(name: &str) -> Expr {
    Expr::symbol(name)
}
fn int(value: i64) -> Expr {
    Expr::integer(value)
}
fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}
fn pow(base: Expr, exponent: u32) -> Expr {
    Expr::pow(base, exponent).unwrap()
}
fn add(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::add(terms)
}
fn mul(terms: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::mul(terms)
}
fn sub(left: Expr, right: Expr) -> Expr {
    add([left, mul([int(-1), right])])
}
fn order(variables: &[&str]) -> Vec<Symbol> {
    variables.iter().map(Symbol::new).collect()
}
fn atom(expression: Expr, op: RelationOp) -> RealFormula {
    RealFormula::atom(p(expression), op)
}
fn exists(variable: &str, body: RealFormula) -> RealFormula {
    RealFormula::Exists(Symbol::new(variable), Box::new(body))
}
fn forall(variable: &str, body: RealFormula) -> RealFormula {
    RealFormula::ForAll(Symbol::new(variable), Box::new(body))
}
fn assert_at(formula: &RealFormula, point: &[(&str, i64)], expected: bool) {
    let sample: Vec<_> = point
        .iter()
        .map(|(variable, coordinate)| {
            (
                Symbol::new(variable),
                RealAlgebraic::from_rational(q(*coordinate)).unwrap(),
            )
        })
        .collect();
    assert_eq!(
        formula.evaluate(&sample, CadLimits::default()).unwrap(),
        expected,
        "at {point:?}: {formula:?}"
    );
}
fn asserted_proved(hypotheses: &[Polynomial], conclusion: &Polynomial, variables: &[&str]) {
    assert!(matches!(
        wu_prove_theorem(hypotheses, conclusion, &order(variables)).unwrap(),
        WuProofResult::Proved { .. }
    ));
}
#[test]
fn wu_certifies_perpendicular_bisector_and_altitude_concurrency() {
    let eq_distance = p(sub(
        pow(sub(v("x"), v("a")), 2),
        pow(add([v("x"), v("a")]), 2),
    ));
    let result = wu_prove_theorem(&[eq_distance], &p(v("x")), &order(&["a", "x"])).unwrap();
    let WuProofResult::Proved {
        non_degeneracy_conditions,
        ..
    } = result
    else {
        panic!("expected a perpendicular bisector proof")
    };
    assert_eq!(non_degeneracy_conditions, [p(v("a"))]);
    let from_c = p(sub(v("x"), v("c")));
    let from_b = p(add([
        mul([sub(v("x"), v("b")), v("c")]),
        mul([v("y"), v("d")]),
    ]));
    let from_a = p(add([
        mul([v("x"), sub(v("c"), v("b"))]),
        mul([v("y"), v("d")]),
    ]));
    asserted_proved(&[from_c, from_b], &from_a, &["b", "c", "d", "x", "y"]);
}

#[test]
fn wu_proves_pappus_for_two_parallel_lines() {
    let intersection = |a, b, x, y| p(sub(sub(v(x), v(a)), mul([sub(v(b), v(a)), v(y)])));
    let hypotheses = [
        intersection("a0", "b1", "x0", "y0"),
        intersection("a1", "b0", "x0", "y0"),
        intersection("a0", "b2", "x1", "y1"),
        intersection("a2", "b0", "x1", "y1"),
        intersection("a1", "b2", "x2", "y2"),
        intersection("a2", "b1", "x2", "y2"),
    ];
    let collinear = p(sub(
        mul([sub(v("x1"), v("x0")), sub(v("y2"), v("y0"))]),
        mul([sub(v("x2"), v("x0")), sub(v("y1"), v("y0"))]),
    ));
    asserted_proved(
        &hypotheses,
        &collinear,
        &[
            "a0", "a1", "a2", "b0", "b1", "b2", "y0", "x0", "y1", "x1", "y2", "x2",
        ],
    );
}

#[test]
fn wu_distinguishes_disproof_from_failure_to_pseudo_reduce() {
    let x = p(v("x"));
    let y = p(v("y"));
    let result = wu_prove_theorem(&[x], &y, &order(&["x", "y"])).unwrap();
    let WuProofResult::Disproved { counterexample } = result else {
        panic!("expected a certified real counterexample")
    };
    assert!(counterexample[0].1.is_zero());
    assert!(!counterexample[1].1.is_zero());
    let hypothesis = p(add([pow(v("x"), 2), pow(v("y"), 2)]));
    assert!(matches!(
        wu_prove_theorem(&[hypothesis], &y, &order(&["x", "y"])).unwrap(),
        WuProofResult::Undetermined
    ));
}

#[test]
fn cad_resultant_projection_captures_cross_curve_tangency_and_open_lens() {
    let parabola = add([v("y"), mul([int(-1), pow(v("x"), 2)])]);
    let tangent = add([v("y"), mul([int(-2), v("x")]), int(1)]);
    let tangency = exists(
        "x",
        exists(
            "y",
            RealFormula::And(vec![
                atom(parabola.clone(), RelationOp::Eq),
                atom(tangent, RelationOp::Eq),
            ]),
        ),
    );
    let decision = decide_real_sentence(&tangency, CadLimits::default()).unwrap();
    assert!(decision.is_true());

    let secant = add([mul([int(4), v("y")]), mul([int(-8), v("x")]), int(3)]);
    let lens = exists(
        "x",
        exists(
            "y",
            RealFormula::And(vec![
                atom(parabola, RelationOp::Gt),
                atom(secant, RelationOp::Lt),
            ]),
        ),
    );
    assert!(
        decide_real_sentence(&lens, CadLimits::default())
            .unwrap()
            .is_true()
    );
}

#[test]
fn cad_projection_counts_on_three_variable_examples() {
    let x = v("x");
    let y = v("y");
    let z = v("z");
    let cases = [
        (
            sub(pow(x.clone(), 2), mul([pow(y.clone(), 2), z.clone()])),
            [1, 1, 1],
            [3, 9, 23],
            1,
        ),
        (
            sub(
                mul([z.clone(), add([pow(x.clone(), 2), pow(y.clone(), 2)])]),
                pow(x.clone(), 3),
            ),
            [1, 1, 1],
            [3, 5, 15],
            1,
        ),
        (
            add([
                pow(x.clone(), 2),
                pow(y.clone(), 2),
                pow(z.clone(), 2),
                int(-1),
            ]),
            [1, 1, 1],
            [5, 13, 25],
            0,
        ),
        (
            add([
                pow(y.clone(), 2),
                pow(sub(z.clone(), x.clone()), 2),
                int(-1),
            ]),
            [2, 2, 1],
            [7, 47, 151],
            0,
        ),
        (
            add([
                pow(z.clone(), 2),
                mul([y.clone(), z.clone()]),
                pow(x.clone(), 2),
                int(1),
            ]),
            [1, 1, 1],
            [1, 5, 17],
            0,
        ),
        (
            add([pow(z.clone(), 3), mul([y, z]), x]),
            [1, 1, 1],
            [3, 9, 43],
            0,
        ),
    ];
    for (expression, expected_basis, expected_cells, expected_nullifications) in cases {
        let polynomial = p(expression);
        let variables = order(&["x", "y", "z"]);
        let limits = CadLimits::default();
        let (tree, stats) = super::cad::cylindrical_algebraic_decomposition_with_stats(
            &[polynomial],
            &variables,
            limits,
        )
        .unwrap();
        let counts: Vec<_> = (1..=3).map(|d| tree.cells_at(d).count()).collect();
        assert_eq!(stats.polynomials_per_level, expected_basis);
        assert_eq!(counts, expected_cells);
        assert_eq!(stats.cells, expected_cells.into_iter().sum::<usize>());
        assert_eq!(stats.nullifications, expected_nullifications);
    }
}

#[test]
fn cad_lazard_valuation_uses_the_selected_dependent_algebraic_sections() {
    let x = v("x");
    let y = v("y");
    let z = v("z");
    let base = sub(pow(x.clone(), 2), int(2));
    let diagonal = sub(y, x);
    let fiber = add([mul([diagonal.clone(), sub(z, int(1))]), base.clone()]);
    let inputs = [p(base), p(diagonal), p(fiber)];
    let (tree, stats) = super::cad::cylindrical_algebraic_decomposition_with_stats(
        &inputs,
        &order(&["x", "y", "z"]),
        CadLimits::default(),
    )
    .unwrap();
    assert_eq!(stats.nullifications, 2);
    for lower in tree
        .cells_at(2)
        .filter(|c| c.sign_table()[..2] == [Some(Ordering::Equal); 2])
    {
        assert_eq!(lower.children().len(), 3);
        let [_, section, _] = lower.children() else {
            unreachable!()
        };
        let one = RealAlgebraic::from_rational(q(1)).unwrap();
        assert!(section.sample()[2].1.equals(&one).unwrap());
        assert!(
            lower
                .children()
                .iter()
                .all(|c| c.sign_table()[2] == Some(Ordering::Equal))
        );
    }
}

#[test]
fn cad_description_signs_separate_a_nullified_stack() {
    let input = p(sub(pow(v("x"), 2), mul([pow(v("y"), 2), v("z")])));
    let tree = super::cad::decompose(
        &[input],
        &order(&["x", "y", "z"]),
        3,
        &mut super::limits::Work::new(CadLimits::default()),
    )
    .unwrap();
    let origin = tree
        .cells_at(2)
        .find(|c| c.sample().iter().all(|(_, v)| v.is_zero()))
        .unwrap();
    let z = p(v("z"));
    let signature: Vec<_> = origin
        .children()
        .iter()
        .map(|cell| {
            assert_eq!(cell.sign_table(), [Some(Ordering::Equal)]);
            tree.signature(cell)
                .find(|(poly, _)| **poly == z)
                .unwrap()
                .1
        })
        .collect();
    assert_eq!(
        signature,
        [Ordering::Less, Ordering::Equal, Ordering::Greater]
    );
}

#[test]
fn cad_lazard_basis_preserves_contents_and_shared_factors() {
    let x = v("x");
    let y = v("y");
    let common = sub(y.clone(), x.clone());
    let below = add([y.clone(), int(1)]);
    let above = sub(y, int(1));
    let inputs = [
        p(mul([pow(common.clone(), 2), pow(below, 3)])),
        p(mul([common.clone(), above])),
        p(mul([pow(x, 2), common])),
    ];
    let (tree, stats) = super::cad::cylindrical_algebraic_decomposition_with_stats(
        &inputs,
        &order(&["x", "y"]),
        CadLimits::default(),
    )
    .unwrap();
    assert_eq!(stats.polynomials_per_level, [3, 3]);
    let lower = tree
        .cells_at(1)
        .find(|c| c.sample()[0].1.is_zero())
        .unwrap();
    assert_eq!(
        lower
            .children()
            .iter()
            .map(|c| c.sign_table().to_vec())
            .collect::<Vec<_>>(),
        [
            vec![
                Some(Ordering::Less),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Equal),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Equal),
                Some(Ordering::Equal),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Less),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Equal),
                Some(Ordering::Equal)
            ],
            vec![
                Some(Ordering::Greater),
                Some(Ordering::Greater),
                Some(Ordering::Equal)
            ],
        ]
    );
}

#[test]
fn cad_parallel_projection_keeps_exact_output_order() {
    let inputs: Vec<_> = (0..5)
        .map(|slope| p(sub(v("y"), mul([int(slope), v("x")]))))
        .collect();
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let result = super::cad::cylindrical_algebraic_decomposition_with_stats(
                &inputs,
                &order(&["x", "y"]),
                CadLimits::default(),
            )
            .unwrap();
            format!("{result:?}")
        })
    };
    assert_eq!(run(1), run(4));
}
