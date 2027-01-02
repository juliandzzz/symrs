use std::cmp::Ordering;

use num_rational::BigRational;

use crate::math::solving::linear_program::{LinearProgramError, LinearProgramResource};
use crate::math::solving::real_algebraic::{RealAlgebraic, real_roots};
use crate::{Expr, Polynomial, PolynomialError, Symbol};

use super::cad::{CadCellKind, cylindrical_algebraic_decomposition};
use super::formula::{Quantifier, RealFormula, RelationOp};
use super::limits::{CadLimits, GeometryError, GeometryResource};
use super::qe::{decide_real_sentence, eliminate_quantifiers};
use super::sos::{SosCertificate, SosDecomposition, decompose_sos, verify_sos_certificate};
use super::sturm_habicht::{
    SturmEndpoint, count_real_roots, count_real_roots_in_open_interval, sturm_habicht_sequence,
    tarski_query,
};
use super::wu::{
    WuProofResult, characteristic_set, pseudo_rem, wu_prove_theorem, wu_prove_theorem_with_limits,
};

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
fn polynomial_interval_includes_zero_but_cancellation_is_not_total() {
    let z = v("z");
    let legendre = add([
        int(1),
        mul([int(6), z.clone()]),
        mul([int(6), pow(z.clone(), 2)]),
    ]);
    let interval = RealFormula::expr_ge(&z, &Expr::rational(-1, 16).unwrap()).unwrap()
        & RealFormula::expr_le(&z, &int(0)).unwrap();
    let positive = RealFormula::expr_ge(&legendre, &int(0)).unwrap();
    let claim = RealFormula::Implies(Box::new(interval.clone()), Box::new(positive));
    assert!(forall("z", claim).decide().unwrap().is_true());
    let strict = RealFormula::expr_lt(&z, &int(0)).unwrap();
    let punctured = RealFormula::Implies(Box::new(interval), Box::new(strict));
    assert!(forall("z", punctured).decide().unwrap().is_false());

    let quotient = mul([z.clone(), Expr::pow(z, -1).unwrap()]);
    let partial = add([legendre, quotient]);
    assert!(matches!(
        RealFormula::expr_ge(&partial, &int(0)),
        Err(GeometryError::Polynomial(PolynomialError::DomainRestricted))
    ));
}

#[test]
fn cad_nested_limits_distinguish_degree_bits_and_sparse_terms() {
    let large = Expr::integer(num_bigint::BigInt::from(1) << 16_384usize);
    let polynomial = p(add([pow(v("x"), 129), large]));
    let limits = CadLimits::default();
    let validate = |limits| super::limits::Work::new(limits).validate_polynomial(&polynomial);
    validate(limits).unwrap();
    let mut algebraic = limits.real_algebraic_limits();
    algebraic.max_degree = 128;
    assert!(matches!(
        validate(limits.with_real_algebraic_limits(algebraic)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Degree,
            limit: 128
        })
    ));
    let mut algebraic = limits.real_algebraic_limits();
    algebraic.max_coefficient_bits = 16_384;
    assert!(matches!(
        validate(limits.with_real_algebraic_limits(algebraic)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::CoefficientBits,
            limit: 16_384
        })
    ));
    let mut elimination = limits.elimination_limits();
    elimination.max_intermediate_terms = 1;
    assert!(matches!(
        validate(limits.with_elimination_limits(elimination)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Terms,
            limit: 1
        })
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
fn habicht_restores_rational_content_and_charges_intermediate_work() {
    let x = Symbol::new("x");
    let limits = CadLimits::default();
    let scale = BigRational::new((-3).into(), 5.into());
    let cubic = p(sub(pow(v("x"), 3), v("x")));
    let scaled = super::polynomials::scale(&cubic, &scale);
    let sequence = sturm_habicht_sequence(&scaled, &x, limits).unwrap();
    for (j, member, exponent) in [
        (0, p(int(4)), 5),
        (1, p(mul([int(6), v("x")])), 3),
        (2, p(sub(mul([int(3), pow(v("x"), 2)]), int(1))), 1),
        (3, cubic, 1),
    ] {
        assert_eq!(
            sequence.member(j),
            Some(&super::polynomials::scale(&member, &scale.pow(exponent)))
        );
    }
    assert_eq!(count_real_roots(&scaled, &x, limits).unwrap(), 3);
    assert_eq!(tarski_query(&scaled, &p(int(-2)), &x, limits).unwrap(), -3);
    assert_eq!(
        count_real_roots(&Polynomial::zero(), &x, limits),
        Err(GeometryError::ZeroPolynomial)
    );
    assert_eq!(
        tarski_query(&Polynomial::zero(), &scaled, &x, limits),
        Err(GeometryError::ZeroPolynomial)
    );
    assert!(matches!(
        sturm_habicht_sequence(&Polynomial::zero(), &x, limits),
        Err(GeometryError::ZeroPolynomial)
    ));
    assert!(matches!(
        count_real_roots(&scaled, &x, limits.with_max_steps(0)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Steps,
            limit: 0
        })
    ));
    let bounded = limits
        .with_real_algebraic_limits(limits.real_algebraic_limits().with_max_coefficient_bits(3));
    assert_eq!(count_real_roots(&scaled, &x, bounded).unwrap(), 3);
    // All coefficients and the derivative fit in three bits. The first
    // pseudo-division pivot multiplies the constant by three, giving 21.
    let quadratic = p(add([
        mul([int(3), pow(v("x"), 2)]),
        mul([int(2), v("x")]),
        int(7),
    ]));
    assert_eq!(count_real_roots(&quadratic, &x, limits).unwrap(), 0);
    assert!(matches!(
        count_real_roots(&quadratic, &x, bounded),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::CoefficientBits,
            limit: 3
        })
    ));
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
fn cad_honors_the_sylvester_bound_on_degree_seventeen_discriminants() {
    use symrs_algebra::elimination::{EliminationError, EliminationResource};

    let input = [p(sub(pow(v("y"), 17), v("x")))];
    let variables = order(&["x", "y"]);
    let limits = CadLimits::default();
    assert!(matches!(
        cylindrical_algebraic_decomposition(
            &input,
            &variables,
            limits.with_max_sylvester_dimension(32)
        ),
        Err(GeometryError::Elimination(
            EliminationError::ResourceLimit {
                resource: EliminationResource::SylvesterDimension,
                limit: 32,
            }
        ))
    ));
    let tree = cylindrical_algebraic_decomposition(&input, &variables, limits).unwrap();
    assert_eq!(tree.cells_at(1).count(), 3);
    assert_eq!(tree.cells_at(2).count(), 9);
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
fn guarded_quadratic_dual_tails_need_no_cad_cells() {
    let limits = CadLimits::default().with_max_cells(0);
    let w = "((5*D+8)*(1-r)+u-4*(2*D+10+q)*r)";
    let tail = format!("(7*D+22)*{w}^2 + 32*(D+3)*q*(q+2*D+10)*r^2");
    let corrected = format!("2*(D+5)*({tail}) + q*(2*q+11*D+42)*r^2*u^2");
    for (source, parameters) in [
        (
            "252*(9+u)^2 - 504*(9+u)*(37+2*q)*r + (252*(81-u^2) + (u^2+1288)*(12+(20+q)*(12+q)))*r^2",
            &["q"][..],
        ),
        (tail.as_str(), &["D", "q"]),
        (corrected.as_str(), &["D", "q"]),
    ] {
        let target = crate::parse_expr(source).unwrap();
        let mut bad = atom(target, RelationOp::Lt);
        for name in parameters {
            bad = bad & atom(v(name), RelationOp::Ge);
        }
        let sentence = parameters
            .iter()
            .fold(exists("u", exists("r", bad)), |body, name| {
                exists(name, body)
            });
        assert!(sentence.decide_with_limits(limits).unwrap().is_false());
        assert!((!sentence).decide_with_limits(limits).unwrap().is_true());
    }
}

#[test]
fn quadratic_orthant_rule_does_not_infer_missing_signs_or_drop_remainders() {
    for (source, guard) in [
        ("(r+1)^2 + q*r^2", RelationOp::Le),
        ("(r+1)^2 - q*r^2", RelationOp::Ge),
        ("r^2+2*q*r+q^2-1", RelationOp::Ge),
        ("r^2-1", RelationOp::Ge),
    ] {
        let negative = atom(crate::parse_expr(source).unwrap(), RelationOp::Lt);
        let sentence = exists("q", exists("r", negative & atom(v("q"), guard)));
        assert!(sentence.decide().unwrap().is_true(), "{source}");
    }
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

fn guarded_sentence(c: Expr) -> RealFormula {
    let polynomial = add([
        Expr::rational(21, 16).unwrap(),
        mul([int(-1), c, v("x")]),
        mul([int(3), pow(v("x"), 2)]),
        mul([Expr::rational(3, 2).unwrap(), v("x"), v("y")]),
    ]);
    let outside = atom(sub(v("x"), int(1)), RelationOp::Gt) | atom(v("x"), RelationOp::Lt);
    forall(
        "y",
        atom(sub(v("y"), int(20)), RelationOp::Lt)
            | forall("x", outside | atom(polynomial, RelationOp::Ge)),
    )
}

#[test]
fn independent_guarded_sentences_scale_with_the_number_of_branches() {
    let limits = CadLimits::unbounded().with_max_steps(10_000);
    let first = guarded_sentence(int(3));
    let second = guarded_sentence(Expr::rational(15, 2).unwrap());
    for formula in [&first, &second] {
        assert!(formula.decide_with_limits(limits).unwrap().is_true());
    }
    let both = first & second;
    assert!(both.decide_with_limits(limits).unwrap().is_true());
    for pairs in [4, 16] {
        let repeated = RealFormula::and_all(std::iter::repeat_n(both.clone(), pairs));
        let limits = limits.with_max_steps(pairs * 10_000);
        let decision = repeated.decide_with_limits(limits).unwrap();
        assert!(decision.is_true());
        assert!(decision.evidence().is_none());
    }
}

fn assert_decisive_path(sentence: &RealFormula, truth: bool, limits: CadLimits) {
    let decision = sentence.decide_with_limits(limits).unwrap();
    assert_eq!(decision.is_true(), truth);
    let sample = decision.evidence().unwrap();
    for (_, value) in sample {
        value
            .verify_certificate_with_limits(limits.real_algebraic_limits())
            .unwrap();
    }
    let (prefix, matrix) = sentence.prenex_normal_form(limits).unwrap();
    assert!(
        sample
            .iter()
            .map(|(name, _)| name)
            .eq(prefix.iter().map(Quantifier::variable))
    );
    assert_eq!(matrix.evaluate(sample, limits).unwrap(), truth);
}

#[test]
fn independent_negations_and_implications_preserve_decisive_paths() {
    let limits = CadLimits::unbounded().with_max_steps(10_000);
    let yes = guarded_sentence(int(3));
    let no = guarded_sentence(int(40));
    let conjunction = yes.clone() & no.clone();
    assert_decisive_path(&conjunction, false, limits);
    assert_decisive_path(&!conjunction, true, limits);
    let implies = |a, b| RealFormula::Implies(Box::new(a), Box::new(b));
    let iff = |a: RealFormula, b: RealFormula| implies(a.clone(), b.clone()) & implies(b, a);
    assert_decisive_path(
        &iff(
            yes.clone(),
            guarded_sentence(Expr::rational(15, 2).unwrap()),
        ),
        true,
        limits,
    );
    assert!(iff(yes, no).decide_with_limits(limits).unwrap().is_false());
}

#[test]
fn independent_components_keep_shared_variables_in_scope() {
    let limits = CadLimits::unbounded().with_max_steps(10_000);
    let negative = atom(v("a"), RelationOp::Lt);
    let positive = atom(v("a"), RelationOp::Gt);
    let contradiction = exists("a", negative.clone() & positive.clone());
    assert!(contradiction.decide().unwrap().is_false());
    let nested = exists(
        "a",
        negative.clone() & (positive.clone() | !guarded_sentence(int(3))),
    );
    assert!(nested.decide_with_limits(limits).unwrap().is_false());
    let connected = exists(
        "a",
        exists(
            "b",
            RealFormula::and_all([
                negative,
                guarded_sentence(int(3)),
                atom(v("b"), RelationOp::Gt),
                atom(sub(v("a"), v("b")), RelationOp::Eq),
            ]),
        ),
    );
    assert!(connected.decide_with_limits(limits).unwrap().is_false());
    let tautology = forall("a", !positive.clone() | positive.clone());
    assert!(tautology.decide().unwrap().is_true());
    let open = guarded_sentence(int(3)) | positive;
    assert_eq!(open.decide().unwrap_err(), GeometryError::OpenFormula);
}

#[test]
fn independent_interleaved_quantifiers_keep_alternating_paths() {
    let pair = atom(sub(v("u"), v("s")), RelationOp::Eq)
        & atom(sub(pow(v("s"), 2), int(2)), RelationOp::Eq);
    let offset = atom(sub(sub(v("w"), v("v")), int(1)), RelationOp::Eq);
    let sentence = exists("u", forall("v", exists("s", exists("w", pair & offset))));
    let limits = CadLimits::unbounded().with_max_cells(64);
    assert_decisive_path(&sentence, true, limits);
    assert_decisive_path(&!sentence, false, limits);
}

#[test]
fn independent_branches_short_circuit_but_share_all_limits() {
    let root = exists("x", atom(sub(pow(v("x"), 3), int(2)), RelationOp::Eq));
    let limits = CadLimits::unbounded().with_max_cells(3);
    let either = root.clone() | root.clone();
    assert_decisive_path(&either, true, limits);
    assert_decisive_path(&!either, false, limits);
    let both = root.clone() & root.clone();
    assert_eq!(
        both.decide_with_limits(limits).unwrap_err(),
        GeometryError::ResourceLimit {
            resource: GeometryResource::Cells,
            limit: 3,
        }
    );
    assert_decisive_path(&both, true, limits.with_max_cells(6));
    assert_eq!(
        both.decide_with_limits(limits.with_max_variables(1))
            .unwrap_err(),
        GeometryError::ResourceLimit {
            resource: GeometryResource::Variables,
            limit: 1,
        }
    );
    let steps = CadLimits::unbounded().with_max_steps(640);
    assert!(root.decide_with_limits(steps).unwrap().is_true());
    let many = RealFormula::and_all(std::iter::repeat_n(root, 64));
    assert_eq!(
        many.decide_with_limits(steps).unwrap_err(),
        GeometryError::ResourceLimit {
            resource: GeometryResource::Steps,
            limit: 640,
        }
    );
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
    let scaled = SosCertificate::from_gram(
        x.clone(),
        basis.clone(),
        vec![vec![q(4), q(2)], vec![q(2), q(1)]],
        limits,
    )
    .unwrap();
    assert_eq!(
        scaled.weighted_squares(limits).unwrap().unwrap(),
        [(
            q(4),
            p(add([int(1), mul([Expr::rational(1, 2).unwrap(), v("x")])]))
        )]
    );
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
        let SosDecomposition::Certified(certificate) = decompose_sos(&polynomial, limits).unwrap()
        else {
            panic!("expected an SOS certificate for {}", polynomial.to_expr())
        };
        assert!(verify_sos_certificate(&polynomial, &certificate, limits).unwrap());
    }
    assert_eq!(
        decompose_sos(&p(sub(pow(v("x"), 2), int(2))), limits).unwrap(),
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
        decompose_sos(&nondominant, limits.with_sos_search(0, 0)).unwrap(),
        SosDecomposition::Undetermined
    );
    let SosDecomposition::Certified(certificate) = decompose_sos(&nondominant, limits).unwrap()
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
    // Exhausting the simplex budget must not fall through to the rational grid.
    assert!(matches!(
        decompose_sos(&polynomial, CadLimits::default().with_sos_search(1, 2)),
        Err(GeometryError::LinearProgram(
            LinearProgramError::ResourceLimit {
                resource: LinearProgramResource::Pivots,
                limit: 1,
            }
        ))
    ));
    // The rational-grid height is zero; only the algebraic search can find it.
    let limits = CadLimits::default().with_sos_search(4096, 0);
    let SosDecomposition::Certified(certificate) = decompose_sos(&polynomial, limits).unwrap()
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
        decompose_sos(&motzkin, CadLimits::default()).unwrap(),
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
fn wu_certifies_a_large_product_without_enumerating_all_sign_cells() {
    let variables: Vec<_> = (0..9).map(|i| Symbol::new(format!("x{i}"))).collect();
    let product = p(mul(variables.iter().map(Expr::from)));
    let WuProofResult::Disproved { counterexample } =
        wu_prove_theorem(&[], &product, &variables).unwrap()
    else {
        panic!("a product of variables is not identically zero");
    };
    assert!(
        counterexample
            .iter()
            .map(|(variable, _)| variable)
            .eq(&variables)
    );
    assert!(
        RealFormula::atom(product, RelationOp::Ne)
            .evaluate(&counterexample, CadLimits::default())
            .unwrap()
    );
}

#[test]
fn a_checked_universal_counterexample_respects_the_prefix_limit() {
    let equation = atom(mul([v("x"), v("y")]), RelationOp::Eq);
    let sentence = forall("x", forall("y", equation.clone()));
    let limits = CadLimits::default().with_max_cells(0);
    let decision = sentence.decide_with_limits(limits).unwrap();
    assert!(decision.is_false());
    assert!(
        !equation
            .evaluate(decision.evidence().unwrap(), limits)
            .unwrap()
    );
    assert!(matches!(
        sentence.decide_with_limits(limits.with_max_variables(1)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Variables,
            limit: 1
        })
    ));
}

#[test]
fn evidence_limits_propagate_after_successful_virtual_substitution() {
    let limits = CadLimits::default().with_max_cells(0);
    // Vanishes at both (0, 0) and (1, 1) so quick probes miss and CAD evidence runs.
    let polynomial = p(mul([sub(v("x"), v("y")), add([v("x"), v("y"), int(-1)])]));
    let nonzero = RealFormula::atom(polynomial.clone(), RelationOp::Ne);
    let sentences = [
        exists("x", exists("y", nonzero.clone())),
        forall("x", forall("y", !nonzero)),
    ];
    let exhausted = GeometryError::ResourceLimit {
        resource: GeometryResource::Cells,
        limit: 0,
    };
    for sentence in sentences {
        assert_eq!(sentence.decide_with_limits(limits).unwrap_err(), exhausted);
    }
    assert_eq!(
        wu_prove_theorem_with_limits(&[], &polynomial, &order(&["x", "y"]), limits).unwrap_err(),
        exhausted
    );
}

#[test]
fn constant_wu_disproof_has_an_empty_sample() {
    assert!(matches!(
        wu_prove_theorem(&[], &Polynomial::one(), &[]).unwrap(),
        WuProofResult::Disproved { counterexample } if counterexample.is_empty()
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
fn cached_fiber_signs_match_independent_evaluation_at_drop_and_tangency() {
    let inputs =
        ["-2*(y^2-x)", "x*y+1", "1-y", "y-1", "y^3-y"].map(|s| p(crate::parse_expr(s).unwrap()));
    let limits = CadLimits::default();
    assert_eq!(limits, CadLimits::unbounded());
    let tree = cylindrical_algebraic_decomposition(&inputs, &order(&["x", "y"]), limits).unwrap();
    let mut work = super::limits::Work::new(limits);
    for cell in tree.cells_at(2) {
        for (f, sign) in inputs.iter().zip(cell.sign_table()) {
            assert_eq!(
                *sign,
                Some(super::algebraic::sign_at(f, cell.sample(), &mut work).unwrap())
            );
        }
    }
}

#[test]
fn cad_reversed_four_moment_minors() {
    let minors = [
        "a",
        "1-a",
        "b",
        "b-a^2",
        "a-b",
        "c",
        "a*c-b^2",
        "b-c",
        "(1-a)*(b-c)-(a-b)^2",
    ]
    .map(|source| p(crate::parse_expr(source).unwrap()));
    let tree = cylindrical_algebraic_decomposition(
        &minors,
        &order(&["c", "b", "a"]),
        CadLimits::default().with_max_steps(300_000),
    )
    .unwrap();
    let counts = [1, 2, 3].map(|level| tree.cells_at(level).count());
    assert_eq!(counts, [21, 297, 3783]);
    assert!(
        tree.cells_at(3)
            .all(|cell| cell.sign_table().iter().all(Option::is_some))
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

#[test]
fn cad_lifts_more_than_twelve_axes_and_honors_explicit_limits() {
    let axes = (0..16)
        .map(|i| Symbol::new(format!("x{i}")))
        .collect::<Vec<_>>();
    const UNBOUNDED: CadLimits = CadLimits::unbounded();
    for limits in [CadLimits::default(), UNBOUNDED] {
        let tree = cylindrical_algebraic_decomposition(&[], &axes, limits).unwrap();
        assert_eq!(
            tree.cells_at(axes.len()).next().unwrap().dimension(),
            axes.len()
        );
    }
    assert!(matches!(
        cylindrical_algebraic_decomposition(&[], &axes, UNBOUNDED.with_max_variables(12)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Variables,
            limit: 12
        })
    ));
    assert!(matches!(
        cylindrical_algebraic_decomposition(&[], &axes, UNBOUNDED.with_max_cells(12)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Cells,
            limit: 12
        })
    ));
}

#[test]
fn cancelled_cad_qe_and_sos_never_produce_a_partial_answer() {
    let input = p(pow(v("x"), 2));
    let axis = order(&["x"]);
    let sentence = exists("x", RealFormula::eq_zero(input.clone()));
    let limits = CadLimits::unbounded();
    let token = crate::CancellationToken::new();
    token.cancel();
    crate::with_cancellation(&token, || {
        assert!(matches!(
            cylindrical_algebraic_decomposition(std::slice::from_ref(&input), &axis, limits),
            Err(GeometryError::Cancelled(_))
        ));
        assert!(matches!(
            sentence.decide_with_limits(limits),
            Err(GeometryError::Cancelled(_))
        ));
        assert!(matches!(
            decompose_sos(&input, limits),
            Err(GeometryError::Cancelled(_))
        ));
    });
}

#[test]
fn long_quantifier_prefix_is_not_a_recursive_boolean_matrix() {
    let mut formula = RealFormula::True;
    for i in 0..300 {
        formula = RealFormula::exists(Symbol::new(format!("x{i}")), formula);
    }
    let (prefix, body) = formula.prenex_normal_form(CadLimits::unbounded()).unwrap();
    assert_eq!(prefix.len(), 300);
    assert_eq!(body, RealFormula::True);
    assert!(matches!(
        formula.prenex_normal_form(CadLimits::unbounded().with_max_steps(300)),
        Err(GeometryError::ResourceLimit {
            resource: GeometryResource::Steps,
            limit: 300
        })
    ));
}
