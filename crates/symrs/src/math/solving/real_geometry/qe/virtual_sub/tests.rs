use std::cmp::Ordering;

use crate::math::solving::real_algebraic::{RealAlgebraic, RealAlgebraicLimits, real_roots};
use crate::math::solving::real_geometry::CadLimits;
use crate::math::solving::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp::*};
use crate::{Expr, Polynomial, Symbol};
use num_rational::BigRational;
use symrs_algebra::multivariate_factorization::MultivariateFactorizationLimits;

use super::{VsError, VsLimits, VsResource, eliminate_exists, find_univariate_witness};

#[test]
fn substitution_honors_explicit_depth_and_cancellation() {
    let x = Symbol::new("x");
    let matrix = (0..256).fold(atom(Expr::symbol("x"), Eq), |f, _| {
        RealFormula::Not(Box::new(f))
    });
    const LIMITS: VsLimits = VsLimits::unbounded();
    assert!(matches!(
        eliminate_exists(&matrix, &x, LIMITS.with_max_formula_depth(64)),
        Err(VsError::ResourceLimit {
            resource: VsResource::FormulaDepth,
            limit: 64
        })
    ));
    for limits in [VsLimits::default(), LIMITS] {
        assert_eq!(
            eliminate_exists(&matrix, &x, limits).unwrap(),
            RealFormula::True
        );
    }
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            eliminate_exists(&matrix, &x, LIMITS),
            Err(VsError::Cancelled(_))
        ));
        assert!(matches!(
            find_univariate_witness(&[], &x, LIMITS),
            Err(VsError::Cancelled(_))
        ));
    });
}

#[test]
fn eliminates_linear_fibers_with_large_parameter_polynomials() {
    let x = Symbol::new("x");
    let y = Expr::symbol("y");
    let offset = Expr::add((1..=300).map(|i| pow(&y, i)));
    let matrix = atom(Expr::symbol("x") + offset, Eq);
    let limits = VsLimits::default();
    assert!(matches!(
        eliminate_exists(&matrix, &x, limits.with_max_terms(256)),
        Err(VsError::ResourceLimit {
            resource: VsResource::Terms,
            ..
        })
    ));
    assert_eq!(
        eliminate_exists(&matrix, &x, limits).unwrap(),
        RealFormula::True
    );
}

#[test]
fn symbolic_linear_degree_drop_and_nullification() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let b = Expr::symbol("b");
    let matrix = atom(&a * &x + b, Eq) & atom(x, Gt);
    let output = eliminate_exists(&matrix, &Symbol::new("x"), VsLimits::default()).unwrap();
    assert!(!output.free_variables().contains(&Symbol::new("x")));
    for a in -2..=2 {
        for b in -2..=2 {
            assert_eq!(
                evaluate(&output, [("a", a), ("b", b)]),
                (a == 0 && b == 0) || a * b < 0,
                "a={a}, b={b}"
            );
        }
    }
}

#[test]
fn symbolic_quadratic_matches_exact_root_oracle() {
    let x = Expr::symbol("x");
    let x2 = pow(&x, 2);
    let quadratic = atom(
        Expr::symbol("a") * &x2 + Expr::symbol("b") * &x + Expr::symbol("c"),
        Eq,
    );
    let bound = atom(x - Expr::symbol("s"), Gt);
    let variable = Symbol::new("x");
    let output = eliminate_exists(&(quadratic & bound), &variable, VsLimits::default()).unwrap();
    assert!(!output.free_variables().contains(&variable));
    for a in [-2, 0, 1] {
        for b in [-3, 0, 4] {
            for c in [-4, 0, 1] {
                let p = polynomial(
                    Expr::from(a) * &x2 + Expr::from(b) * Expr::symbol("x") + Expr::from(c),
                );
                let roots = if p.is_zero() {
                    Vec::new()
                } else {
                    real_roots(&p).unwrap()
                };
                for s in [-2, 0, 1] {
                    let expected = p.is_zero()
                        || roots.iter().any(|root| {
                            root.compare_rational_with_limits(
                                &integer(s),
                                RealAlgebraicLimits::default(),
                            )
                            .unwrap()
                            .is_gt()
                        });
                    assert_eq!(
                        evaluate(&output, [("a", a), ("b", b), ("c", c), ("s", s)]),
                        expected,
                        "a={a}, b={b}, c={c}, s={s}"
                    );
                }
            }
        }
    }
}

#[test]
fn symbolic_cubic_splits_without_dropping_the_original_sign() {
    let x = Expr::symbol("x");
    let y = Expr::symbol("y");
    let cubic = atom(&x * (pow(&x, 2) - y), Eq);
    let matrix = cubic & atom(x.clone(), Gt) & atom(x - Expr::from(2), Lt);
    let output = eliminate_exists(&matrix, &Symbol::new("x"), VsLimits::default()).unwrap();
    assert!(!output.free_variables().contains(&Symbol::new("x")));
    for y in -2..=6 {
        assert_eq!(
            evaluate(&output, [("y", y)]),
            (0..4).contains(&y) && y != 0,
            "y={y}"
        );
    }
}

#[test]
fn positive_cubic_on_an_open_sector_preserves_factor_multiplicity() {
    let x = Expr::symbol("x");
    let a = Expr::symbol("a");
    let p = (&x - &a) * pow(&x, 2);
    let matrix = atom(p, Gt) & atom(x.clone(), Lt) & atom(x + Expr::from(1), Gt);
    let output = eliminate_exists(&matrix, &Symbol::new("x"), VsLimits::default()).unwrap();
    for a in -3..=3 {
        assert_eq!(evaluate(&output, [("a", a)]), a < 0, "a={a}");
    }
}

#[test]
fn symbolic_boolean_matrix_uses_sector_and_section_semantics() {
    let x = Expr::symbol("x");
    let p = Expr::symbol("p");
    let r = pow(&x, 2) - p;
    let restrict = !atom(x, Le);
    // On x>0, the right side is (x^2-p > 0) and (1-x >= 0).
    let matrix = restrict
        & RealFormula::Implies(
            Box::new(!atom(r.clone(), Eq)),
            Box::new(atom(r, Gt) & atom(Expr::from(1) - Expr::symbol("x"), Ge)),
        );
    let result = eliminate_exists(&matrix, &Symbol::new("x"), VsLimits::default()).unwrap();
    // Every p>=1 has a positive section; every p<1 has the witness x=1.
    for p in -3..=4 {
        assert!(evaluate(&result, [("p", p)]), "p={p}");
    }
}

#[test]
fn symbolic_branches_preserve_all_comparisons_against_an_irrational_root() {
    let x = Expr::symbol("x");
    let root_poly = polynomial(Expr::from(2) - pow(&x, 2));
    let root = real_roots(&root_poly).unwrap().pop().unwrap();
    let variable = Symbol::new("x");
    let section = RealFormula::atom(root_poly, Eq) & atom(x.clone(), Gt);
    for relation in [Eq, Ne, Lt, Le, Gt, Ge] {
        let other = Expr::symbol("u") * &x + Expr::symbol("v");
        let predicate = atom(other, relation);
        let result = eliminate_exists(
            &(section.clone() & predicate.clone()),
            &variable,
            VsLimits::default(),
        )
        .unwrap();
        for u in -2..=2 {
            for v in -3..=3 {
                let expected = predicate
                    .evaluate(
                        &[
                            (variable.clone(), root.clone()),
                            (Symbol::new("u"), real(u)),
                            (Symbol::new("v"), real(v)),
                        ],
                        CadLimits::default(),
                    )
                    .unwrap();
                assert_eq!(
                    evaluate(&result, [("u", u), ("v", v)]),
                    expected,
                    "relation={relation:?}, u={u}, v={v}"
                );
            }
        }
    }
}

#[test]
fn radical_equality_checks_sign_before_squaring() {
    let x = Expr::symbol("x");
    let matrix = atom(pow(&x, 2) - Expr::from(4), Eq)
        & atom(x.clone(), Gt)
        & atom(x + Expr::symbol("s"), Eq);
    let output = eliminate_exists(&matrix, &Symbol::new("x"), VsLimits::default()).unwrap();
    assert!(evaluate(&output, [("s", -2)]));
    assert!(!evaluate(&output, [("s", 2)]));
}

#[test]
fn bounded_open_sector_materialization_is_not_an_unsat_proof() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let constraints = [
        constraint(x.clone(), Gt),
        constraint(Expr::from(100) * x - Expr::from(1), Lt),
    ];
    let limits = VsLimits::default().with_algebraic_limits(RealAlgebraicLimits {
        max_refinements: 0,
        ..RealAlgebraicLimits::default()
    });
    assert!(matches!(
        find_univariate_witness(&constraints, &variable, limits),
        Err(VsError::ResourceLimit {
            resource: VsResource::WitnessRefinements,
            limit: 0
        })
    ));
    let formula = RealFormula::and_all(constraints.into_iter().map(RealFormula::Atom));
    assert_eq!(
        eliminate_exists(&formula, &variable, limits).unwrap(),
        RealFormula::True
    );
}

#[test]
fn exact_witnesses_for_irrational_sections_and_both_kinds_of_open_sectors() {
    let x = Expr::symbol("x");
    let x2 = pow(&x, 2);
    let variable = Symbol::new("x");
    let section = [
        constraint(Expr::from(2) - &x2, Eq),
        constraint(x.clone(), Gt),
    ];
    let witness = find_univariate_witness(&section, &variable, VsLimits::default())
        .unwrap()
        .unwrap();
    assert!(witness.exact_rational().is_none());
    assert_witness(&section, &variable, witness);

    let narrow = [
        constraint(&x2 - Expr::from(2), Gt),
        constraint(Expr::from(100) * &x2 - Expr::from(201), Lt),
        constraint(x.clone(), Gt),
    ];
    let witness = find_univariate_witness(&narrow, &variable, VsLimits::default())
        .unwrap()
        .unwrap();
    assert!(witness.exact_rational().is_some());
    assert_witness(&narrow, &variable, witness);

    let leftmost = [constraint(x + Expr::from(100), Lt)];
    let witness = find_univariate_witness(&leftmost, &variable, VsLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(
        witness
            .compare_rational_with_limits(&integer(-100), RealAlgebraicLimits::default())
            .unwrap(),
        Ordering::Less
    );
    assert_witness(&leftmost, &variable, witness);
}

#[test]
fn strict_even_multiplicity_and_cubic_disequality_are_not_misclassified() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let repeated = pow(&(&x - Expr::from(2)), 2);
    let cubic = &x * (pow(&x, 2) - Expr::from(2));
    for (constraints, sat) in [
        (
            vec![
                constraint(repeated.clone(), Gt),
                constraint(x.clone() - Expr::from(2), Ge),
            ],
            true,
        ),
        (vec![constraint(repeated, Lt)], false),
        (
            vec![constraint(cubic.clone(), Eq), constraint(x.clone(), Ne)],
            true,
        ),
        (
            vec![constraint(cubic.clone(), Eq), constraint(cubic, Ne)],
            false,
        ),
    ] {
        let result = find_univariate_witness(&constraints, &variable, VsLimits::default()).unwrap();
        assert_eq!(result.is_some(), sat);
        if let Some(witness) = result {
            assert_witness(&constraints, &variable, witness);
        }
    }
}

#[test]
fn guards_exclude_nonreal_and_vacuous_roots_from_witness_search() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let limits = VsLimits::default();
    for impossible in [pow(&x, 2) + Expr::from(1), Expr::from(1)] {
        let constraints = [constraint(impossible, Eq)];
        assert!(
            find_univariate_witness(&constraints, &variable, limits)
                .unwrap()
                .is_none()
        );
    }
    let constraints = [constraint(Expr::from(0), Eq)];
    let witness = find_univariate_witness(&constraints, &variable, limits)
        .unwrap()
        .unwrap();
    assert_witness(&constraints, &variable, witness);
}

#[test]
fn bounds_and_unsupported_cases_never_masquerade_as_unsat() {
    let x = Expr::symbol("x");
    let variable = Symbol::new("x");
    let limits = VsLimits::default();
    let cubic = [constraint(pow(&x, 3) - Expr::from(2), Eq)];
    assert!(matches!(
        find_univariate_witness(&cubic, &variable, limits),
        Err(VsError::IrreducibleCubic)
    ));
    let quartic = [constraint(pow(&x, 4) + Expr::from(1), Eq)];
    assert!(matches!(
        find_univariate_witness(&quartic, &variable, limits),
        Err(VsError::UnsupportedDegree { degree: 4 })
    ));
    let bivariate = [constraint(&x - Expr::symbol("y"), Eq)];
    assert!(matches!(
        find_univariate_witness(&bivariate, &variable, limits),
        Err(VsError::NotUnivariate)
    ));
    assert!(matches!(
        eliminate_exists(
            &RealFormula::exists("y", RealFormula::True),
            &variable,
            limits
        ),
        Err(VsError::QuantifiedInput)
    ));
    assert!(matches!(
        eliminate_exists(
            &RealFormula::Not(Box::new(RealFormula::True)),
            &variable,
            limits.with_max_formula_depth(0)
        ),
        Err(VsError::ResourceLimit {
            resource: VsResource::FormulaDepth,
            ..
        })
    ));
    assert!(matches!(
        find_univariate_witness(&[], &variable, limits.with_max_steps(0)),
        Err(VsError::ResourceLimit {
            resource: VsResource::Steps,
            ..
        })
    ));
    let fact = MultivariateFactorizationLimits {
        max_input_terms: 1,
        ..MultivariateFactorizationLimits::default()
    };
    assert!(matches!(
        find_univariate_witness(&cubic, &variable, limits.with_factorization_limits(fact)),
        Err(VsError::FactorizationLimit { .. })
    ));

    let no_isolation = RealAlgebraicLimits {
        max_root_intervals: 0,
        ..RealAlgebraicLimits::default()
    };
    let p = pow(&x, 2) - Expr::from(2);
    let equality = constraint(p.clone(), Eq);
    let impossible = [equality.clone(), constraint(p, Gt)];
    let limits = limits.with_algebraic_limits(no_isolation);
    assert!(
        find_univariate_witness(&impossible, &variable, limits)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        find_univariate_witness(&[equality], &variable, limits),
        Err(VsError::Algebraic(_))
    ));
}

fn assert_witness(constraints: &[PolyConstraint], variable: &Symbol, witness: RealAlgebraic) {
    let formula = RealFormula::and_all(constraints.iter().cloned().map(RealFormula::Atom));
    assert!(
        formula
            .evaluate(&[(variable.clone(), witness)], CadLimits::default())
            .unwrap()
    );
}

fn evaluate<const N: usize>(formula: &RealFormula, sample: [(&str, i32); N]) -> bool {
    formula
        .evaluate(
            &sample.map(|(name, value)| (Symbol::new(name), real(value))),
            CadLimits::default(),
        )
        .unwrap()
}

fn polynomial(expression: Expr) -> Polynomial {
    Polynomial::from_expr(&expression).unwrap()
}

fn constraint(
    expression: Expr,
    relation: crate::math::solving::real_geometry::formula::RelationOp,
) -> PolyConstraint {
    PolyConstraint::new(polynomial(expression), relation)
}

fn atom(
    expression: Expr,
    relation: crate::math::solving::real_geometry::formula::RelationOp,
) -> RealFormula {
    RealFormula::Atom(constraint(expression, relation))
}

fn pow(base: &Expr, degree: u32) -> Expr {
    Expr::pow(base.clone(), degree).unwrap()
}

fn integer(value: i32) -> BigRational {
    BigRational::from_integer(value.into())
}

fn real(value: i32) -> RealAlgebraic {
    RealAlgebraic::from_rational(integer(value)).unwrap()
}

#[test]
fn guarded_qe_and_sections_agree_for_both_denominator_signs() {
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let matrix = atom(Expr::symbol("a") * (pow(&x, 2) - Expr::from(2)), Eq)
        & atom(x.clone(), Gt)
        & atom(Expr::symbol("a"), Ne);
    let standalone = eliminate_exists(&matrix, &v, VsLimits::default()).unwrap();
    let projected = RealFormula::exists(v, matrix)
        .eliminate_quantifiers()
        .unwrap();
    for a in -2..=2 {
        assert_eq!(evaluate(&standalone, [("a", a)]), a != 0);
        assert_eq!(evaluate(&projected, [("a", a)]), a != 0);
    }
}

#[test]
fn guarded_qe_accepts_high_degree_side_conditions_without_cad() {
    let x = Expr::symbol("x");
    let matrix = atom(pow(&x, 2) - Expr::from(2), Eq)
        & atom(x.clone(), Gt)
        & atom(pow(&x, 5) - Expr::symbol("t"), Gt);
    let projected = RealFormula::exists("x", matrix)
        .eliminate_quantifiers_with_limits(CadLimits::unbounded().with_max_cells(0))
        .unwrap();
    assert!(evaluate(&projected, [("t", 5)]));
    assert!(!evaluate(&projected, [("t", 6)]));
}
