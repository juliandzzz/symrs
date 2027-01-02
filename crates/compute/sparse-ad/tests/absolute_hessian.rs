//! Exact real absolute-value and error-function Hessian regressions.

use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::abs;
use symrs::math::erf;
use symrs_core::{Expr, Symbol};
use symrs_sparse_ad::ad::{sparse_hessian, sparse_jacobian};

#[test]
fn absolute_cube_has_the_same_everywhere_defined_hessian_in_both_forms() {
    let x = Expr::symbol("x");
    let symbol = Symbol::new("x");
    let square = Expr::pow(x.clone(), 2).unwrap();
    let rational_power = Expr::pow_rational(square, BigRational::new(3.into(), 2.into())).unwrap();
    let expected = Expr::mul([Expr::integer(6), Expr::apply("Abs", [x.clone()])]);

    for objective in [Expr::pow(abs(x.clone()), 3).unwrap(), rational_power] {
        let hessian = sparse_hessian(&objective, std::slice::from_ref(&symbol)).unwrap();
        assert_eq!(hessian.values(), std::slice::from_ref(&expected));
        let evaluator = hessian
            .compile_numeric(std::slice::from_ref(&symbol), &BTreeMap::new())
            .unwrap();
        for (point, expected) in [(-2.0, 12.0), (0.0, 0.0), (2.0, 12.0)] {
            assert_eq!(evaluator.values(&[point]).unwrap(), vec![expected]);
        }
    }
}

#[test]
fn error_function_hessian_compiles_through_its_real_domain_predicate() {
    let x = Expr::symbol("x");
    let symbol = Symbol::new("x");
    let hessian = sparse_hessian(&erf(x), std::slice::from_ref(&symbol)).unwrap();
    assert_eq!(hessian.values().len(), 1);
    let evaluator = hessian
        .compile_numeric(std::slice::from_ref(&symbol), &BTreeMap::new())
        .unwrap();
    let value = evaluator.values(&[1.0]).unwrap()[0];
    assert!(
        (value - -0.8302149948411894).abs() < 1e-14,
        "unexpected erf Hessian value {value}"
    );
}

#[test]
fn bare_absolute_term_keeps_the_second_derivative_kink() {
    let x = Expr::symbol("x");
    let symbol = Symbol::new("x");
    let absolute = Expr::apply("Abs", [x.clone()]);
    let objective = Expr::add([absolute.clone(), Expr::pow(absolute, 3).unwrap()]);
    let hessian = sparse_hessian(&objective, std::slice::from_ref(&symbol)).unwrap();
    let evaluator = hessian
        .compile_numeric(std::slice::from_ref(&symbol), &BTreeMap::new())
        .unwrap();
    assert!(matches!(
        evaluator.values(&[0.0]),
        Err(symrs_sparse_ad::nlp::NlpError::EvaluationDomain(_))
    ));
    assert_eq!(evaluator.values(&[1.0]).unwrap(), vec![6.0]);
    assert_eq!(evaluator.values(&[-1.0]).unwrap(), vec![6.0]);
}

#[test]
fn original_source_holes_survive_absolute_normalization() {
    let x = Expr::symbol("x");
    let symbol = Symbol::new("x");
    let absolute = Expr::apply("Abs", [x.clone()]);
    let square = Expr::pow(x, 2).unwrap();
    let ratio = Expr::mul([square.clone(), Expr::pow(square, -1).unwrap()]);
    let objective = Expr::add([Expr::pow(absolute, 3).unwrap(), ratio]);
    let hessian = sparse_hessian(&objective, std::slice::from_ref(&symbol)).unwrap();
    let evaluator = hessian
        .compile_numeric(std::slice::from_ref(&symbol), &BTreeMap::new())
        .unwrap();
    assert!(matches!(
        evaluator.values(&[0.0]),
        Err(symrs_sparse_ad::nlp::NlpError::EvaluationDomain(_))
    ));
    assert_eq!(evaluator.values(&[2.0]).unwrap(), vec![12.0]);
}

#[test]
fn nonreal_absolute_arguments_are_rejected() {
    let x = Expr::symbol("x");
    let symbol = Symbol::new("x");
    let imaginary = Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit);
    let objective = Expr::pow(Expr::apply("Abs", [Expr::mul([imaginary, x])]), 3).unwrap();
    assert!(matches!(
        sparse_hessian(&objective, std::slice::from_ref(&symbol)),
        Err(symrs_sparse_ad::ad::SparseAdError::NonrealAbsolute(_))
    ));
}

#[test]
fn jacobian_rows_use_their_own_source_provenance() {
    let x = Expr::symbol("x");
    let symbol = Symbol::new("x");
    let absolute = Expr::apply("Abs", [x.clone()]);
    let equations = [absolute.clone(), Expr::pow(absolute, 3).unwrap()];
    let jacobian = sparse_jacobian(&equations, std::slice::from_ref(&symbol)).unwrap();
    let offsets = jacobian.pattern().row_offsets();
    let smooth = &jacobian.values()[offsets[1]..offsets[2]];
    assert_eq!(smooth.len(), 1);
    assert!(
        smooth[0].domain_conditions().is_empty(),
        "smooth row inherited the kink guard: {:?}",
        smooth[0]
    );
}
