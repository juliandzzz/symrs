use symrs_algebra::RationalFunction;

use crate::math::simplify::complex_simplification::{complex_im, complex_re};
use crate::math::solving::real_geometry::formula::RealFormula;
use crate::{ExactConstant, Expr, Symbol};

use super::*;

fn chart() -> PhaseSpace {
    PhaseSpace::new(vec![
        (Symbol::new("x"), Symbol::new("xi")),
        (Symbol::new("y"), Symbol::new("eta")),
    ])
    .unwrap()
}

fn i() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

#[test]
fn kn_multi_index_coefficients_and_canonical_commutator() {
    let q = chart();
    let limits = PseudodiffLimits::default();
    let [x, y, xi, eta] = ["x", "y", "xi", "eta"].map(Expr::symbol);
    let kn = |a: &Expr, b: &Expr, order| {
        q.compose(a, b, Quantization::KohnNirenberg, order, limits)
            .unwrap()
    };
    let a = Expr::mul([xi.clone(), eta.clone()]);
    let b = Expr::mul([x.clone(), y.clone()]);
    assert_eq!(
        kn(&a, &b, 2),
        Expr::add([
            Expr::mul([a, b]),
            Expr::mul([Expr::integer(-1), i(), x.clone(), xi.clone()]),
            Expr::mul([Expr::integer(-1), i(), y, eta]),
            Expr::integer(-1),
        ])
    );
    let commutator = Expr::add([
        kn(&x, &xi, 1),
        Expr::mul([Expr::integer(-1), kn(&xi, &x, 1)]),
    ]);
    assert_eq!(crate::expand(&commutator).unwrap(), i());
    let xi2 = Expr::pow(xi.clone(), 2).unwrap();
    let x2 = Expr::pow(x.clone(), 2).unwrap();
    assert_eq!(
        kn(&xi2, &x2, 2),
        Expr::add([
            Expr::mul([xi2, x2]),
            Expr::mul([Expr::integer(-4), i(), x, xi]),
            Expr::integer(-2),
        ])
    );
}

#[test]
fn moyal_mixed_directions_and_adjoint() {
    let q = chart();
    let limits = PseudodiffLimits::default();
    let [x, xi] = ["x", "xi"].map(Expr::symbol);
    let dilation = Expr::mul([x.clone(), xi.clone()]);
    let weyl_product = q
        .compose(&dilation, &dilation, Quantization::Weyl, 2, limits)
        .unwrap();
    assert_eq!(
        weyl_product,
        Expr::add([
            Expr::mul([dilation.clone(), dilation.clone()]),
            Expr::rational(1, 4).unwrap()
        ])
    );
    let weyl_symbol = q.compose(&x, &xi, Quantization::Weyl, 1, limits).unwrap();
    assert_eq!(
        weyl_symbol,
        Expr::add([
            dilation.clone(),
            Expr::mul([Expr::rational(1, 2).unwrap(), i()])
        ])
    );
    assert_eq!(
        q.formal_adjoint(&dilation, Quantization::KohnNirenberg, 2, limits)
            .unwrap(),
        Expr::add([dilation.clone(), Expr::mul([Expr::integer(-1), i()])])
    );
    let imaginary_dilation = Expr::mul([i(), dilation]);
    assert_eq!(
        q.formal_adjoint(&imaginary_dilation, Quantization::Weyl, 2, limits)
            .unwrap(),
        Expr::mul([Expr::integer(-1), imaginary_dilation])
    );
}

#[test]
fn laplacian_with_potential_has_a_left_inverse_through_order_three() {
    let q = chart();
    let limits = PseudodiffLimits::default();
    let [x, xi, eta] = ["x", "xi", "eta"].map(Expr::symbol);
    let laplacian = Expr::add([
        Expr::pow(xi.clone(), 2).unwrap(),
        Expr::pow(eta, 2).unwrap(),
    ]);
    let potential = Expr::pow(x.clone(), 2).unwrap();
    let value = Expr::add([laplacian.clone(), potential.clone()]);
    let a = ClassicalSymbol::new(&q, &value, limits).unwrap();
    assert_eq!(a.principal_symbol(), Some((2, &laplacian)));
    assert_eq!(a.homogeneous_term(0), Some(&potential));
    let inverse_laplacian = Expr::pow(laplacian.clone(), -1).unwrap();
    for quantization in [Quantization::KohnNirenberg, Quantization::Weyl] {
        let b = a
            .left_parametrix(quantization, 3, &RealFormula::True, limits)
            .unwrap();
        assert_eq!(b.principal_symbol(), Some((-2, &inverse_laplacian)));
        assert_eq!(b.homogeneous_term(-3), None);
        assert_eq!(
            b.homogeneous_term(-4),
            Some(&Expr::mul([
                Expr::integer(-1),
                Expr::pow(laplacian.clone(), -2).unwrap(),
                potential.clone()
            ]))
        );
        match quantization {
            Quantization::KohnNirenberg => assert_eq!(
                b.homogeneous_term(-5),
                Some(&Expr::mul([
                    Expr::integer(-4),
                    i(),
                    x.clone(),
                    xi.clone(),
                    Expr::pow(laplacian.clone(), -3).unwrap()
                ]))
            ),
            Quantization::Weyl => assert_eq!(b.homogeneous_term(-5), None),
        }
        let residual = Expr::add([
            q.compose(&b.as_expr(), &value, quantization, 3, limits)
                .unwrap(),
            Expr::integer(-1),
        ]);
        let residual = ClassicalSymbol::new(&q, &residual, limits).unwrap();
        let assumptions = real_assumptions(q.pairs().iter().flat_map(|(x, xi)| [x, xi])).unwrap();
        for degree in -3..=0 {
            if let Some(term) = residual.homogeneous_term(degree) {
                for part in [
                    complex_re(term, Some(&assumptions)),
                    complex_im(term, Some(&assumptions)),
                ] {
                    assert!(
                        RationalFunction::from_expr_algebraic(&part)
                            .unwrap()
                            .is_zero(),
                        "residual degree {degree}: {part}"
                    );
                }
            }
        }
    }
}

#[test]
fn ellipticity_respects_real_domains_and_symbol_guards() {
    let q = chart();
    let limits = PseudodiffLimits::default();
    let [x, xi, eta] = ["x", "xi", "eta"].map(Expr::symbol);
    let a = Expr::mul([
        x.clone(),
        Expr::add([
            Expr::pow(xi.clone(), 2).unwrap(),
            Expr::pow(eta.clone(), 2).unwrap(),
        ]),
    ]);
    let a = ClassicalSymbol::new(&q, &a, limits).unwrap();
    assert!(!a.is_elliptic_on(&RealFormula::True, limits).unwrap());
    let positive_x = RealFormula::expr_gt(&x, &Expr::integer(0)).unwrap();
    assert!(a.is_elliptic_on(&positive_x, limits).unwrap());
    let symbol_with_hole = Expr::add([
        Expr::pow(xi.clone(), -1).unwrap(),
        Expr::pow(eta.clone(), 2).unwrap(),
        Expr::pow(xi.clone(), 2).unwrap(),
    ]);
    let a = ClassicalSymbol::new(&q, &symbol_with_hole, limits).unwrap();
    assert!(!a.is_elliptic_on(&RealFormula::True, limits).unwrap());
    let c = ClassicalSymbol::new(&q, &Expr::add([xi, Expr::mul([i(), eta])]), limits).unwrap();
    assert!(c.is_elliptic_on(&RealFormula::True, limits).unwrap());
}

#[test]
fn grading_cancels_expanded_leaders_and_rejects_out_of_fragment_terms() {
    let q = chart();
    let limits = PseudodiffLimits::default();
    let [x, xi] = ["x", "xi"].map(Expr::symbol);
    let one = Expr::integer(1);
    let leading = Expr::mul([Expr::add([x.clone(), one.clone()]), xi.clone()]);
    let value = Expr::add([
        leading,
        Expr::mul([Expr::integer(-1), x.clone(), xi.clone()]),
        Expr::mul([Expr::integer(-1), xi.clone()]),
        x.clone(),
    ]);
    let a = ClassicalSymbol::new(&q, &value, limits).unwrap();
    assert_eq!(a.principal_symbol(), Some((0, &x)));
    let inverse = Expr::pow(Expr::add([one, xi.clone()]), -1).unwrap();
    assert!(matches!(
        ClassicalSymbol::new(&q, &inverse, limits),
        Err(PseudodiffError::UnsupportedGrading(_))
    ));
    let z = Symbol::new("duplicate");
    assert!(matches!(
        PhaseSpace::new(vec![(z.clone(), z)]),
        Err(PseudodiffError::InvalidChart)
    ));
    assert!(matches!(
        q.compose(&xi, &x, Quantization::Weyl, 2, limits.with_max_order(1)),
        Err(PseudodiffError::OrderLimit { .. })
    ));
    assert!(matches!(
        q.compose(&xi, &x, Quantization::Weyl, 1, limits.with_max_terms(1)),
        Err(PseudodiffError::WorkLimit)
    ));
}
