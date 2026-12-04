use symrs::math::calculus::{REAL_POSITIVE_DOMAIN_PREDICATE, differentiate};
use symrs_core::Symbol;

use super::scalar::square;
use super::*;

#[test]
fn buscher_involution_and_density_with_three_generic_coordinates() {
    let [a, u, v, w, z, p, q, r] = symbols(["sugra_duality_0", "u", "v", "w", "z", "p", "q", "r"]);
    let pivot = Expr::apply("gxx", [z.clone()]);
    let phi = Expr::apply("Phi", [z.clone()]);
    let background = NsNsBackground::new(
        matrix([
            [a.clone(), u.clone(), v.clone()],
            [u.clone(), pivot.clone(), w.clone()],
            [v, w.clone(), z],
        ]),
        matrix([
            [Expr::integer(0), p.clone(), q.clone()],
            [negate(p.clone()), Expr::integer(0), r.clone()],
            [negate(q.clone()), negate(r.clone()), Expr::integer(0)],
        ]),
        phi.clone(),
    )
    .unwrap();
    let dual = background.buscher(1).unwrap();
    let inverse = Expr::pow(pivot.clone(), -1).unwrap();
    assert_value_eq(
        &dual.metric().entry(1, 0).unwrap(),
        &Expr::mul([negate(p.clone()), inverse.clone()]),
    );
    assert_value_eq(
        &dual.two_form().entry(1, 0).unwrap(),
        &Expr::mul([u.clone(), inverse.clone()]),
    );
    let expected_b02 = Expr::add([
        q,
        negate(Expr::mul([u, r, inverse.clone()])),
        negate(Expr::mul([p, w, inverse.clone()])),
    ]);
    assert_value_eq(&dual.two_form().entry(0, 2).unwrap(), &expected_b02);

    let twice = dual.buscher(1).unwrap();
    assert_matrix_value_eq(twice.metric(), background.metric());
    assert_matrix_value_eq(twice.two_form(), background.two_form());
    assert_eq!(twice.dilaton().without_conditions(), phi);

    let det = background.metric_determinant().unwrap();
    let dual_det = dual.metric_determinant().unwrap();
    assert_value_eq(&Expr::mul([dual_det.clone(), square(&pivot)]), &det);
    let scale_log = |log| Expr::mul([Expr::rational(1, 2).unwrap(), log]);
    let dilaton_weight = |dilaton: &Expr| Expr::mul([Expr::integer(-2), dilaton.clone()]);
    let log_det = Expr::log_abs(det);
    let exponent = Expr::add([dilaton_weight(&phi), scale_log(log_det.clone())]);
    assert_eq!(
        background.dilaton_density().unwrap(),
        Expr::apply("exp", [exponent.clone()])
    );
    let dual_weight = dilaton_weight(dual.dilaton());
    let dual_exponent = Expr::add([dual_weight.clone(), scale_log(Expr::log_abs(dual_det))]);
    assert_eq!(
        dual.dilaton_density().unwrap(),
        Expr::apply("exp", [dual_exponent])
    );

    // The independently proven determinant identity gives log|det g′| = log|det g| − 2 log|gₓₓ|.
    let log_pivot = Expr::log_abs(pivot.clone());
    let rewritten_dual_log_det = subtract(log_det, Expr::mul([Expr::integer(2), log_pivot]));
    assert_value_eq(
        &Expr::add([dual_weight, scale_log(rewritten_dual_log_det)]),
        &exponent,
    );
    for guards in [
        dual.metric().domain_conditions(),
        dual.two_form().domain_conditions(),
        dual.dilaton().domain_conditions(),
    ] {
        assert!(guards.contains(&DomainCondition::NonZero(pivot.clone())));
    }
}

#[test]
fn factorized_duality_conjugates_the_generalized_metric() {
    let [a, c, d, b, phi] = symbols(["a", "c", "d", "b", "phi"]);
    let background = NsNsBackground::new(
        matrix([[a, c.clone()], [c, d]]),
        matrix([[Expr::integer(0), b.clone()], [negate(b), Expr::integer(0)]]),
        phi,
    )
    .unwrap();
    let transform = factorized_t_duality(2, 0).unwrap();
    let eta =
        Matrix::from_triplets(4, 4, (0..4).map(|i| (i, (i + 2) % 4, Expr::integer(1)))).unwrap();
    let transform_t = transform.transpose().unwrap();
    assert_eq!(transform_t.mul(&eta).unwrap().mul(&transform).unwrap(), eta);
    let h = background.generalized_metric().unwrap();
    assert_matrix_value_eq(&h.mul(&eta).unwrap().mul(&h).unwrap(), &eta);
    let expected = transform_t.mul(&h).unwrap().mul(&transform).unwrap();
    assert_matrix_value_eq(
        &background.buscher(0).unwrap().generalized_metric().unwrap(),
        &expected,
    );
}

#[test]
fn buscher_handles_a_timelike_rational_pivot_and_rejects_a_null_pivot() {
    let z = Matrix::zeros(1, 1).unwrap();
    let phi = Expr::symbol("phi");
    let timelike =
        NsNsBackground::new(matrix([[Expr::integer(-2)]]), z.clone(), phi.clone()).unwrap();
    let transformed = timelike.buscher(0).unwrap();
    assert_eq!(
        transformed.metric().entry(0, 0).unwrap(),
        Expr::rational(-1, 2).unwrap()
    );
    assert_eq!(transformed.buscher(0).unwrap(), timelike);

    let null = NsNsBackground::new(
        matrix([[0, 1], [1, 0]].map(|r| r.map(Expr::integer))),
        Matrix::zeros(2, 2).unwrap(),
        phi.clone(),
    )
    .unwrap();
    assert_eq!(null.metric_determinant().unwrap(), Expr::integer(-1));
    assert_eq!(null.buscher(0), Err(DualityError::NullIsometry { axis: 0 }));
    assert_eq!(
        null.buscher(2),
        Err(DualityError::AxisOutOfBounds {
            axis: 2,
            dimension: 2
        })
    );
    let singular = NsNsBackground::new(z.clone(), z, phi).unwrap();
    assert_eq!(
        singular.generalized_metric(),
        Err(DualityError::SingularMetric)
    );
    assert_eq!(
        singular.dilaton_density(),
        Err(DualityError::SingularMetric)
    );
}

#[test]
fn tensor_guards_survive_sparse_zero_elision() {
    let q = Expr::symbol("q");
    let guard = DomainCondition::NonZero(q);
    let two_form = matrix([[Expr::integer(0).with_domain_condition(guard.clone())]]);
    let background =
        NsNsBackground::new(matrix([[Expr::integer(2)]]), two_form, Expr::integer(0)).unwrap();
    let transformed = background.buscher(0).unwrap();
    assert_eq!(transformed.two_form().stored_entries(), 0);
    assert!(transformed.two_form().domain_conditions().contains(&guard));
    assert!(transformed.metric().domain_conditions().contains(&guard));
    assert!(
        background
            .generalized_metric()
            .unwrap()
            .domain_conditions()
            .contains(&guard)
    );
    assert_eq!(
        NsNsBackground::new(
            matrix([[Expr::integer(1)]]),
            matrix([[Expr::symbol("badB")]]),
            Expr::integer(0)
        ),
        Err(DualityError::TwoFormNotAntisymmetric { row: 0, column: 0 }),
    );
}

#[test]
fn iib_symbolic_mobius_action_and_einstein_kinetics() {
    let [a, b, c, x, y] = symbols(["a", "b", "c", "x", "y"]);
    let d = Expr::mul([
        Expr::add([Expr::integer(1), Expr::mul([b.clone(), c.clone()])]),
        Expr::pow(a.clone(), -1).unwrap(),
    ]);
    let action = IibSl2::new(a.clone(), b, c, d).unwrap();
    let tau = IibAxiodilaton::new(x, y.clone()).unwrap();
    let transformed = action.transform_axiodilaton(&tau).unwrap();
    let (x2, y2) = transformed.parts();
    assert!(y2.domain_conditions().contains(&DomainCondition::predicate(
        REAL_POSITIVE_DOMAIN_PREDICATE,
        [y]
    )));
    assert!(
        y2.domain_conditions()
            .contains(&DomainCondition::NonZero(a))
    );

    let tangent = symbols(["dx", "dy"]);
    let other_tangent = symbols(["dX", "dY"]);
    let moved = action.transform_tangent(&tau, &tangent).unwrap();
    for (field, given) in [x2, y2].into_iter().zip(&moved) {
        let dx = differentiate(field, &Symbol::new("x")).unwrap();
        let dy = differentiate(field, &Symbol::new("y")).unwrap();
        let actual = Expr::add([
            Expr::mul([dx, tangent[0].clone()]),
            Expr::mul([dy, tangent[1].clone()]),
        ]);
        assert_value_eq(given, &actual);
    }
    let moved_other = action.transform_tangent(&tau, &other_tangent).unwrap();
    assert_value_eq(
        &transformed.scalar_kinetic(&moved, &moved_other).unwrap(),
        &tau.scalar_kinetic(&tangent, &other_tangent).unwrap(),
    );

    let flux = symbols(["f", "h"]);
    let other_flux = symbols(["F", "H"]);
    let moved_flux = action.transform_doublet(&flux);
    let moved_other_flux = action.transform_doublet(&other_flux);
    assert_value_eq(
        &transformed
            .three_form_kinetic(&moved_flux, &moved_other_flux)
            .unwrap(),
        &tau.three_form_kinetic(&flux, &other_flux).unwrap(),
    );
    let recovered_flux = action.inverse().transform_doublet(&moved_flux);
    for (recovered, original) in recovered_flux.iter().zip(&flux) {
        assert_value_eq(recovered, original);
    }
}

#[test]
fn iib_generators_and_invalid_inputs() {
    let [x, y] = symbols(["x", "y"]);
    let tau = IibAxiodilaton::new(x.clone(), y.clone()).unwrap();
    let t = IibSl2::new(1.into(), 1.into(), 0.into(), 1.into()).unwrap();
    let translated = t.transform_axiodilaton(&tau).unwrap();
    assert_value_eq(
        translated.parts().0,
        &Expr::add([x.clone(), Expr::integer(1)]),
    );
    assert_value_eq(translated.parts().1, &y);
    let s = IibSl2::new(0.into(), (-1).into(), 1.into(), 0.into()).unwrap();
    let s_tau = s.transform_axiodilaton(&tau).unwrap();
    let reciprocal_norm = Expr::pow(Expr::add([square(&x), square(&y)]), -1).unwrap();
    assert_value_eq(
        s_tau.parts().0,
        &Expr::mul([negate(x.clone()), reciprocal_norm.clone()]),
    );
    assert_value_eq(s_tau.parts().1, &Expr::mul([y.clone(), reciprocal_norm]));
    let s2_tau = s.transform_axiodilaton(&s_tau).unwrap();
    assert_value_eq(s2_tau.parts().0, &x);
    assert_value_eq(s2_tau.parts().1, &y);
    assert_eq!(
        IibSl2::new(2.into(), 0.into(), 0.into(), 1.into()),
        Err(DualityError::NotSpecialLinear)
    );
    assert_eq!(
        IibAxiodilaton::new(x, (-1).into()),
        Err(DualityError::NotUpperHalfPlane)
    );
}

fn matrix<const N: usize>(rows: [[Expr; N]; N]) -> Matrix {
    Matrix::from_rows(rows.into_iter().map(Vec::from).collect()).unwrap()
}

fn symbols<const N: usize>(names: [&str; N]) -> [Expr; N] {
    names.map(Expr::symbol)
}

fn assert_matrix_value_eq(left: &Matrix, right: &Matrix) {
    assert_eq!(left.shape(), right.shape());
    for i in 0..left.rows() {
        for j in 0..left.columns() {
            assert_value_eq(&left.entry(i, j).unwrap(), &right.entry(i, j).unwrap());
        }
    }
}

fn assert_value_eq(left: &Expr, right: &Expr) {
    let difference = subtract(left.clone(), right.clone());
    assert!(
        FormalScalars::default()
            .lower(&difference)
            .unwrap()
            .is_zero(),
        "{left} != {right}"
    );
}
