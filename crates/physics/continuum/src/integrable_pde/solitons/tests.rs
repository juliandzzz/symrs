use symrs_core::{DomainCondition, Expr, Symbol, int, sym};

use super::{
    SolitonError, kdv_crum_two, kdv_darboux, kdv_one_soliton, kdv_seed_residuals, kdv_tau_residual,
    kdv_two_soliton, sine_gordon_angle, sine_gordon_backlund_residuals, sine_gordon_bianchi,
    sine_gordon_one_soliton_tangent, sine_gordon_residual, sine_gordon_two_soliton_tangent,
};
use crate::symbolic::{diff, is_zero, ratio};

fn coordinates() -> (Symbol, Symbol) {
    (Symbol::new("x"), Symbol::new("t"))
}

fn assert_zero(residual: &Expr) {
    assert!(is_zero(residual), "nonzero residual: {residual}");
}

#[test]
fn darboux_checks_both_seed_equations_and_retains_nonvanishing_constraint() {
    let (x, t) = coordinates();
    let background = int(2);
    let lambda = int(3);
    let eta = sym("x") - 16 * sym("t");
    let seed = Expr::apply("exp", [eta.clone()]) + Expr::apply("exp", [-eta]);
    let [spectral, temporal] = kdv_seed_residuals(&background, &seed, &lambda, &x, &t).unwrap();
    assert_zero(&spectral);
    assert_zero(&temporal);
    let field = kdv_darboux(&background, &seed, &x).unwrap();
    assert!(
        field
            .domain_conditions()
            .contains(&DomainCondition::NonZero(seed))
    );
    assert!(kdv_darboux(&int(0), &int(0), &x).is_err());

    let static_seed = Expr::apply("exp", [sym("x")]);
    let [spectral, temporal] =
        kdv_seed_residuals(&background, &static_seed, &lambda, &x, &t).unwrap();
    assert_zero(&spectral);
    assert_zero(&(temporal - 16 * static_seed));
}

#[test]
fn kdv_one_soliton_satisfies_the_nonlinear_equation() {
    let (x, t) = coordinates();
    let u = kdv_one_soliton(&int(1), &int(0), &x, &t).unwrap();
    assert!(kdv_tau_residual(u.tau(), &x, &t).unwrap().is_zero());
    let e = Expr::apply("exp", [2 * sym("x") - 8 * sym("t")]);
    let expected = (8_i64 * e).div(&u.tau().pow_i64(2).unwrap()).unwrap();
    assert_zero(&(u.field() - &expected));
    let u_x = diff(&expected, &x).unwrap();
    let u_xxx = diff(&diff(&u_x, &x).unwrap(), &x).unwrap();
    assert_zero(&(diff(&expected, &t).unwrap() + 6 * expected * u_x + u_xxx));
}

#[test]
fn kdv_two_soliton_matches_its_wronskian_gauge_and_satisfies_hirota_identity() {
    let (x, t) = coordinates();
    let u = kdv_two_soliton([(&int(1), &int(0)), (&int(2), &int(0))], &x, &t).unwrap();
    let eta1 = sym("x") - 4 * sym("t");
    let eta2 = 2 * sym("x") - 32 * sym("t");
    let e1 = Expr::apply("exp", [2 * sym("x") - 8 * sym("t")]);
    let e2 = Expr::apply("exp", [4 * sym("x") - 64 * sym("t")]);
    let g1 = Expr::apply("exp", [-eta1]);
    let g2 = Expr::apply("exp", [-eta2]);
    let first = &g1 * (1 + ratio(1, 3) * &e1);
    let second = &g2 * (1 - ratio(1, 3) * &e2);
    let w = &first * diff(&second, &x).unwrap() - diff(&first, &x).unwrap() * second;
    assert_zero(&(w + g1 * g2 * u.tau()));
    assert!(kdv_tau_residual(u.tau(), &x, &t).unwrap().is_zero());
    let uncoupled = 1 + &e1 + &e2;
    let residual = kdv_tau_residual(&uncoupled, &x, &t).unwrap();
    assert_zero(&(residual + 96 * e1 * e2));
}

#[test]
fn crum_result_equals_either_order_of_actual_darboux_steps() {
    let (x, _) = coordinates();
    let vacuum = int(0);
    let first = sym("x");
    let second = Expr::apply("exp", [sym("x") - 4 * sym("t")]);
    let crum = kdv_crum_two(&vacuum, [&first, &second], &x).unwrap();
    for [left, right] in [[&first, &second], [&second, &first]] {
        let first_step = kdv_darboux(&vacuum, left, &x).unwrap();
        let q = diff(left, &x).unwrap().div(left).unwrap();
        let transformed_seed = diff(right, &x).unwrap() - q * right;
        let second_step = kdv_darboux(&first_step, &transformed_seed, &x).unwrap();
        assert_zero(&(&crum - second_step));
    }
    let expected = int(-2)
        .div(&(sym("x") - 1_i64).pow_i64(2).unwrap())
        .unwrap();
    assert_zero(&(crum - expected));
}

#[test]
fn sine_gordon_vacuum_edge_solves_both_backlund_equations() {
    let (x, t) = coordinates();
    let a = int(3);
    let vacuum = int(0);
    let q = sine_gordon_one_soliton_tangent(&a, &int(2), &x, &t).unwrap();
    for residual in sine_gordon_backlund_residuals(&vacuum, &q, &a, &x, &t).unwrap() {
        assert_zero(&residual);
    }
    assert_zero(&sine_gordon_residual(&q, &x, &t).unwrap());
    let angle = sine_gordon_angle(&q);
    let expected = (12_i64 * &q).div(&(1 + q.pow_i64(2).unwrap())).unwrap();
    assert_zero(&(diff(&angle, &x).unwrap() - expected));
    let [spatial, temporal] = sine_gordon_backlund_residuals(&vacuum, &q, &int(2), &x, &t).unwrap();
    assert_zero(&(spatial - &q));
    assert_zero(&(temporal + ratio(1, 3) * q));
}

#[test]
fn sine_gordon_superposition_closes_both_edges_and_solves_the_pde() {
    let (x, t) = coordinates();
    let a = int(1);
    let b = int(2);
    let vacuum = int(0);
    let q1 = sine_gordon_one_soliton_tangent(&a, &vacuum, &x, &t).unwrap();
    let q2 = sine_gordon_one_soliton_tangent(&b, &vacuum, &x, &t).unwrap();
    let q12 = sine_gordon_two_soliton_tangent([(&a, &vacuum), (&b, &vacuum)], &x, &t).unwrap();
    assert_zero(&(&q12 - sine_gordon_bianchi(&vacuum, &q2, &q1, &b, &a).unwrap()));
    let q2_from_dressed_seed = sine_gordon_bianchi(&q1, &vacuum, &q12, &(-&a), &b).unwrap();
    assert_zero(&(q2_from_dressed_seed - &q2));
    for (q, parameter) in [(&q1, &b), (&q2, &a)] {
        for residual in sine_gordon_backlund_residuals(q, &q12, parameter, &x, &t).unwrap() {
            assert_zero(&residual);
        }
    }
    let residual = sine_gordon_residual(&q12, &x, &t).unwrap();
    assert!(residual.is_zero(), "nonzero PDE residual: {residual}");
    assert!(
        q12.domain_conditions()
            .iter()
            .all(|condition| residual.domain_conditions().contains(condition))
    );
    let off_dispersion = Expr::apply("exp", [sym("x") + 2 * sym("t")]);
    let residual = sine_gordon_residual(&off_dispersion, &x, &t).unwrap();
    assert_zero(&(residual - &off_dispersion + off_dispersion.pow_i64(3).unwrap()));
}

#[test]
fn bianchi_uses_homogeneous_coordinates_through_intermediate_chart_pole() {
    let one = int(1);
    let minus_one = int(-1);
    let two = int(2);
    assert_eq!(
        sine_gordon_bianchi(&one, &one, &minus_one, &one, &two).unwrap(),
        minus_one,
    );
    assert!(sine_gordon_bianchi(&int(0), &one, &minus_one, &one, &two).is_err());
}

#[test]
fn construction_checks_coordinates_and_degeneracy_and_guards_symbolic_waves() {
    let (x, t) = coordinates();
    let zero = int(0);
    let one = int(1);
    let minus_one = int(-1);
    assert!(matches!(
        kdv_one_soliton(&one, &zero, &x, &x),
        Err(SolitonError::CoincidentCoordinates)
    ));
    assert!(matches!(
        sine_gordon_one_soliton_tangent(&zero, &one, &x, &t),
        Err(SolitonError::ZeroParameter)
    ));
    assert!(matches!(
        sine_gordon_one_soliton_tangent(&one, &sym("t"), &x, &t),
        Err(SolitonError::CoordinateDependentParameter)
    ));
    assert!(matches!(
        kdv_two_soliton([(&one, &zero), (&one, &one)], &x, &t),
        Err(SolitonError::DegeneratePair)
    ));
    assert!(matches!(
        sine_gordon_two_soliton_tangent([(&one, &zero), (&minus_one, &one)], &x, &t),
        Err(SolitonError::DegeneratePair)
    ));

    let k = sym("k");
    let u = kdv_one_soliton(&k, &one, &x, &t).unwrap();
    assert!(
        u.field()
            .domain_conditions()
            .contains(&DomainCondition::NonZero(k))
    );
    assert!(kdv_tau_residual(u.tau(), &x, &t).unwrap().is_zero());
}
