use symrs::{DomainCondition, Expr, Symbol, complex_im, complex_re, cos, pi, sin};

use super::super::{Chart, DifferentialForm, FormError};
use super::matrix::imaginary_unit;
use super::{GaugeConnection, GaugeError, GaugeGroup, GaugeTransform, MatrixForm, pfaffian};
use crate::GeometryError;
use crate::scalar::{is_zero, negate, normalize};

#[test]
fn matrix_wedge_is_ordered_and_guarded_zero_keeps_its_domain() {
    let chart = chart(["x", "y"]);
    let x = Expr::symbol("x");
    let dx_over_x = form(&chart, [([0], Expr::pow(x.clone(), -1).unwrap())]);
    let dy = form(&chart, [([1], Expr::integer(1))]);
    let zero = DifferentialForm::zero(chart.clone(), 1);
    let a = matrix([[zero.clone(), dx_over_x], [zero.clone(), zero.clone()]]);
    let b = matrix([[zero.clone(), zero.clone()], [dy, zero]]);
    let forward = a.wedge(&b).unwrap();
    let reverse = b.wedge(&a).unwrap();
    assert_value(
        forward.entry(0, 0).unwrap().coefficient(&[0, 1]).unwrap(),
        Expr::pow(x.clone(), -1).unwrap(),
    );
    assert_value(
        reverse.entry(1, 1).unwrap().coefficient(&[0, 1]).unwrap(),
        negate(Expr::pow(x.clone(), -1).unwrap()),
    );
    assert!(forward.entry(1, 1).unwrap().is_zero());
    assert!(reverse.entry(0, 0).unwrap().is_zero());
    let difference = forward.subtract(&forward).unwrap();
    assert!(difference.is_zero());
    assert!(
        difference
            .domain_conditions()
            .any(|guard| matches!(guard, DomainCondition::NonZero(expr) if expr == &x))
    );
}

#[test]
fn nonabelian_curvature_bianchi_and_transgression_are_exact() {
    let chart = chart(["x", "y", "z", "t"]);
    let [x, y, z, t] = ["x", "y", "z", "t"].map(Expr::symbol);
    let i = imaginary_unit();
    let a = form(&chart, [([0], x.clone() * i.clone())]);
    let b = form(&chart, [([1], y.clone())]);
    let zero = DifferentialForm::zero(chart.clone(), 1);
    let connection = GaugeConnection::new(
        GaugeGroup::Su2,
        matrix([
            [zero.clone(), a.add(&b).unwrap()],
            [
                a.add(&form(&chart, [([1], negate(y.clone()))])).unwrap(),
                zero,
            ],
        ]),
    )
    .unwrap();
    assert_value(
        connection
            .curvature()
            .unwrap()
            .entry(0, 0)
            .unwrap()
            .coefficient(&[0, 1])
            .unwrap(),
        Expr::integer(-2) * i.clone() * x.clone() * y.clone(),
    );

    let diagonal = form(&chart, [([0], i.clone() * t.clone())]);
    let diagonal_negative = form(&chart, [([0], negate(i.clone() * t))]);
    let offdiag = form(
        &chart,
        [
            ([1], i.clone() * x.clone()),
            ([2], y.clone()),
            ([3], i.clone() * z.clone()),
        ],
    );
    let offdiag_swapped = form(
        &chart,
        [([1], i.clone() * x), ([2], negate(y)), ([3], i * z)],
    );
    let connection = GaugeConnection::new(
        GaugeGroup::Su2,
        matrix([[diagonal, offdiag], [offdiag_swapped, diagonal_negative]]),
    )
    .unwrap();
    let curvature = connection.curvature().unwrap();
    assert!(!curvature.is_zero());
    assert!(!curvature.exterior_derivative().unwrap().is_zero());
    assert!(connection.bianchi_residual().unwrap().is_zero());
    assert!(
        !curvature
            .wedge(&curvature)
            .unwrap()
            .trace()
            .unwrap()
            .is_zero()
    );
    assert!(!connection.chern_simons_3().unwrap().is_zero());
    assert!(connection.chern_simons_residual().unwrap().is_zero());

    let scalar_matrix = MatrixForm::from_functions(
        chart,
        vec![
            vec![Expr::integer(1), Expr::integer(1)],
            vec![Expr::integer(0), Expr::integer(0)],
        ],
    )
    .unwrap();
    for form in [&scalar_matrix, connection.potential()] {
        let dd = connection
            .covariant_derivative(&connection.covariant_derivative(form).unwrap())
            .unwrap();
        let commutator = curvature
            .wedge(form)
            .unwrap()
            .subtract(&form.wedge(&curvature).unwrap())
            .unwrap();
        assert!(!commutator.is_zero());
        assert!(dd.subtract(&commutator).unwrap().is_zero());
    }
}

#[test]
fn symbolic_gl_frame_change_covaries_curvature_and_retains_open_domain() {
    let chart = chart(["x", "y", "z"]);
    let [x, y, z] = ["x", "y", "z"].map(Expr::symbol);
    let one = Expr::integer(1);
    let zero = Expr::integer(0);
    let change = GaugeTransform::new(
        MatrixForm::from_functions(
            chart.clone(),
            vec![vec![x.clone(), y.clone()], vec![zero.clone(), one.clone()]],
        )
        .unwrap(),
    )
    .unwrap();
    let supplied_inverse = MatrixForm::from_functions(
        chart.clone(),
        vec![
            vec![
                Expr::pow(x.clone(), -1).unwrap(),
                negate(y * Expr::pow(x.clone(), -1).unwrap()),
            ],
            vec![zero, one],
        ],
    )
    .unwrap();
    assert!(
        change
            .inverse()
            .subtract(&supplied_inverse)
            .unwrap()
            .is_zero()
    );
    GaugeTransform::with_inverse(change.matrix().clone(), supplied_inverse).unwrap();
    let zero = DifferentialForm::zero(chart.clone(), 1);
    let connection = GaugeConnection::new(
        GaugeGroup::Gl,
        matrix([
            [zero.clone(), form(&chart, [([1], z)])],
            [form(&chart, [([2], x.clone())]), zero],
        ]),
    )
    .unwrap();
    let transformed = connection.gauge_transform(&change).unwrap();
    assert!(
        !transformed
            .potential()
            .subtract(connection.potential())
            .unwrap()
            .is_zero()
    );
    let residual = connection.curvature_covariance_residual(&change).unwrap();
    assert!(residual.is_zero());
    assert!(
        residual
            .domain_conditions()
            .any(|guard| matches!(guard, DomainCondition::NonZero(expr) if expr == &x))
    );

    let rank = 5;
    let rows = (0..rank)
        .map(|i| {
            (0..rank)
                .map(|j| match (i, j) {
                    (0, 0) => x.clone(),
                    (0, 1) | (1, 0) => Expr::integer(1),
                    (i, j) if i == j && i >= 2 => Expr::integer(1),
                    _ => Expr::integer(0),
                })
                .collect()
        })
        .collect();
    let change = GaugeTransform::new(MatrixForm::from_functions(chart, rows).unwrap()).unwrap();
    assert_eq!(change.inverse().rank(), rank);
    assert_eq!(change.inverse().domain_conditions().count(), 0);
    assert_value(
        change
            .inverse()
            .entry(1, 1)
            .unwrap()
            .coefficient(&[])
            .unwrap(),
        negate(x),
    );
}

#[test]
fn unitary_line_character_has_exact_normalization_through_degree_six() {
    let chart = chart(["x", "y", "z", "t", "u", "v"]);
    let potential = form(
        &chart,
        [
            ([1], negate(imaginary_unit() * Expr::symbol("x"))),
            ([3], negate(imaginary_unit() * Expr::symbol("z"))),
            ([5], negate(imaginary_unit() * Expr::symbol("u"))),
        ],
    );
    let a = GaugeConnection::new(GaugeGroup::U1, matrix([[potential.clone()]])).unwrap();
    assert!(
        a.curvature()
            .unwrap()
            .entry(0, 0)
            .unwrap()
            .add(&form(
                &chart,
                [
                    ([0, 1], imaginary_unit()),
                    ([2, 3], imaginary_unit()),
                    ([4, 5], imaginary_unit())
                ]
            ))
            .unwrap()
            .is_zero()
    );
    assert!(a.second_chern_form().unwrap().is_zero());
    assert!(a.chern_simons_residual().unwrap().is_zero());
    let c1 = a.first_chern_form().unwrap();
    assert_value(c1.coefficient(&[0, 1]).unwrap(), pi_power(-1));
    let ch = a.chern_character(usize::MAX).unwrap();
    assert_eq!(
        ch.iter().map(DifferentialForm::degree).collect::<Vec<_>>(),
        [0, 2, 4, 6]
    );
    assert_value(ch[0].coefficient(&[]).unwrap(), Expr::integer(1));
    assert_eq!(ch[1], c1);
    assert_value(ch[2].coefficient(&[0, 1, 2, 3]).unwrap(), pi_power(-2));
    assert_value(
        ch[3].coefficient(&[0, 1, 2, 3, 4, 5]).unwrap(),
        pi_power(-3),
    );
    let x = Expr::symbol("x");
    let rotation = imaginary_unit() * sin(&x);
    let g =
        MatrixForm::from_functions(chart.clone(), vec![vec![cos(&x) + rotation.clone()]]).unwrap();
    let inverse = MatrixForm::from_functions(chart, vec![vec![cos(&x) - rotation]]).unwrap();
    let change = GaugeTransform::with_inverse(g, inverse).unwrap();
    let transformed = a.gauge_transform(&change).unwrap();
    let original = a
        .potential()
        .entry(0, 0)
        .unwrap()
        .coefficient(&[0])
        .unwrap();
    let updated = transformed
        .potential()
        .entry(0, 0)
        .unwrap()
        .coefficient(&[0])
        .unwrap();
    let change_term = updated - original;
    let real_coordinates = super::real_coordinates(a.potential().chart()).unwrap();
    assert_value(
        complex_re(&change_term, Some(&real_coordinates)),
        Expr::integer(0),
    );
    assert_value(
        complex_im(&change_term, Some(&real_coordinates)),
        Expr::integer(1),
    );
    assert!(a.curvature_covariance_residual(&change).unwrap().is_zero());
}

#[test]
fn special_unitary_rank_three_has_traceless_curvature_and_quadratic_chern_form() {
    let chart = chart(["x", "y", "z", "t"]);
    let i = imaginary_unit();
    let x = Expr::symbol("x");
    let z = Expr::symbol("z");
    let b = form(
        &chart,
        [([1], i.clone() * x.clone()), ([3], i.clone() * z.clone())],
    );
    let c = form(
        &chart,
        [([1], negate(i.clone() * x)), ([3], negate(i.clone() * z))],
    );
    let zero = DifferentialForm::zero(chart.clone(), 1);
    let a = GaugeConnection::new(
        GaugeGroup::Su3,
        matrix([
            [b.clone(), zero.clone(), zero.clone()],
            [zero.clone(), c, zero.clone()],
            [zero.clone(), zero.clone(), zero.clone()],
        ]),
    )
    .unwrap();
    assert!(a.first_chern_form().unwrap().is_zero());
    assert!(a.bianchi_residual().unwrap().is_zero());
    assert_value(
        a.second_chern_form()
            .unwrap()
            .coefficient(&[0, 1, 2, 3])
            .unwrap(),
        negate(Expr::integer(2) * pi_power(-2)),
    );
    assert!(matches!(
        GaugeConnection::new(
            GaugeGroup::Su3,
            matrix([
                [b, zero.clone(), zero.clone()],
                [zero.clone(), zero.clone(), zero.clone()],
                [zero.clone(), zero.clone(), zero]
            ])
        ),
        Err(GaugeError::LieAlgebra(GaugeGroup::Su3))
    ));
    let change = GaugeTransform::new(
        MatrixForm::from_functions(
            chart,
            vec![
                vec![i.clone(), Expr::integer(0), Expr::integer(0)],
                vec![Expr::integer(0), negate(i), Expr::integer(0)],
                vec![Expr::integer(0), Expr::integer(0), Expr::integer(1)],
            ],
        )
        .unwrap(),
    )
    .unwrap();
    assert!(a.curvature_covariance_residual(&change).unwrap().is_zero());
}

#[test]
fn oriented_pfaffian_and_pontryagin_form_have_correct_signs() {
    let chart = chart(["x", "y", "z", "t"]);
    let x = Expr::symbol("x");
    let z = Expr::symbol("z");
    let zero = DifferentialForm::zero(chart.clone(), 1);
    let first = form(&chart, [([1], x.clone()), ([3], z.clone())]);
    let second = form(
        &chart,
        [
            ([1], Expr::integer(2) * x.clone()),
            ([3], Expr::integer(3) * z.clone()),
        ],
    );
    let minus_first = form(&chart, [([1], negate(x.clone())), ([3], negate(z.clone()))]);
    let minus_second = form(
        &chart,
        [
            ([1], Expr::integer(-2) * x.clone()),
            ([3], Expr::integer(-3) * z),
        ],
    );
    // Put the two blocks at indices (0,2) and (1,3): the Pfaffian term is negative.
    let a = GaugeConnection::new(
        GaugeGroup::So,
        matrix([
            [zero.clone(), zero.clone(), first, zero.clone()],
            [zero.clone(), zero.clone(), zero.clone(), second],
            [minus_first, zero.clone(), zero.clone(), zero.clone()],
            [zero.clone(), minus_second, zero.clone(), zero],
        ]),
    )
    .unwrap();
    let curvature = a.curvature().unwrap();
    let orientation = [0, 1, 2, 3];
    assert_value(
        pfaffian(&curvature)
            .unwrap()
            .coefficient(&orientation)
            .unwrap(),
        Expr::integer(-5),
    );
    assert_value(
        a.euler_form().unwrap().coefficient(&orientation).unwrap(),
        Expr::integer(-5) * pi_power(-2),
    );
    assert_value(
        a.first_pontryagin_form()
            .unwrap()
            .coefficient(&orientation)
            .unwrap(),
        Expr::integer(14) * pi_power(-2),
    );
    let cos = cos(&x);
    let sin = sin(&x);
    let z = Expr::integer(0);
    let o = Expr::integer(1);
    let change = GaugeTransform::new(
        MatrixForm::from_functions(
            chart,
            vec![
                vec![cos.clone(), negate(sin.clone()), z.clone(), z.clone()],
                vec![sin, cos, z.clone(), z.clone()],
                vec![z.clone(), z.clone(), o.clone(), z.clone()],
                vec![z.clone(), z.clone(), z, o],
            ],
        )
        .unwrap(),
    )
    .unwrap();
    assert!(a.curvature_covariance_residual(&change).unwrap().is_zero());
    let e = a.gauge_transform(&change).unwrap().euler_form().unwrap();
    assert_value(
        e.coefficient(&orientation).unwrap(),
        Expr::integer(-5) * pi_power(-2),
    );
}

#[test]
fn rejects_nonmembers_invalid_inverses_and_incompatible_matrices() {
    let xy = chart(["x", "y"]);
    let yx = chart(["y", "x"]);
    let a = DifferentialForm::zero(xy.clone(), 1);
    let b = DifferentialForm::zero(yx, 1);
    let c = DifferentialForm::zero(xy.clone(), 2);
    assert!(matches!(
        MatrixForm::new(vec![]),
        Err(GaugeError::EmptyMatrix)
    ));
    assert!(matches!(
        MatrixForm::new(vec![vec![a.clone(), b.clone()], vec![b, a.clone()]]),
        Err(GaugeError::Form(FormError::Geometry(
            GeometryError::ChartMismatch
        )))
    ));
    assert!(matches!(
        MatrixForm::new(vec![vec![a.clone(), c.clone()], vec![c, a.clone()]]),
        Err(GaugeError::Form(FormError::DegreeMismatch { .. }))
    ));
    assert!(matches!(
        GaugeConnection::new(GaugeGroup::Su2, matrix([[a.clone()]])),
        Err(GaugeError::GroupRank { .. })
    ));
    let i = form(&xy, [([0], imaginary_unit())]);
    assert!(matches!(
        GaugeConnection::new(
            GaugeGroup::So,
            matrix([[i.clone(), a.clone()], [a.clone(), a.clone()]])
        ),
        Err(GaugeError::LieAlgebra(GaugeGroup::So))
    ));
    let u1 = GaugeConnection::new(GaugeGroup::U1, matrix([[i]])).unwrap();
    let rank_one =
        |x| MatrixForm::from_functions(xy.clone(), vec![vec![Expr::integer(x)]]).unwrap();
    assert!(matches!(
        GaugeTransform::new(rank_one(0)),
        Err(GaugeError::Singular)
    ));
    assert!(matches!(
        GaugeTransform::with_inverse(rank_one(2), rank_one(1)),
        Err(GaugeError::InvalidInverse)
    ));
    assert!(matches!(
        u1.gauge_transform(&GaugeTransform::new(rank_one(2)).unwrap()),
        Err(GaugeError::GroupMembership(GaugeGroup::U1))
    ));
    let so = GaugeConnection::new(
        GaugeGroup::So,
        matrix([[a.clone(), a.clone()], [a.clone(), a]]),
    )
    .unwrap();
    let reflection = MatrixForm::from_functions(
        xy.clone(),
        vec![
            vec![Expr::integer(1), Expr::integer(0)],
            vec![Expr::integer(0), Expr::integer(-1)],
        ],
    )
    .unwrap();
    assert!(matches!(
        so.gauge_transform(&GaugeTransform::new(reflection).unwrap()),
        Err(GaugeError::GroupMembership(GaugeGroup::So))
    ));
    let top = form(&xy, [([0, 1], Expr::integer(1))]);
    assert!(matches!(
        pfaffian(&matrix([[top.clone()]])),
        Err(GaugeError::OddPfaffianRank(1))
    ));
    let zero = DifferentialForm::zero(xy, 2);
    assert!(matches!(
        pfaffian(&matrix([[top, zero.clone()], [zero.clone(), zero]])),
        Err(GaugeError::NonSkewPfaffian)
    ));
}

fn chart<const N: usize>(names: [&str; N]) -> Chart {
    Chart::new(names.into_iter().map(Symbol::new).collect()).unwrap()
}

fn form<const P: usize, const N: usize>(
    chart: &Chart,
    terms: [([usize; P], Expr); N],
) -> DifferentialForm {
    DifferentialForm::new(
        chart.clone(),
        P as isize,
        terms.map(|(axes, value)| (axes.to_vec(), value)),
    )
    .unwrap()
}

fn matrix<const N: usize>(rows: [[DifferentialForm; N]; N]) -> MatrixForm {
    MatrixForm::new(rows.into_iter().map(Vec::from).collect()).unwrap()
}

fn pi_power(power: i64) -> Expr {
    Expr::pow(Expr::integer(2) * pi(), power).unwrap()
}

fn assert_value(actual: Expr, expected: Expr) {
    assert!(
        is_zero(&normalize(actual.clone() - expected.clone()).unwrap()),
        "{actual} != {expected}"
    );
}
