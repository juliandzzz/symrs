use super::*;
use crate::math::{Assumptions, PiecewiseEvaluation};
use crate::substitute;
use std::collections::HashMap;

use super::rational_integer as q;

#[test]
fn quadratic_basis_pieces_form_partition_of_unity_with_repeated_knots() {
    let knots = [q(0), q(0), q(0), q(1) / q(2), q(1), q(1), q(1)];
    let bases: Vec<_> = (0..4)
        .map(|i| bspline_basis(&knots, 2, i).unwrap())
        .collect();
    assert_eq!(
        bases[0].pieces()[0].polynomial,
        UniPolynomial::from_coefficients([q(1), q(-4), q(4)])
    );
    for x in [q(0), q(1) / q(4), q(1) / q(2), q(3) / q(4)] {
        assert_eq!(
            bases
                .iter()
                .map(|basis| basis.evaluate(&x).unwrap())
                .sum::<BigRational>(),
            q(1)
        );
    }
    let interior = q(1) / q(2);
    let polynomial_on = |x: &BigRational, basis: &Spline| {
        basis
            .pieces()
            .iter()
            .find(|p| &p.start <= x && x < &p.end)
            .map(|p| p.polynomial.clone())
            .unwrap_or_default()
    };
    for midpoint in [q(1) / q(4), q(3) / q(4)] {
        assert_eq!(
            bases
                .iter()
                .map(|b| polynomial_on(&midpoint, b))
                .sum::<UniPolynomial>(),
            UniPolynomial::one()
        );
    }
    for basis in &bases {
        let left = polynomial_on(&(q(1) / q(4)), basis);
        let right = polynomial_on(&(q(3) / q(4)), basis);
        assert_eq!(left.evaluate(&interior), right.evaluate(&interior));
        assert_eq!(
            left.derivative().evaluate(&interior),
            right.derivative().evaluate(&interior)
        );
    }
    for basis in bases {
        assert_eq!(basis.evaluate(&q(1)), Some(q(0)));
        assert_eq!(basis.evaluate(&q(-1)), Some(q(0)));
    }
    let empty = bspline_basis(&[q(0), q(0)], 0, 0).unwrap();
    assert!(empty.pieces().is_empty());
    assert_eq!(empty.evaluate(&q(0)), Some(q(0)));
}

#[test]
fn piecewise_conversion_preserves_half_open_and_closed_support() {
    let basis = bspline_basis(&[q(1), q(2)], 0, 0).unwrap();
    let spline = cubic_spline(&[(q(1), q(2)), (q(2), q(4))], CubicSplineBoundary::Natural).unwrap();
    let x = Symbol::new("x");
    for spline in [basis, spline] {
        let piecewise = spline.to_piecewise(&x).unwrap();
        for input in [q(0), q(1), q(3) / q(2), q(2), q(3)] {
            let substitution = HashMap::from([(Expr::from(&x), Expr::from(input.clone()))]);
            let branches = piecewise.branches().iter().map(|branch| {
                let Predicate::NonNegative(test) = &branch.condition else {
                    unreachable!()
                };
                (
                    substitute(&branch.value, &substitution).unwrap(),
                    Predicate::nonnegative(substitute(test, &substitution).unwrap()),
                )
            });
            let specialized = Piecewise::new(branches, piecewise.default().cloned()).unwrap();
            let value = match specialized.evaluate(&Assumptions::new()) {
                PiecewiseEvaluation::Selected { value, .. } => {
                    Some(value.as_rational().unwrap().clone())
                }
                PiecewiseEvaluation::Undefined { .. } => None,
                result => panic!("expected a decided numeric spline value, got {result:?}"),
            };
            assert_eq!(value, spline.evaluate(&input));
        }
    }
}

#[test]
fn natural_spline_interpolates_and_matches_two_derivatives_at_join() {
    let points = [(q(0), q(0)), (q(1), q(1)), (q(2), q(0))];
    let spline = cubic_spline(&points, CubicSplineBoundary::Natural).unwrap();
    for (x, y) in points {
        assert_eq!(spline.evaluate(&x), Some(y));
    }
    let left = &spline.pieces()[0].polynomial;
    let right = &spline.pieces()[1].polynomial;
    assert_eq!(left.degree(), Some(3));
    assert_eq!(
        left.derivative().evaluate(&q(1)),
        right.derivative().evaluate(&q(1))
    );
    assert_eq!(left.derivative().derivative().evaluate(&q(1)), q(-3));
    assert_eq!(right.derivative().derivative().evaluate(&q(1)), q(-3));
    assert_eq!(left.derivative().derivative().evaluate(&q(0)), q(0));
    assert_eq!(right.derivative().derivative().evaluate(&q(2)), q(0));
}

#[test]
fn clamped_spline_recovers_cubic_from_two_nodes_and_endpoint_slopes() {
    let spline = cubic_spline(
        &[(q(0), q(0)), (q(2), q(8))],
        CubicSplineBoundary::Clamped {
            left: q(0),
            right: q(12),
        },
    )
    .unwrap();
    assert_eq!(
        spline.pieces()[0].polynomial,
        UniPolynomial::monomial(3, q(1))
    );
}

#[test]
fn not_a_knot_recovers_two_cubics_on_nonuniform_nodes() {
    let points = [
        (q(0), q(0)),
        (q(1) / q(2), q(0)),
        (q(2), q(0)),
        (q(3), q(1)),
        (q(5), q(27)),
    ];
    let spline = cubic_spline(&points, CubicSplineBoundary::NotAKnot).unwrap();
    let right = UniPolynomial::from_coefficients([q(-8), q(12), q(-6), q(1)]);
    for piece in &spline.pieces()[..2] {
        assert!(piece.polynomial.is_zero());
    }
    for piece in &spline.pieces()[2..] {
        assert_eq!(piece.polynomial, right);
    }
}

#[test]
fn invalid_knots_indices_and_boundary_data_are_rejected() {
    assert_eq!(
        bspline_basis(&[q(0), q(1)], usize::MAX, 0),
        Err(SplineError::TooFewKnots {
            degree: usize::MAX,
            count: 2
        })
    );
    assert_eq!(
        bspline_basis(&[q(0), q(1)], 0, 1),
        Err(SplineError::BasisIndexOutOfBounds { index: 1, count: 1 })
    );
    assert_eq!(
        bspline_basis(&[q(1), q(0)], 0, 0),
        Err(SplineError::DecreasingKnot { index: 1 })
    );
    assert_eq!(
        cubic_spline(&[(q(0), q(0)), (q(0), q(1))], CubicSplineBoundary::Natural),
        Err(SplineError::NonIncreasingNode { index: 1 })
    );
    assert_eq!(
        cubic_spline(
            &[(q(0), q(0)), (q(1), q(1)), (q(2), q(2))],
            CubicSplineBoundary::NotAKnot
        ),
        Err(SplineError::TooFewDataPoints {
            count: 3,
            required: 4
        })
    );
}
