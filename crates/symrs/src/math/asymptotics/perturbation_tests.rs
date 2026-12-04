use super::*;
use symrs_core::{int, sym};

#[test]
fn regular_root_recurrence_and_degeneracy() {
    let [y, eps] = ["y", "eps"].map(Symbol::new);
    let square = sym("y").pow_i64(2).unwrap();
    let equation = &square - sym("eps") - 1;
    let coefficients = regular_algebraic_perturbation(&equation, &y, &eps, &int(1), 3).unwrap();
    assert_eq!(
        coefficients,
        [
            int(1),
            Expr::rational(1, 2).unwrap(),
            Expr::rational(-1, 8).unwrap(),
            Expr::rational(1, 16).unwrap()
        ]
    );
    let singular = square - sym("eps");
    assert!(matches!(
        regular_algebraic_perturbation(&singular, &y, &eps, &int(0), 2),
        Err(AsymptoticsError::Degenerate(_))
    ));
}

#[test]
fn nonlinear_ode_reuses_the_operator_and_checks_candidates() {
    let [x, eps, y, dy] = ["x", "eps", "y", "dy"].map(Symbol::new);
    let residual = sym("dy") - sym("y").pow_i64(2).unwrap();
    let problem = RegularOdeProblem {
        residual: &residual,
        independent: &x,
        epsilon: &eps,
        coordinates: &[y, dy],
        initial_point: &int(0),
        initial_values: &[sym("eps")],
    };
    // y'=y^2, y(0)=eps has y=eps/(1-eps*x).
    let expected = [int(0), int(1), sym("x"), sym("x").pow_i64(2).unwrap()];
    let mut next = expected[1..].iter();
    let result = regular_ode_perturbation(&problem, &int(0), 3, |operator, _, _| {
        assert_eq!(operator, &[int(0), int(1)]);
        Ok(next.next().unwrap().clone())
    })
    .unwrap();
    assert_eq!(result, expected);
    for invalid in [int(0), int(1) + sym("x")] {
        assert!(matches!(
            regular_ode_perturbation(&problem, &int(0), 1, |_, _, _| Ok(invalid.clone())),
            Err(AsymptoticsError::Unverified(_))
        ));
    }
}

#[test]
fn newton_polygon_includes_collinear_terms_and_all_signs() {
    let eps = sym("eps");
    let y = sym("y");
    let y2 = y.pow_i64(2).unwrap();
    let negative_face =
        &y2 + &eps * y.pow_i64(4).unwrap() + eps.pow_i64(2).unwrap() * y.pow_i64(6).unwrap();
    let above_hull = &eps * y.pow_i64(3).unwrap() + &eps * &y2;
    let equation = &negative_face + &eps + &y + above_hull;
    let balances = dominant_balances(&equation, &weights([("eps", 1, 0), ("y", 0, 1)])).unwrap();
    let [negative, horizontal, positive] = balances.as_slice() else {
        panic!("expected three faces");
    };
    assert_eq!(
        negative.scale_power,
        BigRational::new((-1).into(), 2.into())
    );
    assert_eq!(negative.leading, negative_face);
    assert_eq!(horizontal.scale_power, q(0));
    assert_eq!(horizontal.leading, &y + y2);
    assert_eq!(positive.scale_power, q(1));
    assert_eq!(positive.leading, eps + y);
}

#[test]
fn algebraic_cubic_has_unit_epsilon_amplitude_in_its_leading_forms() {
    let [x, eps] = ["x", "eps"].map(Symbol::new);
    let x3 = sym("x").pow_i64(3).unwrap();
    let equation = sym("eps") * &x3 + sym("x") - 1;
    let balances = algebraic_dominant_balances(&equation, &x, &eps).unwrap();
    assert_eq!(balances.len(), 2);
    let negative = BigRational::new((-1).into(), 2.into());
    assert_eq!(
        balances[0],
        DominantBalance {
            scale_power: negative.clone(),
            epsilon_power: negative,
            leading: x3 + sym("x")
        }
    );
    assert_eq!(
        balances[1],
        DominantBalance {
            scale_power: q(0),
            epsilon_power: q(0),
            leading: sym("x") - 1
        }
    );
}

#[test]
fn spatial_derivative_weights_recover_the_boundary_layer_scale() {
    let leading = sym("eps") * sym("yxx") + sym("yx");
    let equation = &leading + sym("y");
    let w = weights([("eps", 1, 0), ("yxx", 0, -2), ("yx", 0, -1)]);
    let balances = dominant_balances(&equation, &w).unwrap();
    assert_eq!(balances[1].scale_power, q(1));
    assert_eq!(balances[1].epsilon_power, q(-1));
    assert_eq!(balances[1].leading, leading);
}

#[test]
fn fredholm_pairings_preserve_order_and_symbolic_conditions() {
    let x = Symbol::new("x");
    let pairings = fredholm_pairings(
        &[sym("x"), sym("a")],
        &[int(1), sym("x")],
        &x,
        (&q(-1), &q(1)),
    )
    .unwrap();
    assert_eq!(
        pairings,
        [
            vec![int(0), Expr::rational(2, 3).unwrap()],
            vec![sym("a") * 2, int(0)]
        ]
    );
}

fn weights(
    input: impl IntoIterator<Item = (&'static str, i64, i64)>,
) -> BTreeMap<Symbol, NewtonWeight> {
    input
        .into_iter()
        .map(|(name, offset, slope)| {
            (
                Symbol::new(name),
                NewtonWeight {
                    offset: q(offset),
                    slope: q(slope),
                },
            )
        })
        .collect()
}

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}
