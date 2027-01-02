//! Exact support functions of small EFT spectral grids (unit mass gap).

use num_rational::BigRational;

use super::{
    ParametricLp, ParametricLpDomain, ParametricLpLimits, ParametricLpOutcome, solve_parametric_lp,
};
use crate::{Expr, Polynomial, RationalFunction, Symbol, parse_expr, real_roots};

#[test]
fn o4_forward_support_switches_from_t0_to_a1_at_four_thirds() {
    let problem = forward_support(&Expr::rational(1, 2).unwrap(), &Expr::symbol("alpha"));

    assert_switch(
        &problem,
        "alpha",
        (1, 2),
        "3*alpha - 4",
        [(&[1], "1/5*(3-alpha)"), (&[2], "alpha-1")],
    );
}

#[test]
fn forward_tangent_switches_from_a1_to_t0_at_irrational_flavor_count() {
    let h = parse_expr("2*n^-1").unwrap();
    // At this slope the T0 support is stationary in inverse mass squared at x=1.
    // Its tie with A1 requires h² - 5h + 2 = 0, i.e. N* = (5 + √17)/2.
    let tangent = (1 + &h).div(&(2 * (1 - &h))).unwrap();
    let problem = forward_support(&h, &tangent);

    assert_switch(
        &problem,
        "n",
        (4, 5),
        "n^2 - 5*n + 2",
        [(&[2], "(6-n)*(2*(n-2))^-1"), (&[1], "(n+2)*(2*(3*n-2))^-1")],
    );
}

fn forward_support(h: &Expr, alpha: &Expr) -> ParametricLp {
    // S0, T0, A1 at x=1 each obey crossing through k=4. Fix G=b20+b21=1
    // and maximize -(b30 + α b40), keeping the flavor factors in the measure.
    let normalization = vec![Expr::integer(1), 3 - h, Expr::integer(1)];
    let objective = [-1 - alpha, 1 + h - alpha * (1 - h), alpha - 1];
    ParametricLp::from_expressions(&[normalization], &[Expr::integer(1)], &objective).unwrap()
}

#[test]
fn scalar_quartic_crossing_switches_the_spin_four_mass_with_dimension() {
    // D=d-2. At (J,r)=(2,1),(4,1),(4,1/2), the null scales as r²,
    // whereas h=-g3/g2 scales as r. The spin-two null is normalized to -1.
    let a = parse_expr("5 + 8*(d-2)^-1").unwrap();
    let b = parse_expr("13 + 48*(d-2)^-1").unwrap();
    let k = parse_expr("6*(d+1)*(d+4)*((d-1)*d)^-1").unwrap();
    let problem = ParametricLp::from_expressions(
        &[
            vec![Expr::integer(1); 3],
            vec![
                Expr::integer(-1),
                k.clone(),
                k * Expr::rational(1, 4).unwrap(),
            ],
        ],
        &[Expr::integer(1), Expr::integer(0)],
        &[a, b.clone(), b * Expr::rational(1, 2).unwrap()],
    )
    .unwrap();

    // Eliminating the weights gives (K A + 2 B)/(K + 4) and (K A + B)/(K + 1).
    assert_switch(
        &problem,
        "d",
        (4, 8),
        "19*d^2 - 102*d - 112",
        [
            (
                &[0, 2],
                "(28*d^3 + 78*d^2 + 8*d - 24)*((d-2)*(5*d^2 + 13*d + 12))^-1",
            ),
            (&[0, 1], "(43*d^2 + 18*d - 16)*((d-2)*(7*d + 8))^-1"),
        ],
    );
}

fn assert_switch(
    problem: &ParametricLp,
    parameter: &str,
    (lower, upper): (i64, i64),
    crossing: &str,
    branches: [(&[usize], &str); 2],
) {
    let domain = ParametricLpDomain {
        lower: Some(BigRational::from_integer(lower.into())),
        upper: Some(BigRational::from_integer(upper.into())),
        lower_closed: false,
        upper_closed: false,
    };
    let solution = solve_parametric_lp(
        problem,
        &Symbol::new(parameter),
        domain,
        ParametricLpLimits::default(),
    )
    .unwrap();
    assert!(solution.poles.is_empty());
    let [left, tie, right] = solution.chambers.as_slice() else {
        panic!("expected one support switch, got {:?}", solution.chambers);
    };
    assert!(!left.is_point && tie.is_point && !right.is_point);
    let polynomial = Polynomial::from_expr(&parse_expr(crossing).unwrap()).unwrap();
    let critical = real_roots(&polynomial).unwrap().pop().unwrap();
    for bound in [&left.upper, &tie.lower, &tie.upper, &right.lower] {
        let value = bound.as_ref().unwrap();
        value.verify_certificate().unwrap();
        assert!(value.equals(&critical).unwrap());
    }
    let [left, tie, right] = [left, tie, right].map(|chamber| {
        let ParametricLpOutcome::Optimal(certificate) = &chamber.outcome else {
            panic!("expected optimal support, got {:?}", chamber.outcome);
        };
        certificate.as_ref()
    });
    for (certificate, (active, formula)) in [left, right].into_iter().zip(branches) {
        let support: Vec<_> = certificate
            .primal
            .iter()
            .enumerate()
            .filter_map(|(j, weight)| (!weight.is_zero()).then_some(j))
            .collect();
        assert_eq!(support, active);
        let expected =
            RationalFunction::from_expr_algebraic(&parse_expr(formula).unwrap()).unwrap();
        assert_eq!(certificate.objective, expected);
    }
    // At the tie either basis can be returned, so compare values only at the root.
    let gap = tie.objective.sub(&left.objective).unwrap();
    assert!(
        gap.is_zero()
            || real_roots(gap.numerator())
                .unwrap()
                .iter()
                .any(|root| root.equals(&critical).unwrap())
    );
}

#[test]
fn full_quartic_crossing_grid_has_three_mass_transitions_for_d_above_four() {
    // The 8×8 scalar spectral grid, normalized Gegenbauer Casimir C and D=d-2.
    // Multiply the null row by the common positive 2(D+1)(D+2).
    let rf = |s: &str| RationalFunction::from_expr_algebraic(&parse_expr(s).unwrap()).unwrap();
    let mut null = Vec::new();
    let mut costs = Vec::new();
    for j in (0..=14).step_by(2) {
        let casimir = format!("({j}*({j}+d-3))");
        for k in 1..=8 {
            null.push(rf(&format!("{casimir}*(2*{casimir}-5*(d-2)-6)*{k}^2*1/64")));
            costs.push(rf(&format!("(4*{casimir}-3*(d-2))*{k}*(8*(d-2))^-1")));
        }
    }
    let problem = ParametricLp::new(
        vec![vec![RationalFunction::one(); 64], null],
        vec![RationalFunction::one(), RationalFunction::zero()],
        costs,
    );
    let domain = ParametricLpDomain {
        lower: Some(BigRational::from_integer(4.into())),
        ..Default::default()
    };
    let solution = solve_parametric_lp(
        &problem,
        &Symbol::new("d"),
        domain,
        ParametricLpLimits::default(),
    )
    .unwrap();
    assert!(solution.poles.is_empty());
    assert_eq!(solution.chambers.len(), 7);
    for (i, k) in (5..=8).enumerate() {
        let ParametricLpOutcome::Optimal(cert) = &solution.chambers[2 * i].outcome else {
            panic!("expected a finite support")
        };
        // J=2 at r=1, J=4 at r=k/8. Compare against direct two-mass elimination.
        assert_eq!(cert.basis, [15, 15 + k]);
        let weight = rf(&format!("6*(d+1)*(d+4)*{k}^2*(64*d*(d-1))^-1"));
        let a = rf("5+8*(d-2)^-1");
        let b = rf(&format!("(13+48*(d-2)^-1)*{k}*1/8"));
        let expected = weight
            .mul(&a)
            .unwrap()
            .add(&b)
            .unwrap()
            .div(&weight.add(&RationalFunction::one()).unwrap())
            .unwrap();
        assert_eq!(cert.objective, expected);
        if i > 0 {
            let tie = &solution.chambers[2 * i - 1];
            assert!(tie.is_point);
            let crossing = rf(&format!(
                "6*(d+1)*(d+4)*(8*(5*d-2)*{}-(13*d+22)*{})+64*d*(d-1)*(13*d+22)",
                2 * k - 1,
                k * (k - 1)
            ));
            assert!(
                real_roots(crossing.numerator())
                    .unwrap()
                    .iter()
                    .any(|r| r.equals(tie.lower.as_ref().unwrap()).unwrap())
            );
        }
    }
}

#[test]
fn order_eight_two_mass_basis_holds_beyond_the_last_algebraic_wall() {
    // RREF crossing nulls in the normalized Gegenbauer Taylor coefficients.
    let nulls: &[&[&str]] = &[
        &["0", "1", "-2/3"],
        &["0", "1", "-3/2", "1"],
        &["0", "1", "-4/5", "3/5", "-2/5"],
        &["0", "1", "0", "-2", "3", "-2"],
        &["0", "0", "1", "-12/5", "3", "-2"],
        &["0", "1", "0", "5/7", "-16/7", "3", "-2"],
        &["0", "0", "1", "0", "-2", "3", "-2"],
    ];
    let rf = |s: &str| RationalFunction::from_expr_algebraic(&parse_expr(s).unwrap()).unwrap();
    let mut matrix = vec![Vec::new(); 8];
    let mut objective = Vec::new();
    for j in (0..=12).step_by(2) {
        let casimir = format!("({j}*({j}+D-1))");
        let mut taylor = vec![RationalFunction::one()];
        for q in 0..6 {
            let ratio = rf(&format!(
                "2*({casimir}-{q}*(D+{q}-1))*(({q}+1)*(D+2*{q}))^-1"
            ));
            taylor.push(taylor[q].mul(&ratio).unwrap());
        }
        for mass in [1, 2] {
            matrix[0].push(RationalFunction::one());
            objective.push(rf(&format!("(4*{casimir}-3*D)*1/{mass}")));
            for (row, null) in matrix[1..].iter_mut().zip(nulls) {
                let mut value = RationalFunction::zero();
                for (weight, coefficient) in null.iter().zip(&taylor) {
                    value = value.add(&coefficient.mul(&rf(weight)).unwrap()).unwrap();
                }
                for q in 0..null.len() - 1 {
                    value = value.mul(&rf(&format!("(D+2*{q})*1/{mass}"))).unwrap();
                }
                row.push(value);
            }
        }
    }
    let mut rhs = vec![RationalFunction::zero(); 8];
    rhs[0] = RationalFunction::one();
    let problem = ParametricLp::new(matrix, rhs, objective);
    let basis = [2, 4, 6, 8, 10, 12, 5, 7];
    for (lower, expected) in [(5, true), (4, false)] {
        let domain = super::RealFormula::atom(
            rf(&format!("D-{lower}")).to_polynomial().unwrap(),
            super::RelationOp::Ge,
        );
        let cert = super::certify_parametric_basis(
            &problem,
            &basis,
            Some(&domain),
            ParametricLpLimits::default(),
        )
        .unwrap();
        assert_eq!(cert.certified, Some(expected));
    }
}
