//! Exact oracles for coupled systems attaining the toric root bound.

use super::*;
use crate::math::solving::{
    RealSystemMethod, equations::exact::solve_polynomial_equations, solve_real_system,
};
use num_traits::Zero;

#[test]
fn symmetric_quadrics() {
    for (n, rhs, diagonal, exceptions) in
        [(2, 21, [3, -7], &[5][..]), (3, 65, [5, -13], &[11, -3][..])]
    {
        let names = symbols(n);
        let sum = names.join("+");
        let equations = names
            .iter()
            .map(|x| format!("{x}^2+{sum}-{x}-{rhs}/16"))
            .collect();
        let quarter = |a| (BigRational::new(a, 4.into()), q(0));
        let mut points = Vec::new();
        for a in diagonal {
            points.push(vec![quarter(a.into()); n]);
        }
        for i in 0..n {
            for &a in exceptions {
                let mut point = vec![quarter((4 - a).into()); n];
                point[i] = quarter(a.into());
                points.push(point);
            }
        }
        check(equations, &names, points);
    }
}

#[test]
fn dense_intersections() {
    for n in 3..=5 {
        dense_intersection(n, false, 1);
    }
}

#[test]
fn imaginary_dense_intersection() {
    dense_intersection(3, true, 1);
    dense_intersection(4, true, 3);
}

fn dense_intersection(n: usize, imaginary: bool, mixing: i32) {
    let names = symbols(n);
    let sum = names.join("+");
    let quadrics: Vec<_> = (0..n - 1)
        .map(|i| {
            let sign = if imaginary && i == 0 { "+" } else { "-" };
            format!("(({sum}+{})^2{sign}{})", names[i], 4_i32 << (2 * i))
        })
        .collect();
    let total = quadrics.join("+");
    let mut equations: Vec<_> = quadrics
        .iter()
        .map(|p| format!("{p}+{mixing}*({total})"))
        .collect();
    equations.push(format!("{sum}-1"));
    let count = 1 << (n - 1);
    let mut points = Vec::with_capacity(count);
    for signs in 0..count {
        let mut last = (q(1), q(0));
        let mut point = Vec::new();
        for i in 0..n - 1 {
            let y = if signs & (1 << i) == 0 { 2 } else { -2 } << i;
            let x = if imaginary && i == 0 {
                (q(-1), q(y))
            } else {
                (q(y - 1), q(0))
            };
            last.0 -= &x.0;
            last.1 -= &x.1;
            point.push(x);
        }
        point.push(last);
        points.push(point);
    }
    check(equations, &names, points);
}

fn symbols(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("x{i}")).collect()
}

fn check(equations: Vec<String>, names: &[String], points: Vec<Vec<(BigRational, BigRational)>>) {
    let vars: Vec<_> = names.iter().map(Symbol::new).collect();
    let exprs: Vec<_> = equations.iter().map(|s| parse_expr(s).unwrap()).collect();
    let polynomials: Vec<_> = exprs
        .iter()
        .map(|e| Polynomial::from_expr(e).unwrap())
        .collect();
    let limits = HomotopyLimits::default().with_max_cell_candidates(1);
    let roots = polyhedral_homotopy(&polynomials, &vars, limits).unwrap();
    assert_disjoint(&roots, points.len());
    for point in &points {
        assert_eq!(
            roots
                .iter()
                .filter(|root| root.coordinates().len() == point.len()
                    && root
                        .coordinates()
                        .iter()
                        .zip(point)
                        .all(|(c, (x, y))| c.contains(x, y)))
                .count(),
            1,
            "{point:?}"
        );
    }

    let mut expected: Vec<Vec<_>> = points
        .into_iter()
        .filter(|point| point.iter().all(|(_, y)| y.is_zero()))
        .map(|point| point.into_iter().map(|(x, _)| x).collect())
        .collect();
    expected.sort_unstable();
    let rational = solve_polynomial_equations(&exprs, &vars).unwrap();
    assert_eq!(rational.solutions(), expected);
    let real = solve_real_system(&polynomials, &vars, RealSystemMethod::Auto).unwrap();
    assert_eq!(real.len(), expected.len());
    for point in expected {
        assert_eq!(
            real.iter()
                .filter(|row| row.iter().zip(&point).all(|(z, x)| z
                    .compare_rational_with_limits(x, Default::default())
                    .unwrap()
                    .is_eq()))
                .count(),
            1
        );
    }
}
