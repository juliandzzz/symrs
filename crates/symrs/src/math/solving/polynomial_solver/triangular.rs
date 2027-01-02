//! Constant-initial chains shared by rational and toric solvers.

use std::collections::{BTreeSet, HashMap};

use symrs_algebra::Polynomial;
use symrs_core::{Cancelled, Symbol, check_cancelled};

pub(in crate::math::solving) struct Pivot {
    pub(in crate::math::solving) row: usize,
    pub(in crate::math::solving) column: usize,
    pub(in crate::math::solving) degree: u32,
}

/// Accept only chains with constant nonzero initials. Every specialization
/// then preserves degree, even over an algebraic extension of the base field.
pub(in crate::math::solving) fn polynomial_order(
    equations: &[Polynomial],
    variables: &[Symbol],
) -> Result<Option<Vec<Pivot>>, Cancelled> {
    if equations.len() != variables.len() || equations.is_empty() {
        return Ok(None);
    }
    let columns: HashMap<_, _> = variables.iter().zip(0..).collect();
    let mut unknowns = Vec::with_capacity(equations.len());
    for equation in equations {
        let mut active = BTreeSet::new();
        for (powers, _) in equation.terms() {
            check_cancelled()?;
            for (symbol, &power) in equation.variables().iter().zip(powers) {
                if power != 0 {
                    active.insert(columns[symbol]);
                }
            }
        }
        unknowns.push(active);
    }
    let Some(order) = super::super::pivot_order(unknowns)? else {
        return Ok(None);
    };
    let mut pivots = Vec::with_capacity(order.len());
    for (row, column) in order {
        check_cancelled()?;
        let equation = &equations[row];
        let axis = equation
            .variables()
            .binary_search(&variables[column])
            .expect("active pivot");
        let degree = equation
            .terms()
            .map(|(powers, _)| powers[axis])
            .max()
            .expect("active pivot");
        if equation.terms().any(|(powers, _)| {
            powers[axis] == degree && powers.iter().enumerate().any(|(i, &e)| i != axis && e != 0)
        }) {
            return Ok(None);
        }
        pivots.push(Pivot {
            row,
            column,
            degree,
        });
    }
    Ok(Some(pivots))
}

#[cfg(test)]
mod tests {
    use crate::math::solving::{
        equations::exact::solve_polynomial_equations,
        homotopy::{HomotopyLimits, polyhedral_homotopy},
    };
    use crate::{Expr, Polynomial, Symbol, parse_expr};
    use num_rational::BigRational;

    #[test]
    fn distance_chains_certify_all_fibers_in_declared_order() {
        for n in [4, 6, 8, 10] {
            for cubic in [false, true] {
                check_chain(n, cubic, "base");
            }
        }
        for variant in ["permute", "swap_linear", "shift", "scale_1_7", "spectator"] {
            check_chain(6, false, variant);
            for cubic in [false, true] {
                check_chain(10, cubic, variant);
            }
        }
    }

    #[test]
    fn triangular_fibers_distinguish_irrational_complex_and_degenerate_branches() {
        use crate::math::solving::polynomial_solver::PolynomialSolveError;
        use crate::math::solving::solve_polynomial_system;
        let variables = [Symbol::new("y"), Symbol::new("x")];
        let system =
            |rows: [&str; 2]| rows.map(|s| Polynomial::from_expr(&parse_expr(s).unwrap()).unwrap());
        let limits = HomotopyLimits::default().with_max_cell_candidates(0);
        let equations = system(["(y-x)^2+9", "x^2-2"]);
        let rational = solve_polynomial_system(&equations, &variables).unwrap();
        assert!(rational.solutions().is_empty());
        assert!(!rational.is_unit_ideal());
        let roots = polyhedral_homotopy(&equations, &variables, limits).unwrap();
        assert_eq!(roots.len(), 4);
        for (i, root) in roots.iter().enumerate() {
            let [y, x] = root.coordinates() else {
                panic!("two coordinates")
            };
            assert!(roots[..i].iter().all(|other| root.disjoint(other)));
            assert!(x.square().contains(
                &BigRational::from_integer(2.into()),
                &BigRational::default()
            ));
            assert!(y.sub(x).square().contains(
                &BigRational::from_integer((-9).into()),
                &BigRational::default()
            ));
        }
        for row in ["(y-x)^2", "y-x+1"] {
            let equations = system([row, "x^2-1"]);
            assert!(polyhedral_homotopy(&equations, &variables, limits).is_err());
            assert_eq!(
                solve_polynomial_system(&equations, &variables)
                    .unwrap()
                    .solutions()
                    .len(),
                2
            );
        }
        let equations = system(["x*y", "x^2-x"]);
        assert!(matches!(
            solve_polynomial_system(&equations, &variables),
            Err(PolynomialSolveError::NonZeroDimensional)
        ));
    }

    fn check_chain(n: usize, cubic: bool, variant: &str) {
        let offset = i32::from(variant == "shift");
        let mut equations = Vec::new();
        let mut points = vec![vec![]];
        for i in 0..n / 2 {
            let delta = |j: usize| {
                if j < 2 {
                    format!("(x{j}-{offset})")
                } else {
                    format!("(x{j}-x{})", j - 2)
                }
            };
            let dx = delta(2 * i);
            let dy = delta(2 * i + 1);
            let r = 1 << i;
            equations.push(format!("{dx}-{}", 3 * r));
            let steps = if i == 0 && cubic {
                equations.push(format!("({dy}-2)*({dy}-4)*({dy}+4)"));
                vec![-4, 2, 4]
            } else if i < 4 - usize::from(cubic) {
                equations.push(format!("{dx}^2+{dy}^2-{}", 25 * r * r));
                vec![-4 * r, 4 * r]
            } else {
                equations.push(format!("{dy}-1"));
                vec![1]
            };
            let mut next = Vec::new();
            for point in points {
                for step in &steps {
                    let mut row = point.clone();
                    let y = point.last().copied().unwrap_or(offset);
                    row.extend([offset + 3 * (2 * r - 1), y + step]);
                    next.push(row);
                }
            }
            points = next;
        }
        let mut order: Vec<_> = (0..n).collect();
        match variant {
            "swap_linear" => equations.swap(0, 2),
            "permute" if n == 6 => order = vec![5, 2, 3, 4, 0, 1],
            "permute" => {
                order.rotate_left(3);
                order.reverse();
            }
            "spectator" => {
                equations.push(format!("x{n}-11"));
                order.push(n);
                for row in &mut points {
                    row.push(11);
                }
            }
            _ => {}
        }
        let variables: Vec<_> = order.iter().map(|j| Symbol::new(format!("x{j}"))).collect();
        let mut expected: Vec<Vec<_>> = points
            .iter()
            .map(|point| {
                order
                    .iter()
                    .map(|&j| BigRational::from_integer(point[j].into()))
                    .collect()
            })
            .collect();
        expected.sort_unstable();
        let expressions: Vec<Expr> = equations
            .iter()
            .map(|s| {
                if variant == "scale_1_7" {
                    symrs_core::rat(1, 7).unwrap() * parse_expr(s).unwrap()
                } else {
                    parse_expr(s).unwrap()
                }
            })
            .collect();
        let polys: Vec<_> = expressions
            .iter()
            .map(|e| Polynomial::from_expr(e).unwrap())
            .collect();
        let exact = solve_polynomial_equations(&expressions, &variables).unwrap();
        assert_eq!(exact.statistics().groebner_computations, 0);
        assert_eq!(exact.solutions(), expected);
        let roots = polyhedral_homotopy(
            &polys,
            &variables,
            HomotopyLimits::default().with_max_cell_candidates(0),
        )
        .unwrap();
        assert_eq!(roots.len(), expected.len());
        for (i, root) in roots.iter().enumerate() {
            assert!(roots[..i].iter().all(|other| root.disjoint(other)));
            assert_eq!(root.coordinates().len(), variables.len());
            assert!(expected.iter().any(|point| {
                root.coordinates()
                    .iter()
                    .zip(point)
                    .all(|(z, q)| z.contains(q, &BigRational::default()))
            }));
        }
    }
}
