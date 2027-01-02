//! Symbolic equation solving over exact domains.

use std::collections::{BTreeSet, VecDeque};
use symrs_core::{Cancelled, check_cancelled};

pub mod convex;
pub mod diophantine;
pub mod equations;
pub mod homotopy;
pub mod ilp;
pub mod linear_program;
pub mod parametric_lp;
pub mod polyhedra;
pub mod polynomial_solver;
pub use equations::rational_inequalities;
pub mod real_algebraic;
pub mod real_geometry;
pub mod real_rur;
pub mod transcendental_solver;
pub mod tropical;

pub use equations::roots::{RealSystemMethod, solve_real_system};
pub use polynomial_solver::{real_polynomial_solver, zero_dimensional_solver};
pub use polynomial_solver::{solve_polynomial_system, solve_polynomial_system_with_limits};
pub use rational_inequalities::solve_rational_inequalities;
pub use real_algebraic::certified_real_algebraic;
pub use real_rur::{
    RurOptions, algebraic_roots, solve_algebraic_system, solve_rur, solve_rur_with,
};
pub use transcendental_solver::{
    TranscendentalLimits, TranscendentalSolveOptions, solve_transcendental,
    solve_transcendental_with, solveset,
};

/// Peel single-unknown rows. Two forced rows for the same pivot preclude
/// a square triangular ordering, just as a cycle does.
fn pivot_order(
    mut unknowns: Vec<BTreeSet<usize>>,
) -> Result<Option<Vec<(usize, usize)>>, Cancelled> {
    let mut dependents = vec![Vec::new(); unknowns.len()];
    let mut ready = VecDeque::new();
    for (row, pending) in unknowns.iter().enumerate() {
        check_cancelled()?;
        for &column in pending {
            dependents[column].push(row);
        }
        if pending.len() == 1 {
            ready.push_back(row);
        }
    }
    let mut order = Vec::with_capacity(unknowns.len());
    while let Some(row) = ready.pop_front() {
        check_cancelled()?;
        let Some(&column) = unknowns[row].first() else {
            return Ok(None);
        };
        order.push((row, column));
        for &dependent in &dependents[column] {
            check_cancelled()?;
            unknowns[dependent].remove(&column);
            if unknowns[dependent].len() == 1 {
                ready.push_back(dependent);
            }
        }
    }
    Ok((order.len() == unknowns.len()).then_some(order))
}
