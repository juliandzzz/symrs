//! Symbolic equation solving over exact domains.

pub mod convex;
pub mod ilp;
pub mod linear_program;
pub mod polyhedra;
pub mod polynomial_solver;
pub mod rational_inequalities;
pub mod real_algebraic;
pub mod real_geometry;
pub mod real_polynomial_solver;
pub mod real_rur;
pub mod transcendental_solver;
pub mod tropical;
pub mod zero_dimensional_solver;

pub use polynomial_solver::{solve_polynomial_system, solve_polynomial_system_with_limits};
pub use rational_inequalities::solve_rational_inequalities;
pub use real_algebraic::certified_real_algebraic;
pub use real_polynomial_solver::solve_real_polynomial_system;
pub use real_rur::solve_real_polynomial_system_rur;
pub use transcendental_solver::solve_transcendental;
pub use zero_dimensional_solver::solve_zero_dimensional_real_system;
