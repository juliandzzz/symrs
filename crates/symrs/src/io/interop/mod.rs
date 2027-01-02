//! In-memory exchange with polyhedral tools and numerical optimizers.
//! No solver is invoked and imported solutions are not certificates.

mod integer;
mod solver;

pub use integer::{
    export_fplll, export_normaliz, export_polymake, parse_fplll, parse_normaliz, parse_polymake,
};
pub use solver::{SolverProblem, SolverSolution};

#[cfg(test)]
mod tests;
