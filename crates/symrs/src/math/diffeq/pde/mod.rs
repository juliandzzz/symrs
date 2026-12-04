//! Exact symbolic analysis of scalar PDEs in two independent variables.

mod analysis;

mod characteristics;
mod determining;
pub mod hirota;
mod jet;
mod lie_symmetry;
pub mod noether;
mod separation;
mod similarity;
mod transport;

pub use analysis::PdeAnalysisError;
pub use characteristics::{CharacteristicCurves, CharacteristicSolution, CharacteristicSystem};
pub use determining::polynomial_point_symmetries;
pub use hirota::{ExponentialTerm, SolitonEquation, SolitonError, hirota_d};
pub use jet::{JetAxis, JetCoordinate, JetSpace, SolvedJetEquation};
pub use lie_symmetry::{LiePointSymmetry, LieProlongation};
pub use noether::{NoetherCurrent, noether_conservation_law};
pub use separation::{SeparablePde, SeparatedEquation, SeparatedMode};
pub use similarity::{SimilarityAnsatz, SimilarityReduction};
pub use transport::{
    FirstOrderPde, MAX_PDE_EXPRESSION_NODES, MAX_PDE_RATIONAL_BITS, PdeError, PdeInitialCondition,
    PdeResourceLimit, PdeSolution, PdeSolveOutcome, PdeUnsupported,
    solve_exponential_transport_pde, verify_first_order_pde_solution,
};

#[cfg(test)]
mod tests;
