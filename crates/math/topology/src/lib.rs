//! Computational algebraic topology, persistent homology, discrete Morse theory, and homological algebra.
//!
//! The exact integral routines use Smith normal forms, not numerical rank
//! estimates. Boundary matrices have target cells as rows and source cells as
//! columns.
//!
//! ```
//! use num_bigint::BigInt;
//! use symrs_topology::{Result, homology::integer_homology, prelude::*};
//!
//! # fn main() -> Result<()> {
//! let projective_plane = SimplicialComplex::real_projective_plane()?;
//! let chains = projective_plane.cellular_chains()?;
//! let first = integer_homology(&chains, 1)?;
//! assert_eq!(first.betti(), 0);
//! assert_eq!(first.torsion(), &[BigInt::from(2)]);
//! # Ok(())
//! # }
//! ```

pub mod complex;
pub mod field;
pub mod fundamental_group;
pub mod homological;
pub mod homology;
pub mod knots;
pub mod morse;
pub mod persistence;
pub mod prelude;
pub mod steenrod;

mod error;
mod matrix;

pub use error::TopologyError;

pub type Result<T> = std::result::Result<T, TopologyError>;
