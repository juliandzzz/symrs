//! String theory symbolic computation crate for `SymRS`.
//!
//! Organizes exact symbolic engines for:
//! - [`cft`]: 2D CFT/VOA local fields, normal-ordered products, composite OPEs, and worldsheet BRST cohomology.
//! - [`amplitudes`]: KLT double copy, motivic MZV / single-valued projection, and genus-1 modular/elliptic forms & MGFs.
//! - [`sugra`]: Arbitrary-$D$ ($D=10,11$) Clifford/Gamma algebra, Fierz identities, pure spinors, $t_8 t_8 R^4$, and T/S-dualities.
//! - [`geometry`]: Reflexive lattice polytopes, toric Calabi-Yau invariants, Picard-Fuchs periods, and Gopakumar-Vafa invariants.
//! - [`anomaly`]: 6D/10D Green-Schwarz anomaly polynomials, quartic trace reductions, and $SO(32)$ / $E_8 \times E_8$ cancellation.
//! - [`bootstrap`]: Arbitrary-$d$ conformal blocks, crossing functionals, Mellin Witten amplitudes, AdS Fefferman-Graham expansion, and PMP-SDP.

pub mod amplitudes;
pub mod anomaly;
pub mod bootstrap;
pub mod cft;
pub mod geometry;
pub mod sugra;
