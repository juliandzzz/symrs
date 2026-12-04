//! Spinor-helicity algebra and Berends-Giele off-shell current recursion for tree amplitudes.

mod berends_giele;
mod bracket;
mod ddm;
mod field;
mod kinematics;

pub use berends_giele::{
    Helicity, gluon_amplitude, gluon_gauge_invariant, quark_gluon_amplitude, reduced_polarization,
};
pub use bracket::{
    AngleBracket, BracketError, BracketPolynomial, ParkeTaylorAmplitude, SquareBracket,
    angle_square_chain, mandelstam, parke_taylor, square_angle_chain,
};
pub use ddm::{DdmColorMetric, DdmError};
pub use field::{ComplexField, RationalField, SpinorField};
pub use kinematics::{Bispinor, SpinorError, SpinorKinematics, SpinorPair};
