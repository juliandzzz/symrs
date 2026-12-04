//! Hindley–Milner inference and independent checking of simply typed proofs.

mod hm;
mod stlc;

pub use hm::{
    ConstraintReason, HmEnvironment, HmExpr, HmInference, HmSubstitution, HmType, Scheme,
    TypeConstraint, TypeVariable, infer_hm,
};
pub use stlc::{StlcContext, StlcTerm, StlcType, check_stlc, stlc_type};

#[cfg(test)]
mod tests;
