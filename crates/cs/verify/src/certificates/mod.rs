//! Exact proof objects and an independent checker for algebraic claims.

pub mod cover;
mod envelope;
mod export;
pub mod ideal;
mod sos;
mod sparse;
mod witness;
mod wz;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::RealAlgebraicError;
use symrs::math::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};
use thiserror::Error;

use crate::polynomial::{ExpansionError, PolynomialLimits, Work};

pub use envelope::{BallWitness, GramWitness, ProofWitness, WitnessKind};
pub use export::{ExportError, export_coq, export_isabelle, export_lean4};
pub use sos::{PositivstellensatzSosCertificate, WeightedSquare};
pub use sparse::{Rational, SparsePolynomial, SparseTerm};
pub use witness::{RealAlgebraicWitnessCertificate, WitnessValue};
pub use wz::{WzTelescopingCertificate, WzTelescopingKind};

/// Result of constructing or replaying a proof certificate.
pub type Result<T> = std::result::Result<T, CertificateError>;

/// A claim together with exact data sufficient to check it, not evidence that it passed.
#[derive(Clone, Debug)]
pub enum ProofCertificate {
    Nullstellensatz(NullstellensatzCertificate),
    PositivstellensatzSos(PositivstellensatzSosCertificate),
    WzTelescoping(Box<WzTelescopingCertificate>),
    RealAlgebraicWitness(RealAlgebraicWitnessCertificate),
}

/// A refutation of a common zero of the supplied generators, over any field extending `Q`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NullstellensatzCertificate {
    /// Pairs `(generator, cofactor)` for the exact identity `sum(cofactor * generator) = 1`.
    pub terms: Vec<(Polynomial, Polynomial)>,
}

/// The scope of a successfully replayed proof.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CertificateAudit {
    Nullstellensatz {
        generators: usize,
    },
    PositivstellensatzSos {
        inequalities: usize,
        equalities: usize,
    },
    WzTelescoping {
        kind: WzTelescopingKind,
        order: usize,
    },
    RealAlgebraicWitness {
        assignments: usize,
        constraints: usize,
    },
}

/// An invalid certificate or an exact replay that exceeded an arithmetic limit.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CertificateError {
    #[error(transparent)]
    Json(#[from] symrs::io::json::JsonError),
    #[error("invalid proof witness: {0}")]
    InvalidWitness(&'static str),
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("malformed sparse polynomial")]
    InvalidPolynomial,
    #[error("rational coefficient must be reduced with a positive denominator")]
    InvalidRational,
    #[error("the claimed polynomial or rational-function identity does not hold")]
    IdentityMismatch,
    #[error("constraint and multiplier counts differ")]
    ConstraintCount,
    #[error(
        "product multiplier indices must be strictly increasing, have length at least two, and reference supplied inequalities"
    )]
    InvalidProductIndex,
    #[error("square weights must be strictly positive")]
    NonPositiveSquareWeight,
    #[error("telescoping parameter and summation/integration index must differ")]
    IdenticalTelescopingVariables,
    #[error("telescoper needs a nonzero leading coefficient")]
    ZeroTelescoper,
    #[error("telescoper coefficient {0} depends on the summation/integration index")]
    IndexDependentCoefficient(usize),
    #[error("discrete shift ratios must be nonzero rational functions")]
    ZeroShiftRatio,
    #[error("the two telescoping ratios are incompatible")]
    IncompatibleRatios,
    #[error("the witness does not assign {0:?}")]
    MissingWitnessVariable(Symbol),
    #[error("the witness does not satisfy all constraints")]
    UnsatisfiedWitness,
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
    #[error(transparent)]
    AlgebraicRoot(#[from] RealAlgebraicError),
    #[error(transparent)]
    AlgebraicSign(#[from] GeometryError),
}

/// Replays the certificate from its exact data without running Gröbner, SDP,
/// creative telescoping, or CAD search.
///
/// # Errors
///
/// Returns an error for invalid exact inputs, a failed proof obligation, or
/// exhausted arithmetic limits.
pub fn verify_certificate(proof: &ProofCertificate) -> Result<CertificateAudit> {
    symrs_core::check_cancelled()?;
    let mut work = Work::new(PolynomialLimits::unbounded());
    match proof {
        ProofCertificate::Nullstellensatz(proof) => {
            proof.check(&mut work)?;
            Ok(CertificateAudit::Nullstellensatz {
                generators: proof.terms.len(),
            })
        }
        ProofCertificate::PositivstellensatzSos(proof) => {
            proof.check(&mut work)?;
            Ok(CertificateAudit::PositivstellensatzSos {
                inequalities: proof.inequalities.len(),
                equalities: proof.equalities.len(),
            })
        }
        ProofCertificate::WzTelescoping(proof) => {
            proof.check(&mut work)?;
            Ok(CertificateAudit::WzTelescoping {
                kind: proof.kind,
                order: proof.coefficients.len() - 1,
            })
        }
        ProofCertificate::RealAlgebraicWitness(proof) => {
            proof.check(&mut work)?;
            Ok(CertificateAudit::RealAlgebraicWitness {
                assignments: proof.assignments.len(),
                constraints: proof.constraints.len(),
            })
        }
    }
}

impl NullstellensatzCertificate {
    fn check(&self, work: &mut Work) -> Result<()> {
        let mut sum = Polynomial::zero();
        for (generator, cofactor) in &self.terms {
            symrs_core::check_cancelled()?;
            validate_polynomial(generator, work)?;
            validate_polynomial(cofactor, work)?;
            let term = work.mul(generator, cofactor)?;
            sum = work.add(&sum, &term)?;
        }
        if !work.sub(&sum, &Polynomial::one())?.is_zero() {
            return Err(CertificateError::IdentityMismatch);
        }
        Ok(())
    }
}

fn validate_polynomial(polynomial: &Polynomial, work: &mut Work) -> Result<()> {
    work.validate(polynomial)?;
    let variables = polynomial.variables();
    if variables.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(CertificateError::InvalidPolynomial);
    }
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        if powers.len() != variables.len() || coefficient.is_zero() {
            return Err(CertificateError::InvalidPolynomial);
        }
        validate_rational(coefficient)?;
    }
    Ok(())
}

fn validate_rational(value: &BigRational) -> Result<()> {
    if !value.denom().is_positive() || value.reduced().denom() != value.denom() {
        return Err(CertificateError::InvalidRational);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
