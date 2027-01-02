//! Version 1 exchanges exact proof data, never a trusted pass/fail flag.

mod ball;
mod lean;
mod native;

use symrs::Symbol;
use symrs::io::json::{Json, JsonCodec};
use symrs::math::real_geometry::{CadLimits, sos::SosCertificate};

use super::{
    CertificateError, PositivstellensatzSosCertificate, ProofCertificate, Rational, Result,
    SparsePolynomial, WzTelescopingCertificate, cover::CellCover, ideal::IdealWitness,
    sparse::variable_slots, validate_rational,
};
use crate::polynomial::{PolynomialLimits, Work};

pub use ball::BallWitness;

/// A self-contained mathematical claim. Check the variables and the statement
/// against the caller’s intended problem: replay proves only what is encoded.
#[derive(Clone, Debug, PartialEq)]
pub struct ProofWitness {
    /// Slots are zero based. Names identify variables, never Lean source identifiers.
    pub variables: Vec<Symbol>,
    pub claim: WitnessKind,
}

/// Exact proof obligations available in the version-1 interchange format.
#[derive(Clone, Debug, PartialEq)]
pub enum WitnessKind {
    Ideal(IdealWitness),
    CellCover(CellCover),
    Sos(PositivstellensatzSosCertificate),
    Gram(GramWitness),
    Ball(BallWitness),
    Telescoping(Box<WzTelescopingCertificate>),
}

/// The exact identity `target = zᵀ Q z` and the separate obligation `Q ⪰ 0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GramWitness {
    pub target: SparsePolynomial,
    /// Monomial exponent vectors, in witness variable order.
    pub basis: Vec<Vec<u32>>,
    /// Full symmetric matrix; replay checks both triangles, including zero pivots.
    pub matrix: Vec<Vec<Rational>>,
}

impl ProofWitness {
    pub const VERSION: u32 = 1;

    /// Recompute the exact obligations, without calling a solver or trusting a cached flag.
    pub fn verify(&self) -> Result<()> {
        symrs_core::check_cancelled()?;
        variable_slots(&self.variables)?;
        let variables = &self.variables;
        let mut work = Work::new(PolynomialLimits::unbounded());
        match &self.claim {
            WitnessKind::Ideal(proof) => proof.verify(variables),
            WitnessKind::CellCover(proof) => proof.verify(variables),
            WitnessKind::Sos(proof) => {
                native::check_sos_symbols(proof, variables)?;
                proof.check(&mut work)
            }
            WitnessKind::Gram(proof) => proof.factor(variables)?.check(&mut work),
            WitnessKind::Ball(proof) => proof.verify(variables.len()),
            WitnessKind::Telescoping(proof) => {
                native::check_ore_symbols(proof, variables)?;
                proof.check(&mut work)
            }
        }
    }

    /// Encode verified data as canonical sparse JSON, with exact integer numerals.
    pub fn to_json(&self) -> Result<String> {
        self.verify()?;
        let variables = &self.variables;
        let names: Vec<_> = variables.iter().map(|s| s.name().to_owned()).collect();
        let (kind, payload) = match &self.claim {
            WitnessKind::Ideal(p) => ("ideal", p.to_json_value()),
            WitnessKind::CellCover(p) => ("cover", p.to_json_value()),
            WitnessKind::Ball(p) => ("ball", p.to_json_value()),
            WitnessKind::Gram(p) => (
                "gram",
                Json::object([
                    ("basis", p.basis.to_json_value()),
                    ("matrix", p.matrix.to_json_value()),
                    ("target", p.target.to_json_value()),
                ]),
            ),
            WitnessKind::Sos(p) => ("sos", native::encode_sos(p, variables)?),
            WitnessKind::Telescoping(p) => ("ore", native::encode_ore(p, variables)?),
        };
        Ok(Json::object([
            ("version", Self::VERSION.to_json_value()),
            ("variables", names.to_json_value()),
            ("kind", Json::String(kind.into())),
            ("payload", payload),
        ])
        .stringify()?)
    }

    /// Parse a closed schema and independently verify every imported witness.
    pub fn from_json(text: &str) -> Result<Self> {
        let doc = Json::parse(text)?;
        let [version, names, kind, payload] =
            doc.fields(["version", "variables", "kind", "payload"])?;
        if u32::from_json_value(version)? != Self::VERSION {
            return Err(CertificateError::InvalidWitness("unsupported version"));
        }
        let variables: Vec<_> = Vec::<String>::from_json_value(names)?
            .into_iter()
            .map(Symbol::new)
            .collect();
        variable_slots(&variables)?;
        let claim = match kind.as_str()? {
            "ideal" => WitnessKind::Ideal(IdealWitness::from_json_value(payload)?),
            "cover" => WitnessKind::CellCover(CellCover::from_json_value(payload)?),
            "ball" => WitnessKind::Ball(BallWitness::decode(payload)?),
            "gram" => {
                let [basis, matrix, target] = payload.fields(["basis", "matrix", "target"])?;
                WitnessKind::Gram(GramWitness {
                    basis: Vec::from_json_value(basis)?,
                    matrix: Vec::from_json_value(matrix)?,
                    target: SparsePolynomial::from_json_value(target)?,
                })
            }
            "sos" => WitnessKind::Sos(native::decode_sos(payload, &variables)?),
            "ore" => WitnessKind::Telescoping(Box::new(native::decode_ore(payload, &variables)?)),
            _ => return Err(CertificateError::InvalidWitness("unknown proof kind")),
        };
        let proof = Self { variables, claim };
        proof.verify()?;
        Ok(proof)
    }

    /// Emit a standalone Lean 4 proof after replay. Covering claims use a separate
    /// arithmetic tactic proof: Lean may reject goals outside its tactic fragment.
    pub fn to_lean4(&self) -> Result<String> {
        self.verify()?;
        let variables = &self.variables;
        let proof = match &self.claim {
            WitnessKind::Ideal(p) => return p.to_lean4(variables),
            WitnessKind::CellCover(p) => return lean::cover(p, variables),
            WitnessKind::Ball(p) => return p.to_lean4(),
            WitnessKind::Gram(p) => ProofCertificate::PositivstellensatzSos(p.factor(variables)?),
            WitnessKind::Sos(p) => ProofCertificate::PositivstellensatzSos(p.clone()),
            WitnessKind::Telescoping(p) => ProofCertificate::WzTelescoping(p.clone()),
        };
        super::export_lean4(&proof).map_err(|error| match error {
            super::ExportError::InvalidCertificate(e) => e,
            super::ExportError::Unsupported(reason) => CertificateError::InvalidWitness(reason),
        })
    }
}

impl GramWitness {
    fn factor(&self, variables: &[Symbol]) -> Result<PositivstellensatzSosCertificate> {
        let target = self.target.to_polynomial(variables)?;
        let limits = CadLimits::unbounded();
        let matrix = self
            .matrix
            .iter()
            .map(|row| {
                row.iter()
                    .map(|q| {
                        symrs_core::check_cancelled()?;
                        validate_rational(&q.0)?;
                        Ok(q.0.clone())
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let gram =
            SosCertificate::from_gram(variables.to_vec(), self.basis.clone(), matrix, limits)?;
        let squares = gram
            .weighted_squares(limits)?
            .ok_or(CertificateError::InvalidWitness(
                "Gram matrix is not symmetric PSD",
            ))?;
        Ok(PositivstellensatzSosCertificate {
            target,
            squares,
            inequalities: vec![],
            products: vec![],
            equalities: vec![],
        })
    }
}

#[cfg(test)]
mod tests;
