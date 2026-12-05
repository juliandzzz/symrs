//! Local finite-field circuit diagnostics for R1CS, QAP, PlonKish, and AIR models.

use std::collections::BTreeMap;

use symrs_algebra::modular::finite_field::{FiniteFieldError, PrimeField};
use thiserror::Error;

use crate::boolean_gb::{GroebnerError, GroebnerLimits};

mod audit;
pub mod commitments;
mod fiber;
mod qap;
mod table;
pub use qap::{Qap, QapPolynomials, vanishing_polynomial};
pub use table::{
    ActiveRows, AirCircuit, PlonkishCircuit, TableAuditError, TableCell, TableColumn,
    TablePolynomial, TableQuery,
};

/// Invalid constraint data, an unsupported QAP domain, or an incomplete audit.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ZkError {
    #[error("an R1CS needs at least the constant-one wire")]
    MissingConstantWire,
    #[error("wire {wire} is outside the {wire_count}-wire R1CS")]
    WireOutOfRange { wire: usize, wire_count: usize },
    #[error("expected {expected} witness entries including the constant wire, got {actual}")]
    WitnessLength { expected: usize, actual: usize },
    #[error("wire zero must have field value one")]
    InvalidConstantWire,
    #[error("wire zero is implicit and cannot be fixed again")]
    FixedConstantWire,
    #[error("wire {wire} appears more than once in the fixed assignment")]
    DuplicateFixedWire { wire: usize },
    #[error("domain size {actual} exceeds the dense polynomial limit {max}")]
    DomainSize { actual: usize, max: usize },
    #[error("domain point {point} is repeated modulo the field characteristic")]
    DuplicateDomainPoint { point: u64 },
    #[error("{rows} constraints require more distinct points than F_{characteristic} contains")]
    FieldDomainTooSmall { rows: usize, characteristic: u64 },
    #[error(transparent)]
    Field(#[from] FiniteFieldError),
    #[error(transparent)]
    Groebner(#[from] GroebnerError),
}

/// One constraint `(left · z)(right · z) = output · z`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct R1csConstraint {
    forms: [LinearForm; 3],
}

impl R1csConstraint {
    /// Each form is a list of `(wire index, coefficient)` pairs. The enclosing
    /// system validates wire indices and combines coefficients over its field.
    pub const fn new(left: LinearForm, right: LinearForm, output: LinearForm) -> Self {
        Self {
            forms: [left, right, output],
        }
    }
}

/// A sparse rank-one constraint system over a prime field.
/// The witness includes wire zero, whose value is fixed to one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct R1csSystem {
    field: PrimeField,
    wire_count: usize,
    constraints: Vec<R1csConstraint>,
}

/// Exact solution multiplicity for a circuit relation with fixed inputs.
/// R1CS witnesses include all wires; table witnesses contain only private cells.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WitnessMultiplicity {
    /// The finite-field ideal is the unit ideal.
    NoWitness,
    /// Every variable has a constant normal form; this is the only witness.
    Unique { witness: Vec<u64> },
    /// Two distinct, satisfying witnesses with the same fixed wires.
    Underconstrained { first: Vec<u64>, second: Vec<u64> },
}

impl R1csSystem {
    /// Validates and canonicalizes the sparse constraint rows.
    pub fn new(
        field: PrimeField,
        wire_count: usize,
        mut constraints: Vec<R1csConstraint>,
    ) -> Result<Self, ZkError> {
        if wire_count == 0 {
            return Err(ZkError::MissingConstantWire);
        }
        for constraint in &mut constraints {
            for form in &mut constraint.forms {
                let mut canonical = BTreeMap::new();
                for (wire, coefficient) in form.drain(..) {
                    validate_wire(wire_count, wire)?;
                    let sum = canonical.entry(wire).or_insert(0);
                    *sum = field.add(*sum, coefficient);
                }
                *form = canonical
                    .into_iter()
                    .filter(|&(_, coefficient)| coefficient != 0)
                    .collect();
            }
        }
        Ok(Self {
            field,
            wire_count,
            constraints,
        })
    }

    #[must_use]
    pub const fn field(&self) -> PrimeField {
        self.field
    }

    #[must_use]
    pub const fn wire_count(&self) -> usize {
        self.wire_count
    }

    #[must_use]
    pub fn constraint_count(&self) -> usize {
        self.constraints.len()
    }

    /// Checks every rank-one equation over the field. Representatives are reduced modulo p.
    pub fn is_satisfied(&self, witness: &[u64]) -> Result<bool, ZkError> {
        validate_witness(self.field, self.wire_count, witness)?;
        Ok(self.satisfies_constraints(witness))
    }

    /// Arithmetizes the constraints on the standard consecutive QAP domain.
    pub fn to_qap(&self) -> Result<Qap, ZkError> {
        Qap::from_r1cs(self)
    }

    /// Classifies the fiber over the fixed `(wire, value)` pairs, including the
    /// implicit constant wire. At most 64 wires may remain free. The same work
    /// budget bounds polynomial expansion, basis completion, and witness extraction.
    /// Exhaustion returns an error, never a uniqueness or unsatisfiability claim.
    pub fn find_underconstrained_witnesses(
        &self,
        fixed: &[(usize, u64)],
        limits: GroebnerLimits,
    ) -> Result<WitnessMultiplicity, ZkError> {
        audit::classify(self, fixed, limits)
    }

    fn satisfies_constraints(&self, witness: &[u64]) -> bool {
        self.constraints.iter().all(|constraint| {
            let [left, right, output] = constraint.forms.each_ref().map(|form| {
                form.iter().fold(0, |sum, &(wire, coefficient)| {
                    self.field
                        .add(sum, self.field.multiply(coefficient, witness[wire]))
                })
            });
            self.field.multiply(left, right) == output
        })
    }
}

pub type LinearForm = Vec<(usize, u64)>;

fn validate_witness(field: PrimeField, wire_count: usize, witness: &[u64]) -> Result<(), ZkError> {
    if witness.len() != wire_count {
        return Err(ZkError::WitnessLength {
            expected: wire_count,
            actual: witness.len(),
        });
    }
    if field.normalize(witness[0]) != 1 {
        return Err(ZkError::InvalidConstantWire);
    }
    Ok(())
}

fn validate_wire(wire_count: usize, wire: usize) -> Result<(), ZkError> {
    if wire >= wire_count {
        return Err(ZkError::WireOutOfRange { wire, wire_count });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
