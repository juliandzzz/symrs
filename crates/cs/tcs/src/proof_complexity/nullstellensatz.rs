//! Exact Macaulay search and replayable Nullstellensatz proofs.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::linear::exact_field::{FieldError, UncertifiedRational};
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::{Monomial, Polynomial, RationalField};
use symrs_core::{Cancelled, Symbol};
use symrs_verify::certificates::{self, ExportError, ProofCertificate};

use crate::{TcsError, TcsLimits};

use super::algebra::{
    AlgebraWork, MonomialKind, SIZE_OVERFLOW, ideal_combination, monomial_basis, monomial_count,
    polynomial_degree, positions, search_cost, sum_size,
};

/// Rational polynomial cofactors for `sum_i cofactors[i] * axioms[i] = 1`.
/// A certificate found by [`search_nullstellensatz`] also owns its ordered axioms.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NullstellensatzCertificate {
    axioms: Option<Vec<Polynomial>>,
    cofactors: Vec<Polynomial>,
}

impl NullstellensatzCertificate {
    /// Assembles a cofactor-only candidate to check with [`Self::verify`].
    pub fn new(cofactors: Vec<Polynomial>) -> Self {
        Self {
            axioms: None,
            cofactors,
        }
    }

    /// Obtains the cofactors in the same order as the input axioms.
    pub fn cofactors(&self) -> &[Polynomial] {
        &self.cofactors
    }

    /// Checks the identity and the total-degree bound on each nonzero summand.
    ///
    /// # Errors
    /// Returns an error for an invalid ring, malformed input or resource exhaustion.
    pub fn verify(
        &self,
        variables: &[Symbol],
        axioms: &[Polynomial],
        max_degree: u32,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        let mut work = AlgebraWork::new(limits);
        work.ring(variables)?;
        let sum = ideal_combination(
            Some(variables),
            axioms,
            &self.cofactors,
            max_degree,
            &mut work,
        )?;
        match sum {
            Some(poly) => work.equal(&poly, &Polynomial::one()),
            None => Ok(false),
        }
    }

    /// Copies the exact claim and witness into the unified proof format without
    /// replaying the identity. Cofactor-only candidates have no claim and return `None`.
    pub fn to_proof_certificate(&self) -> Option<ProofCertificate> {
        let axioms = self.axioms.as_ref()?;
        let terms = axioms
            .iter()
            .cloned()
            .zip(self.cofactors.iter().cloned())
            .collect();
        Some(ProofCertificate::Nullstellensatz(
            certificates::NullstellensatzCertificate { terms },
        ))
    }

    /// Replays the certificate and exports Lean 4 source (requires Mathlib).
    ///
    /// # Errors
    /// Fails for a cofactor-only candidate or if independent verification fails.
    pub fn export_lean4(&self) -> Result<String, ExportError> {
        self.export(certificates::export_lean4)
    }

    /// Replays the certificate and exports Coq source.
    ///
    /// # Errors
    /// Fails for a cofactor-only candidate or if independent verification fails.
    pub fn export_coq(&self) -> Result<String, ExportError> {
        self.export(certificates::export_coq)
    }

    /// Replays the certificate and exports an Isabelle/HOL theory.
    ///
    /// # Errors
    /// Fails for a cofactor-only candidate or if independent verification fails.
    pub fn export_isabelle(&self) -> Result<String, ExportError> {
        self.export(certificates::export_isabelle)
    }

    fn export(
        &self,
        exporter: impl FnOnce(&ProofCertificate) -> Result<String, ExportError>,
    ) -> Result<String, ExportError> {
        let proof = self.to_proof_certificate().ok_or(ExportError::Unsupported(
            "Nullstellensatz cofactors without axioms",
        ))?;
        exporter(&proof)
    }
}

/// Searches for a Nullstellensatz refutation over Q by exact Macaulay elimination.
///
/// `variables` are the sorted, distinct symbols of the ring. Columns are all
/// monomial multiples of nonzero axioms with total degree at most `max_degree`.
/// `None` means no certificate exists within that bound, not that the equations
/// have a solution. Cofactors of zero or too-high-degree axioms are zero.
/// The matrix budget counts stored nonzero entries, including elimination history.
///
/// # Errors
/// Returns an error for an invalid ring, malformed input or resource exhaustion.
pub fn search_nullstellensatz(
    variables: &[Symbol],
    axioms: &[Polynomial],
    max_degree: u32,
    limits: TcsLimits,
) -> Result<Option<NullstellensatzCertificate>, TcsError> {
    let mut work = AlgebraWork::new(limits);
    work.ring(variables)?;
    work.states(axioms.len())?;
    work.charge(&[axioms.len()])?;
    let mut groups = Vec::new();
    let mut columns = 0;
    for (index, axiom) in axioms.iter().enumerate() {
        work.polynomial(axiom, Some(variables))?;
        let degree = polynomial_degree(axiom)?;
        if !axiom.is_zero() && degree <= u64::from(max_degree) {
            let bound = max_degree - degree as u32;
            let count = monomial_count(MonomialKind::Ordinary, variables.len(), bound, &mut work)?;
            columns = sum_size(columns, count)?;
            work.states(columns)?;
            groups.push(ColumnGroup {
                index,
                bound,
                count,
            });
        }
    }
    if groups.is_empty() {
        return Ok(None);
    }
    // The sparsest generators establish cheap pivots before multisupport columns.
    groups.sort_by_key(|group| axioms[group.index].term_count());
    let mut basis = OnlineBasis::new(RationalField, PivotDirection::Descending);
    let mut sources = Vec::new();
    let mut entries = 0;
    for group in groups {
        let axiom = &axioms[group.index];
        let positions = positions(axiom, variables);
        let multipliers = monomial_basis(
            MonomialKind::Ordinary,
            variables.len(),
            group.bound,
            group.count,
            &mut work,
        )?;
        for multiplier in multipliers {
            let column = shifted_column(axiom, &positions, &multiplier, &mut work)?;
            work.matrix(sum_size(entries, column.len())?, 1)?;
            let cost = search_cost(sum_size(basis.rank(), column.len())?);
            let pivot = basis_work(&mut work, variables.len(), cost, |mut meter| {
                basis.insert_metered(column, &mut meter)
            })?;
            let Some(leading) = pivot else { continue };
            let added = basis
                .pivot_entry_count(sources.len())
                .expect("new independent column");
            entries = sum_size(entries, added)?;
            work.matrix(entries, 1)?;
            sources.push((group.index, multiplier));
            if leading.0.iter().all(|&power| power == 0) {
                let one = BTreeMap::from([(leading, BigRational::one())]);
                let weights = basis_work(&mut work, variables.len(), cost, |mut meter| {
                    basis.coordinates_metered(one, &mut meter)
                })?
                .ok_or(TcsError::InvalidCertificate(
                    "constant pivot does not span one",
                ))?;
                let mut cofactors = vec![Polynomial::zero(); axioms.len()];
                for (index, weight) in weights {
                    let (generator, multiplier) = &sources[index];
                    let cofactor = &mut cofactors[*generator];
                    if cofactor.is_zero() {
                        cofactor.variables = variables.to_vec();
                    }
                    cofactor.terms.insert(multiplier.clone(), weight);
                }
                return Ok(Some(NullstellensatzCertificate {
                    axioms: Some(axioms.to_vec()),
                    cofactors,
                }));
            }
        }
    }
    Ok(None)
}

struct ColumnGroup {
    index: usize,
    bound: u32,
    count: usize,
}

type SparseColumn = BTreeMap<Monomial, BigRational>;

fn shifted_column(
    axiom: &Polynomial,
    positions: &[usize],
    multiplier: &Monomial,
    work: &mut AlgebraWork,
) -> Result<SparseColumn, TcsError> {
    work.matrix(axiom.term_count(), 1)?;
    work.charge(&[
        axiom.term_count(),
        multiplier.0.len().max(1),
        search_cost(axiom.term_count()),
    ])?;
    axiom
        .terms()
        .map(|(powers, coefficient)| {
            let mut key = multiplier.clone();
            for (&position, &exponent) in positions.iter().zip(powers) {
                key.0[position] = key.0[position].checked_add(exponent).ok_or(SIZE_OVERFLOW)?;
            }
            Ok((key, coefficient.clone()))
        })
        .collect()
}

fn basis_work<T>(
    work: &mut AlgebraWork,
    arity: usize,
    cost: usize,
    run: impl FnOnce(
        &mut dyn FnMut(usize) -> Result<(), Cancelled>,
    ) -> Result<T, FieldError<UncertifiedRational>>,
) -> Result<T, TcsError> {
    let mut failure = None;
    let result = run(&mut |steps| {
        work.charge(&[steps, arity.max(1), cost]).map_err(|error| {
            failure = Some(error);
            Cancelled::requested()
        })
    });
    result.map_err(|error| failure.unwrap_or_else(|| error.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_verify::certificates::{CertificateAudit, CertificateError, verify_certificate};

    #[test]
    fn macaulay_refutes_k4_three_coloring_and_exports_the_proof() {
        let vertices = ["x0", "x1", "x2", "x3"];
        let mut variables = vertices.map(Symbol::new);
        variables.sort_unstable();
        // Use the cube roots of unity as colors. The edge polynomial vanishes
        // precisely when its endpoints have different colors.
        let mut axioms = vertices.map(|x| poly(&format!("{x}^3 - 1"))).to_vec();
        for (i, x) in vertices.iter().enumerate() {
            for y in &vertices[i + 1..] {
                axioms.push(poly(&format!("{x}^2 + {x}*{y} + {y}^2")));
            }
        }
        assert_replays_and_exports(&variables, &axioms, 6);
    }

    #[test]
    fn macaulay_exports_an_inconsistent_system_with_rational_cofactors() {
        let variables = [Symbol::new("x")];
        let axioms = [poly("x^2 - 2"), poly("3*x - 3"), Polynomial::zero()];
        assert_replays_and_exports(&variables, &axioms, 2);
    }

    #[test]
    fn bare_cofactors_do_not_export_an_unbound_statement() {
        let candidate = NullstellensatzCertificate::new(vec![Polynomial::one()]);
        assert!(candidate.to_proof_certificate().is_none());
        for export in [
            NullstellensatzCertificate::export_lean4,
            NullstellensatzCertificate::export_coq,
            NullstellensatzCertificate::export_isabelle,
        ] {
            assert!(matches!(
                export(&candidate),
                Err(ExportError::Unsupported(_))
            ));
        }
    }

    #[test]
    fn exporters_reject_a_bound_claim_with_a_tampered_witness() {
        let variables = [Symbol::new("x")];
        let axioms = [poly("x"), poly("1 - x")];
        let mut certificate = search_nullstellensatz(&variables, &axioms, 1, TcsLimits::default())
            .unwrap()
            .unwrap();
        certificate.cofactors[0] = Polynomial::zero();
        assert!(matches!(
            certificate.export_lean4(),
            Err(ExportError::InvalidCertificate(
                CertificateError::IdentityMismatch
            ))
        ));
    }

    fn assert_replays_and_exports(variables: &[Symbol], axioms: &[Polynomial], degree: u32) {
        let limits = TcsLimits::default();
        let certificate = search_nullstellensatz(variables, axioms, degree, limits)
            .unwrap()
            .unwrap();
        assert!(
            certificate
                .verify(variables, axioms, degree, limits)
                .unwrap()
        );
        let proof = certificate.to_proof_certificate().unwrap();
        assert_eq!(
            verify_certificate(&proof).unwrap(),
            CertificateAudit::Nullstellensatz {
                generators: axioms.len(),
            },
        );
        let ProofCertificate::Nullstellensatz(proof) = proof else {
            panic!("expected a Nullstellensatz proof");
        };
        assert!(
            proof
                .terms
                .iter()
                .map(|(axiom, cofactor)| (axiom, cofactor))
                .eq(axioms.iter().zip(certificate.cofactors()))
        );
        for (script, header) in [
            (certificate.export_lean4(), "import Mathlib"),
            (certificate.export_coq(), "Require Import"),
            (certificate.export_isabelle(), "theory Symrs_Certificate"),
        ] {
            let script = script.unwrap();
            assert!(
                script.contains(header)
                    && script.contains("h_identity")
                    && script.contains("False")
            );
        }
    }

    fn poly(source: &str) -> Polynomial {
        Polynomial::from_expr(&symrs::parse_expr(source).unwrap()).unwrap()
    }
}
