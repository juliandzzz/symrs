//! Exact Macaulay search and replayable Nullstellensatz proofs.

use std::collections::{BTreeMap, btree_map::Entry};

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;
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
    let mut basis = SparseColumnBasis::default();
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
            if let Some(scale) = basis.insert(column, group.index, multiplier, &mut work)? {
                let cofactors =
                    basis.recover_cofactors(scale, variables, axioms.len(), &mut work)?;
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

struct Pivot {
    column: SparseColumn,
    generator: usize,
    multiplier: Monomial,
    reductions: Vec<(usize, BigRational)>,
}

#[derive(Default)]
struct SparseColumnBasis {
    pivots_by_leading_term: BTreeMap<Monomial, usize>,
    pivots: Vec<Pivot>,
    entries: usize,
}

impl SparseColumnBasis {
    /// If this new pivot is a nonzero constant, its reciprocal scales it to one.
    fn insert(
        &mut self,
        mut column: SparseColumn,
        generator: usize,
        multiplier: Monomial,
        work: &mut AlgebraWork,
    ) -> Result<Option<BigRational>, TcsError> {
        let arity = multiplier.0.len().max(1);
        let mut reductions = Vec::new();
        while let Some((leading, coefficient)) = column.last_key_value() {
            let live = sum_size(self.entries, sum_size(column.len(), reductions.len())?)?;
            work.matrix(live, 1)?;
            work.charge(&[arity, search_cost(self.pivots.len())])?;
            let Some(&j) = self.pivots_by_leading_term.get(leading) else {
                let constant = leading
                    .0
                    .iter()
                    .all(|&power| power == 0)
                    .then(|| coefficient.recip());
                self.pivots_by_leading_term
                    .insert(leading.clone(), self.pivots.len());
                self.pivots.push(Pivot {
                    column,
                    generator,
                    multiplier,
                    reductions,
                });
                self.entries = live;
                return Ok(constant);
            };
            let pivot = &self.pivots[j].column;
            let (_, divisor) = pivot.last_key_value().expect("retained pivot is nonzero");
            work.matrix(sum_size(live, pivot.len() - 1)?, 1)?;
            work.charge(&[
                pivot.len(),
                arity,
                search_cost(sum_size(column.len(), pivot.len())?),
            ])?;
            let factor = coefficient / divisor;
            column.pop_last();
            for (monomial, coefficient) in pivot.iter().rev().skip(1) {
                match column.entry(monomial.clone()) {
                    Entry::Vacant(entry) => {
                        entry.insert(-&factor * coefficient);
                    }
                    Entry::Occupied(mut entry) => {
                        *entry.get_mut() -= &factor * coefficient;
                        if entry.get().is_zero() {
                            entry.remove();
                        }
                    }
                }
            }
            reductions.push((j, factor));
        }
        Ok(None)
    }

    fn recover_cofactors(
        self,
        scale: BigRational,
        variables: &[Symbol],
        generators: usize,
        work: &mut AlgebraWork,
    ) -> Result<Vec<Polynomial>, TcsError> {
        let mut weights = vec![BigRational::zero(); self.pivots.len()];
        *weights.last_mut().expect("constant pivot was inserted") = scale;
        let mut cofactors = vec![Polynomial::zero(); generators];
        // Each pivot is its original column minus a combination of older pivots.
        // Replay this triangular dependency graph once, accumulating weights.
        for (j, pivot) in self.pivots.into_iter().enumerate().rev() {
            let weight = std::mem::take(&mut weights[j]);
            if weight.is_zero() {
                continue;
            }
            work.charge(&[sum_size(pivot.reductions.len(), 1)?])?;
            let cofactor = &mut cofactors[pivot.generator];
            cofactor.terms.insert(pivot.multiplier, weight.clone());
            for (i, factor) in pivot.reductions {
                weights[i] -= &weight * factor;
            }
        }
        for cofactor in &mut cofactors {
            if !cofactor.is_zero() {
                cofactor.variables = variables.to_vec();
            }
        }
        Ok(cofactors)
    }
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
