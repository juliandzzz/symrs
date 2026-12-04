use num_bigint::BigInt;
use num_rational::BigRational;

use crate::math::solving::linear_program::{
    BoundednessCertificate, InfeasibilityCertificate, LinearProgramError, LinearProgramOutcome,
    UnboundednessCertificate,
};

use super::gomory;
use super::model::{
    MilpError, MilpLimits, MixedIntegerLinearProgram, Relaxation, check_coefficient, dot, feasible,
};

/// Certified mixed-integer status, or a separately returned resource error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MilpOutcome {
    /// The primal and all-leaf dual bound coincide.
    Optimal(MilpOptimality),
    /// The proof partitions the integer-feasible set and every leaf is infeasible.
    Infeasible(MilpProof),
    /// A feasible point and a ray integral on all marked variables; take integer ray steps.
    Unbounded(UnboundednessCertificate),
}

/// A primal optimum with a matching branch-and-cut dual upper bound.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MilpOptimality {
    /// A feasible solution in the original coordinates.
    pub primal: Vec<BigRational>,
    /// The attained objective value.
    pub objective_value: BigRational,
    /// Upper bound proved by the LP dual vectors at the leaves, not necessarily by a
    /// single dual vector on the original relaxation.
    pub dual_upper_bound: BigRational,
    /// The covering tree of cuts, splits, and terminal certificates.
    pub proof: MilpProof,
}

/// A pre-order branch-and-cut certificate, with the lower child of a split first.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MilpProof(Vec<MilpProofStep>);

impl MilpProof {
    /// The root-first steps of the proof.
    #[must_use]
    pub fn steps(&self) -> &[MilpProofStep] {
        &self.0
    }

    pub(super) fn new(steps: Vec<MilpProofStep>) -> Self {
        Self(steps)
    }
}

/// A proof step expressed in the coordinates and equality rows at its current node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MilpProofStep {
    /// Restrict one child to `x[variable] <= floor` and the other to `x[variable] >= floor + 1`.
    Split {
        /// An integer variable index.
        variable: usize,
        /// The last eligible integer in the lower child.
        floor: BigInt,
    },
    /// Add the Gomory fractional or mixed-integer inequality to the only child.
    Cut {
        /// The equality row combination from which the cut is reconstructed.
        multipliers: Vec<BigRational>,
    },
    /// This LP relaxation is infeasible, by Farkas' lemma.
    Infeasible(InfeasibilityCertificate),
    /// This LP relaxation cannot improve the reported incumbent.
    Bound(BoundednessCertificate),
}

impl MixedIntegerLinearProgram {
    /// Checks the certificate against this exact model, without solving any LPs.
    ///
    /// # Errors
    /// Returns an error when checking the certificate exceeds the supplied resource limits.
    pub fn verify_outcome(
        &self,
        outcome: &MilpOutcome,
        limits: MilpLimits,
    ) -> Result<bool, MilpError> {
        let root = self.root(limits.relaxation)?;
        for coefficient in root
            .matrix
            .iter()
            .flatten()
            .chain(&root.rhs)
            .chain(&root.objective)
        {
            check_coefficient(coefficient, limits.relaxation)?;
        }
        match outcome {
            MilpOutcome::Optimal(certificate) => {
                if certificate.primal.len() != root.objective.len() {
                    return Ok(false);
                }
                for x in &certificate.primal {
                    check_coefficient(x, limits.relaxation)?;
                }
                if certificate.dual_upper_bound != certificate.objective_value
                    || !feasible(root, &certificate.primal, limits.relaxation)?
                    || dot(&root.objective, &certificate.primal, limits.relaxation)?
                        != certificate.objective_value
                {
                    return Ok(false);
                }
                certificate
                    .proof
                    .verify(root, Some(&certificate.dual_upper_bound), limits)
            }
            MilpOutcome::Infeasible(proof) => proof.verify(root, None, limits),
            MilpOutcome::Unbounded(certificate) => {
                if certificate.feasible_point.len() != root.objective.len()
                    || certificate.improving_ray.len() != root.objective.len()
                    || root
                        .fractional_variable(&certificate.feasible_point)
                        .is_some()
                    || root
                        .fractional_variable(&certificate.improving_ray)
                        .is_some()
                {
                    return Ok(false);
                }
                for x in certificate
                    .feasible_point
                    .iter()
                    .chain(&certificate.improving_ray)
                {
                    check_coefficient(x, limits.relaxation)?;
                }
                Ok(root.lp(false).verify_outcome_with_limits(
                    &LinearProgramOutcome::Unbounded(certificate.clone()),
                    limits.relaxation,
                )?)
            }
        }
    }
}

impl MilpProof {
    fn verify(
        &self,
        root: &Relaxation,
        incumbent: Option<&BigRational>,
        limits: MilpLimits,
    ) -> Result<bool, MilpError> {
        if self.0.len() > limits.max_nodes {
            return Err(MilpError::NodeLimit {
                limit: limits.max_nodes,
            });
        }
        let mut pending = vec![root.clone()];
        let lp_limits = limits.relaxation;
        for step in &self.0 {
            let Some(mut node) = pending.pop() else {
                return Ok(false);
            };
            match step {
                MilpProofStep::Split { variable, floor } => {
                    if node.integer.get(*variable) != Some(&true) {
                        return Ok(false);
                    }
                    let [lower, upper] = node.split(*variable, floor, lp_limits)?;
                    pending.extend([upper, lower]);
                }
                MilpProofStep::Cut { multipliers } => {
                    if multipliers.len() != node.rhs.len() {
                        return Ok(false);
                    }
                    for value in multipliers {
                        check_coefficient(value, lp_limits)?;
                    }
                    if !gomory::append(&mut node, multipliers, lp_limits)? {
                        return Ok(false);
                    }
                    pending.push(node);
                }
                MilpProofStep::Infeasible(certificate) => {
                    if certificate.multipliers.len() != node.rhs.len() {
                        return Ok(false);
                    }
                    for value in &certificate.multipliers {
                        check_coefficient(value, lp_limits)?;
                    }
                    let outcome = LinearProgramOutcome::Infeasible(certificate.clone());
                    if !node
                        .lp(false)
                        .verify_outcome_with_limits(&outcome, lp_limits)?
                    {
                        return Ok(false);
                    }
                }
                MilpProofStep::Bound(certificate) => {
                    if certificate.dual_multipliers.len() != node.rhs.len() {
                        return Ok(false);
                    }
                    let Some(upper) = incumbent else {
                        return Ok(false);
                    };
                    for value in &certificate.dual_multipliers {
                        check_coefficient(value, lp_limits)?;
                    }
                    match node.lp(false).certify_objective_bound_with_limits(
                        &certificate.dual_multipliers,
                        lp_limits,
                    ) {
                        Ok(bound)
                            if bound == *certificate && bound.objective_upper_bound <= *upper => {}
                        Ok(_) | Err(LinearProgramError::InvariantViolation(_)) => return Ok(false),
                        Err(error) => return Err(error.into()),
                    }
                }
            }
        }
        Ok(pending.is_empty())
    }
}
