//! Exact mixed-integer branch-and-cut and its replayable proof.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::solving::linear_program::{
    BoundednessCertificate, InfeasibilityCertificate, LinearProgramError, LinearProgramLimits,
    LinearProgramOutcome, StandardFormLinearProgram, UnboundednessCertificate, check_rational, dot,
};

use super::external::{ExternalMilpOracle, proposed_point};
use crate::math::solving::linear_program::external::LpHint;

mod gomory;

struct Search<'a> {
    root: &'a Relaxation,
    limits: MilpLimits,
    pending: Vec<(Relaxation, Vec<usize>)>,
    steps: Vec<MilpProofStep>,
    cuts: usize,
    incumbent: Option<(BigRational, Vec<BigRational>)>,
    ray: Option<Vec<BigRational>>,
}

impl<'a> Search<'a> {
    fn new(root: &'a Relaxation, limits: MilpLimits) -> Self {
        Self {
            root,
            limits,
            pending: vec![(root.clone(), Vec::new())],
            steps: Vec::new(),
            cuts: 0,
            incumbent: None,
            ray: None,
        }
    }

    fn run(
        mut self,
        mut oracle: Option<&dyn ExternalMilpOracle>,
    ) -> Result<MilpOutcome, MilpError> {
        while let Some((mut node, initial_basis)) = self.pending.pop() {
            crate::check_cancelled()?;
            if self.steps.len() == self.limits.max_nodes {
                return Err(MilpError::NodeLimit {
                    limit: self.limits.max_nodes,
                });
            }
            if self.ray.is_some() {
                node.lp.objective.fill(BigRational::zero());
            }
            let (outcome, basis) = if let Some(oracle) = oracle.take() {
                (self.solve_root(&node.lp, oracle)?, Vec::new())
            } else {
                node.lp
                    .solve_with_basis_info(Some(&initial_basis), self.limits.relaxation)?
            };
            match outcome {
                LinearProgramOutcome::Infeasible(certificate) => {
                    self.steps.push(MilpProofStep::Infeasible(certificate))
                }
                LinearProgramOutcome::Optimal(certificate) => {
                    let fractional = node.fractional_variable(&certificate.primal);
                    if fractional.is_none() && self.ray.is_some() {
                        return self.unbounded(certificate.primal);
                    }
                    let improves = self.incumbent.as_ref().is_none_or(|(best, _)| {
                        node.can_improve(&certificate.objective_value, best)
                    });
                    if let Some(variable) = fractional.filter(|_| improves) {
                        self.refine(node, &certificate.primal, variable, basis)?;
                    } else {
                        if improves {
                            self.incumbent = Some((
                                certificate.objective_value,
                                self.original(certificate.primal),
                            ));
                        }
                        self.steps
                            .push(MilpProofStep::Bound(certificate.boundedness));
                    }
                }
                LinearProgramOutcome::Unbounded(certificate) => {
                    self.ray = Some(self.original(certificate.improving_ray));
                    if let Some((_, point)) = self.incumbent.take() {
                        return self.unbounded(point);
                    }
                    if let Some(variable) = node.fractional_variable(&certificate.feasible_point) {
                        self.refine(node, &certificate.feasible_point, variable, basis)?;
                    } else {
                        return self.unbounded(certificate.feasible_point);
                    }
                }
            }
        }
        let proof = MilpProof::new(self.steps);
        Ok(match self.incumbent {
            Some((objective_value, primal)) => MilpOutcome::Optimal(MilpOptimality {
                primal,
                dual_upper_bound: objective_value.clone(),
                objective_value,
                proof,
            }),
            None => MilpOutcome::Infeasible(proof),
        })
    }

    fn solve_root(
        &mut self,
        lp: &StandardFormLinearProgram,
        oracle: &dyn ExternalMilpOracle,
    ) -> Result<LinearProgramOutcome, MilpError> {
        let limits = self.limits.relaxation;
        lp.check_limits(limits)?;
        let hint = LpHint::or_cold(oracle.suggest_milp(lp, &self.root.integer))?;
        if let Some(point) = proposed_point(&hint.primal, &self.root.integer, limits)?
            && feasible(self.root, &point, limits)?
        {
            self.incumbent = Some((dot(&self.root.lp.objective, &point, limits)?, point));
        }
        Ok(hint.solve(lp, limits)?)
    }

    fn refine(
        &mut self,
        mut node: Relaxation,
        point: &[BigRational],
        variable: usize,
        mut basis: Vec<usize>,
    ) -> Result<(), MilpError> {
        let limits = self.limits.relaxation;
        // The parent basis plus the new slack remains independent in each child.
        basis.push(node.lp.variable_count());
        if self.cuts < self.limits.max_cuts
            && let Some(multipliers) = gomory::cutting_row(&node.lp, point, variable, limits)?
        {
            assert!(
                gomory::append(&mut node, &multipliers, limits)?,
                "the chosen cut has fractional RHS"
            );
            self.cuts += 1;
            self.steps.push(MilpProofStep::Cut { multipliers });
            self.pending.push((node, basis));
        } else {
            let floor = point[variable].floor().to_integer();
            let [lower, upper] = node.split(variable, &floor, limits)?;
            self.steps.push(MilpProofStep::Split { variable, floor });
            self.pending
                .extend([(upper, basis.clone()), (lower, basis)]);
        }
        Ok(())
    }

    fn unbounded(&self, point: Vec<BigRational>) -> Result<MilpOutcome, MilpError> {
        let limits = self.limits.relaxation;
        let ray = self
            .ray
            .as_ref()
            .expect("the search has an improving recession ray");
        let scale = denominator_lcm(
            ray.iter()
                .zip(&self.root.integer)
                .filter_map(|(value, &integer)| integer.then_some(value)),
            limits,
        )?;
        let improving_ray = ray
            .iter()
            .map(|value| checked(value * &scale, limits))
            .collect::<Result<Vec<_>, _>>()?;
        let feasible_point = self.original(point);
        let initial_objective = dot(&self.root.lp.objective, &feasible_point, limits)?;
        let objective_improvement = dot(&self.root.lp.objective, &improving_ray, limits)?;
        Ok(MilpOutcome::Unbounded(UnboundednessCertificate {
            feasible_point,
            improving_ray,
            initial_objective,
            objective_improvement,
        }))
    }

    fn original(&self, mut values: Vec<BigRational>) -> Vec<BigRational> {
        values.truncate(self.root.lp.variable_count());
        values
    }
}

/// Resource bounds for exact mixed-integer maximization.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MilpLimits {
    max_nodes: usize,
    max_cuts: usize,
    relaxation: LinearProgramLimits,
}

impl Default for MilpLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl MilpLimits {
    /// Removes configured resource ceilings; cancellation and checked arithmetic still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_nodes: usize::MAX,
            max_cuts: usize::MAX,
            relaxation: LinearProgramLimits::unbounded(),
        }
    }

    /// Sets the total number of processed relaxation nodes, including re-solves after cuts.
    #[must_use]
    pub const fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Sets the maximum number of cuts across the search; zero disables cuts.
    #[must_use]
    pub const fn with_max_cuts(mut self, max_cuts: usize) -> Self {
        self.max_cuts = max_cuts;
        self
    }

    /// Sets the size, precision, and pivot limits of each exact simplex solve.
    #[must_use]
    pub const fn with_relaxation_limits(mut self, relaxation: LinearProgramLimits) -> Self {
        self.relaxation = relaxation;
        self
    }
}

/// Construction, exact arithmetic, or search budget error.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum MilpError {
    /// The caller requested cancellation or a deadline expired.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// The integrality mask must have one entry per decision variable.
    #[error("the integrality mask has length {actual}; expected {expected}")]
    IntegralityDimension {
        /// Number of decision variables.
        expected: usize,
        /// Actual number of mask entries.
        actual: usize,
    },
    /// The configured search node budget was exhausted before certification.
    #[error("mixed-integer search reached its node limit ({limit})")]
    NodeLimit {
        /// Number of relaxation nodes allowed.
        limit: usize,
    },
    /// The exact relaxation rejected dimensions or exhausted its configured resources.
    #[error(transparent)]
    LinearProgram(#[from] LinearProgramError),
}

/// Maximize `c·x` subject to `A·x = b`, `x >= 0`, and integrality on selected coordinates.
/// Encode inequalities with nonnegative slack variables and free variables as differences.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixedIntegerLinearProgram(Relaxation);

impl MixedIntegerLinearProgram {
    /// Builds a standard-form rational model; `true` marks integer variables.
    ///
    /// # Errors
    /// Returns an error if the constraint or integrality dimensions do not match.
    pub fn new(
        matrix: Vec<Vec<BigRational>>,
        rhs: Vec<BigRational>,
        objective: Vec<BigRational>,
        integer: Vec<bool>,
    ) -> Result<Self, MilpError> {
        let lp = StandardFormLinearProgram::new(matrix, rhs, objective)?;
        let expected = lp.variable_count();
        if integer.len() != expected {
            return Err(MilpError::IntegralityDimension {
                expected,
                actual: integer.len(),
            });
        }
        Ok(Self(Relaxation { lp, integer }))
    }

    fn root(&self, limits: LinearProgramLimits) -> Result<&Relaxation, MilpError> {
        crate::check_cancelled()?;
        limits.check_dimensions(self.0.lp.variable_count(), self.0.lp.constraint_count())?;
        Ok(&self.0)
    }

    /// Computes a certified result with no configured search limits.
    ///
    /// # Errors
    /// Returns an error when exact arithmetic or the search exceeds its limits.
    pub fn solve(&self) -> Result<MilpOutcome, MilpError> {
        self.solve_with_limits(MilpLimits::default())
    }

    /// Computes a certified result with caller-selected resource limits.
    ///
    /// # Errors
    /// Returns an error when the search cannot finish within the supplied limits.
    pub fn solve_with_limits(&self, limits: MilpLimits) -> Result<MilpOutcome, MilpError> {
        Search::new(self.root(limits.relaxation)?, limits).run(None)
    }

    /// Asks once for a candidate incumbent and a relaxation warm start. Only an
    /// exactly feasible, integral point can prune nodes, and the original search
    /// still has to certify every leaf. Unavailable or invalid hints are optional.
    ///
    /// # Errors
    /// Returns cancellation or a failure of the exact solver, including caller limits.
    pub fn solve_with_oracle(
        &self,
        oracle: &dyn ExternalMilpOracle,
        limits: MilpLimits,
    ) -> Result<MilpOutcome, MilpError> {
        Search::new(self.root(limits.relaxation)?, limits).run(Some(oracle))
    }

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
        root.lp.check_limits(limits.relaxation)?;
        match outcome {
            MilpOutcome::Optimal(certificate) => {
                if certificate.primal.len() != root.lp.variable_count() {
                    return Ok(false);
                }
                for x in &certificate.primal {
                    check_coefficient(x, limits.relaxation)?;
                }
                if certificate.dual_upper_bound != certificate.objective_value
                    || !feasible(root, &certificate.primal, limits.relaxation)?
                    || dot(&root.lp.objective, &certificate.primal, limits.relaxation)?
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
                if certificate.feasible_point.len() != root.lp.variable_count()
                    || certificate.improving_ray.len() != root.lp.variable_count()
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
                Ok(root.lp.verify_outcome_with_limits(
                    &LinearProgramOutcome::Unbounded(certificate.clone()),
                    limits.relaxation,
                )?)
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Relaxation {
    lp: StandardFormLinearProgram,
    integer: Vec<bool>,
}

impl Relaxation {
    fn fractional_variable(&self, point: &[BigRational]) -> Option<usize> {
        self.integer
            .iter()
            .zip(point)
            .position(|(integer, value)| *integer && !value.is_integer())
    }

    // When the objective lies in Z, the dual bound excludes all improvements
    // as soon as it is below the next integer. Replay makes the same check.
    fn can_improve(&self, bound: &BigRational, incumbent: &BigRational) -> bool {
        if bound <= incumbent {
            return false;
        }
        let integral = self
            .lp
            .objective
            .iter()
            .zip(&self.integer)
            .all(|(cost, &integer)| cost.is_zero() || (integer && cost.is_integer()));
        !integral || bound.floor() > *incumbent
    }

    fn split(
        mut self,
        variable: usize,
        floor: &BigInt,
        limits: LinearProgramLimits,
    ) -> Result<[Self; 2], MilpError> {
        let mut lower = self.clone();
        let mut coefficients = vec![BigRational::zero(); self.lp.variable_count()];
        coefficients[variable] = BigRational::one();
        lower.append_inequality(
            coefficients.clone(),
            BigRational::from_integer(floor.clone()),
            true,
            limits,
        )?;
        coefficients[variable] = -BigRational::one();
        self.append_inequality(
            coefficients,
            BigRational::from_integer(-floor - 1),
            true,
            limits,
        )?;
        Ok([lower, self])
    }

    fn append_inequality(
        &mut self,
        mut coefficients: Vec<BigRational>,
        rhs: BigRational,
        integer: bool,
        limits: LinearProgramLimits,
    ) -> Result<(), MilpError> {
        limits.check_dimensions(self.lp.variable_count() + 1, self.lp.constraint_count() + 1)?;
        for row in &mut self.lp.matrix {
            row.push(BigRational::zero());
        }
        coefficients.push(BigRational::one());
        self.lp.matrix.push(coefficients);
        self.lp.rhs.push(rhs);
        self.lp.objective.push(BigRational::zero());
        self.integer.push(integer);
        Ok(())
    }
}

fn checked(
    value: BigRational,
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    check_coefficient(&value, limits)?;
    Ok(value)
}

fn check_coefficient(
    value: &BigRational,
    limits: LinearProgramLimits,
) -> Result<(), LinearProgramError> {
    crate::check_cancelled()?;
    check_rational(value, limits)
}

fn denominator_lcm<'a>(
    values: impl IntoIterator<Item = &'a BigRational>,
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    let mut lcm = BigInt::one();
    for value in values {
        crate::check_cancelled()?;
        let denominator = value.denom();
        let (mut a, mut b) = (denominator.clone(), &lcm % denominator);
        while !b.is_zero() {
            crate::check_cancelled()?;
            let remainder = &a % &b;
            a = b;
            b = remainder;
        }
        lcm = checked(BigRational::from_integer((lcm / a) * denominator), limits)?.to_integer();
    }
    Ok(BigRational::from_integer(lcm))
}

fn feasible(
    root: &Relaxation,
    point: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<bool, LinearProgramError> {
    if point.len() != root.lp.variable_count()
        || point.iter().any(Signed::is_negative)
        || root.fractional_variable(point).is_some()
    {
        return Ok(false);
    }
    for (row, rhs) in root.lp.matrix.iter().zip(&root.lp.rhs) {
        if dot(row, point, limits)? != *rhs {
            return Ok(false);
        }
    }
    Ok(true)
}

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
    /// Upper bound proved by the leaf LP duals, rounded down for integer-valued
    /// objectives. A single dual vector on the original relaxation need not suffice.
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

    fn new(steps: Vec<MilpProofStep>) -> Self {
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
    /// The LP bound rules out improvement, after rounding down for integral objectives.
    Bound(BoundednessCertificate),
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
            crate::check_cancelled()?;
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
                    if multipliers.len() != node.lp.constraint_count() {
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
                    if certificate.multipliers.len() != node.lp.constraint_count() {
                        return Ok(false);
                    }
                    for value in &certificate.multipliers {
                        check_coefficient(value, lp_limits)?;
                    }
                    let outcome = LinearProgramOutcome::Infeasible(certificate.clone());
                    if !node.lp.verify_outcome_with_limits(&outcome, lp_limits)? {
                        return Ok(false);
                    }
                }
                MilpProofStep::Bound(certificate) => {
                    if certificate.dual_multipliers.len() != node.lp.constraint_count() {
                        return Ok(false);
                    }
                    let Some(upper) = incumbent else {
                        return Ok(false);
                    };
                    for value in &certificate.dual_multipliers {
                        check_coefficient(value, lp_limits)?;
                    }
                    match node.lp.certify_objective_bound_with_limits(
                        &certificate.dual_multipliers,
                        lp_limits,
                    ) {
                        Ok(bound)
                            if bound == *certificate
                                && !node.can_improve(&bound.objective_upper_bound, upper) => {}
                        Ok(_) | Err(LinearProgramError::InvariantViolation(_)) => return Ok(false),
                        Err(error) => return Err(error.into()),
                    }
                }
            }
        }
        Ok(pending.is_empty())
    }
}

#[cfg(test)]
mod scaling;

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::Zero;

    use super::{MilpError, MilpLimits, MilpOutcome, MilpProofStep, MixedIntegerLinearProgram};

    #[test]
    fn independent_integer_gaps_take_five_cuts_and_replay() {
        const LIMITS: MilpLimits = MilpLimits::unbounded();
        let mut rows = vec![vec![q(0); 10]; 5];
        let mut costs = vec![q(0); 10];
        for (i, row) in rows.iter_mut().enumerate() {
            row[i] = q(2);
            row[i + 5] = q(1);
            costs[i] = q(1);
        }
        let model =
            MixedIntegerLinearProgram::new(rows, vec![q(3); 5], costs, vec![true; 10]).unwrap();
        let outcome = model
            .solve_with_limits(MilpLimits::default().with_max_nodes(6))
            .unwrap();
        assert!(matches!(&outcome, MilpOutcome::Optimal(c) if c.objective_value == q(5)));
        assert!(model.verify_outcome(&outcome, LIMITS).unwrap());
        assert_eq!(
            model.solve_with_limits(LIMITS.with_max_nodes(5)),
            Err(MilpError::NodeLimit { limit: 5 })
        );
        let token = crate::CancellationToken::new();
        token.cancel();
        crate::with_cancellation(&token, || {
            assert_eq!(
                model.solve_with_limits(LIMITS),
                Err(MilpError::Cancelled(crate::Cancelled::requested()))
            );
            assert_eq!(
                model.verify_outcome(&outcome, LIMITS),
                Err(MilpError::Cancelled(crate::Cancelled::requested()))
            );
        });
    }

    #[test]
    fn pure_gomory_cut_and_branching_certify_the_integrality_gap() {
        let model = program(&[&[2, 1]], &[q(3)], &[1, 0], &[true, true]);
        for (limits, use_cut) in [
            (MilpLimits::default(), true),
            (MilpLimits::default().with_max_cuts(0), false),
        ] {
            let outcome = model.solve_with_limits(limits).unwrap();
            assert!(model.verify_outcome(&outcome, limits).unwrap());
            let MilpOutcome::Optimal(mut optimum) = outcome else {
                panic!("expected optimum")
            };
            assert_eq!(optimum.primal, vec![q(1), q(1)]);
            assert_eq!(optimum.objective_value, q(1));
            assert_eq!(optimum.dual_upper_bound, q(1));
            assert_eq!(
                matches!(optimum.proof.steps()[0], MilpProofStep::Cut { .. }),
                use_cut
            );
            assert_eq!(
                matches!(optimum.proof.steps()[0], MilpProofStep::Split { .. }),
                !use_cut
            );
            optimum.dual_upper_bound = q(2);
            assert!(
                !model
                    .verify_outcome(&MilpOutcome::Optimal(optimum), limits)
                    .unwrap()
            );
        }
    }

    #[test]
    fn mixed_integer_cut_handles_both_signs_of_continuous_coefficients() {
        let positive = program(&[&[2, 1]], &[q(3)], &[1, 0], &[true, false]);
        let negative = program(
            &[&[1, -1, 0], &[0, 1, 1]],
            &[ratio(1, 2), ratio(3, 4)],
            &[0, -1, 0],
            &[true, false, false],
        );
        for (model, expected) in [
            (positive, vec![q(1), q(1)]),
            (negative, vec![q(1), ratio(1, 2), ratio(1, 4)]),
        ] {
            let outcome = model.solve().unwrap();
            assert!(
                model
                    .verify_outcome(&outcome, MilpLimits::default())
                    .unwrap()
            );
            let MilpOutcome::Optimal(optimum) = outcome else {
                panic!("expected optimum")
            };
            assert_eq!(optimum.primal, expected);
            assert!(matches!(
                optimum.proof.steps()[0],
                MilpProofStep::Cut { .. }
            ));
        }
    }

    #[test]
    fn replay_rounds_dual_bounds_only_for_integral_objectives() {
        let rows: &[&[i64]] = &[&[2, 2, 1, 0, 0], &[1, 0, 0, 1, 0], &[0, 1, 0, 0, 1]];
        let model = |x, y| {
            program(
                rows,
                &[q(3), q(1), q(1)],
                &[1, 1, 0, 0, 0],
                &[x, y, false, false, false],
            )
        };
        // The second leaf has LP value 3/2, but the incumbent 1 is optimal
        // exactly when both priced variables are integral.
        let limits = MilpLimits::unbounded().with_max_nodes(3);
        let integer = model(true, true);
        let outcome = integer.solve_with_limits(limits).unwrap();
        assert!(matches!(&outcome, MilpOutcome::Optimal(c) if c.objective_value == q(1)));
        assert!(integer.verify_outcome(&outcome, limits).unwrap());
        for relaxed in [model(true, false), model(false, true)] {
            assert!(!relaxed.verify_outcome(&outcome, limits).unwrap());
        }
    }

    #[test]
    fn continuous_or_fractionally_priced_terms_can_improve_by_less_than_one() {
        for (weight, price, integer_y) in [(2, q(2), false), (3, ratio(7, 2), true)] {
            let model = MixedIntegerLinearProgram::new(
                vec![
                    vec![q(weight), q(2), q(1), q(0), q(0)],
                    vec![q(1), q(0), q(0), q(1), q(0)],
                    vec![q(0), q(1), q(0), q(0), q(1)],
                ],
                vec![q(3), q(1), q(1)],
                vec![price, q(3), q(0), q(0), q(0)],
                vec![true, integer_y, false, false, false],
            )
            .unwrap();
            let outcome = model.solve().unwrap();
            assert!(matches!(&outcome, MilpOutcome::Optimal(c) if c.objective_value == ratio(7,2)));
            assert!(
                model
                    .verify_outcome(&outcome, MilpLimits::unbounded())
                    .unwrap()
            );
        }
    }

    #[test]
    fn fractional_upper_endpoint_uses_the_bounding_row_without_an_auxiliary_lp() {
        let model = program(
            &[&[-4, -2], &[-2, -1]],
            &[q(-6), q(-3)],
            &[1, 0],
            &[true, false],
        );
        let limits = MilpLimits::unbounded()
            .with_max_nodes(2)
            .with_relaxation_limits(super::LinearProgramLimits::unbounded().with_max_variables(3));
        let outcome = model.solve_with_limits(limits).unwrap();
        assert!(matches!(&outcome, MilpOutcome::Optimal(c) if c.objective_value == q(1)));
        assert!(model.verify_outcome(&outcome, limits).unwrap());
    }

    #[test]
    fn lp_unbounded_does_not_imply_integer_feasibility() {
        let model = program(&[&[2, 0]], &[q(1)], &[0, 1], &[true, false]);
        let wrong_model = program(&[&[2, 0]], &[q(2)], &[0, 1], &[true, false]);
        for limits in [
            MilpLimits::default(),
            MilpLimits::default().with_max_cuts(0),
        ] {
            let outcome = model.solve_with_limits(limits).unwrap();
            assert!(matches!(outcome, MilpOutcome::Infeasible(_)));
            assert!(model.verify_outcome(&outcome, limits).unwrap());
            assert!(!wrong_model.verify_outcome(&outcome, limits).unwrap());
        }
    }

    #[test]
    fn unboundedness_requires_finding_an_integer_point_and_scaling_the_ray() {
        let model = program(&[&[2, -1]], &[q(1)], &[0, 1], &[true, false]);
        let outcome = model.solve().unwrap();
        let MilpOutcome::Unbounded(ray) = &outcome else {
            panic!("expected unboundedness")
        };
        assert_eq!(ray.feasible_point, vec![q(1), q(1)]);
        assert_eq!(ray.improving_ray, vec![q(1), q(2)]);
        assert_eq!(ray.objective_improvement, q(2));
        assert!(
            model
                .verify_outcome(&outcome, MilpLimits::default())
                .unwrap()
        );

        let mut invalid = ray.clone();
        invalid.improving_ray = vec![ratio(1, 2), q(1)];
        invalid.objective_improvement = q(1);
        assert!(
            !model
                .verify_outcome(&MilpOutcome::Unbounded(invalid), MilpLimits::default())
                .unwrap()
        );
    }

    #[test]
    fn bounded_integer_optima_agree_with_enumeration() {
        for a in 1..4 {
            for b in 1..4 {
                for rhs in 0..10 {
                    let model = program(&[&[a, b, 1]], &[q(rhs)], &[3, 2, 0], &[true; 3]);
                    let best = (0..=rhs)
                        .flat_map(|x| (0..=rhs).map(move |y| (x, y)))
                        .filter(|&(x, y)| a * x + b * y <= rhs)
                        .map(|(x, y)| 3 * x + 2 * y)
                        .max()
                        .unwrap();
                    let outcome = model.solve().unwrap();
                    assert!(
                        model
                            .verify_outcome(&outcome, MilpLimits::default())
                            .unwrap()
                    );
                    let MilpOutcome::Optimal(optimum) = outcome else {
                        panic!("expected optimum")
                    };
                    assert_eq!(optimum.objective_value, q(best));
                }
            }
        }
    }

    #[test]
    fn exact_zero_problem_and_typed_search_budget() {
        let empty = program(&[], &[], &[], &[]);
        let outcome = empty.solve().unwrap();
        let MilpOutcome::Optimal(optimum) = &outcome else {
            panic!("expected optimum")
        };
        assert!(optimum.primal.is_empty());
        assert!(optimum.dual_upper_bound.is_zero());
        assert!(
            empty
                .verify_outcome(&outcome, MilpLimits::default())
                .unwrap()
        );
        let limits = MilpLimits::default().with_max_nodes(0);
        assert_eq!(
            empty.solve_with_limits(limits),
            Err(MilpError::NodeLimit { limit: 0 })
        );
        assert_eq!(
            empty.verify_outcome(&outcome, limits),
            Err(MilpError::NodeLimit { limit: 0 })
        );
        assert!(matches!(
            MixedIntegerLinearProgram::new(Vec::new(), Vec::new(), vec![q(0)], Vec::new()),
            Err(MilpError::IntegralityDimension { .. })
        ));
    }

    fn program(
        matrix: &[&[i64]],
        rhs: &[BigRational],
        objective: &[i64],
        integer: &[bool],
    ) -> MixedIntegerLinearProgram {
        let rows = matrix
            .iter()
            .map(|row| row.iter().copied().map(q).collect())
            .collect();
        MixedIntegerLinearProgram::new(
            rows,
            rhs.to_vec(),
            objective.iter().copied().map(q).collect(),
            integer.to_vec(),
        )
        .unwrap()
    }

    fn q(n: i64) -> BigRational {
        ratio(n, 1)
    }

    fn ratio(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }
}
