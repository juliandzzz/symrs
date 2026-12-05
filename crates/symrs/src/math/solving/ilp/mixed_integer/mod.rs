//! Exact mixed-integer branch-and-cut and its replayable proof.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use thiserror::Error;

use crate::math::solving::linear_program::{
    BoundednessCertificate, InfeasibilityCertificate, LinearProgramError, LinearProgramLimits,
    LinearProgramOutcome, LinearProgramResource, StandardFormLinearProgram,
    UnboundednessCertificate,
};

mod gomory;

struct Search<'a> {
    root: &'a Relaxation,
    limits: MilpLimits,
    pending: Vec<Relaxation>,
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
            pending: vec![root.clone()],
            steps: Vec::new(),
            cuts: 0,
            incumbent: None,
            ray: None,
        }
    }

    fn run(mut self) -> Result<MilpOutcome, MilpError> {
        while let Some(node) = self.pending.pop() {
            if self.steps.len() == self.limits.max_nodes {
                return Err(MilpError::NodeLimit {
                    limit: self.limits.max_nodes,
                });
            }
            let outcome = node
                .lp(self.ray.is_some())
                .solve_with_limits(self.limits.relaxation)?;
            match outcome {
                LinearProgramOutcome::Infeasible(certificate) => {
                    self.steps.push(MilpProofStep::Infeasible(certificate))
                }
                LinearProgramOutcome::Optimal(certificate) => {
                    let fractional = node.fractional_variable(&certificate.primal);
                    if fractional.is_none() && self.ray.is_some() {
                        return self.unbounded(certificate.primal);
                    }
                    let improves = self
                        .incumbent
                        .as_ref()
                        .is_none_or(|(best, _)| certificate.objective_value > *best);
                    if let Some(variable) = fractional.filter(|_| improves) {
                        self.refine(node, &certificate.primal, variable)?;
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
                        self.refine(node, &certificate.feasible_point, variable)?;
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

    fn refine(
        &mut self,
        mut node: Relaxation,
        point: &[BigRational],
        variable: usize,
    ) -> Result<(), MilpError> {
        let limits = self.limits.relaxation;
        if self.cuts < self.limits.max_cuts {
            let multipliers = gomory::cutting_row(&node, point, variable, limits)?;
            assert!(
                gomory::append(&mut node, &multipliers, limits)?,
                "the chosen cut has fractional RHS"
            );
            self.cuts += 1;
            self.steps.push(MilpProofStep::Cut { multipliers });
            self.pending.push(node);
        } else {
            let floor = point[variable].floor().to_integer();
            let [lower, upper] = node.split(variable, &floor, limits)?;
            self.steps.push(MilpProofStep::Split { variable, floor });
            self.pending.extend([upper, lower]);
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
        let initial_objective = dot(&self.root.objective, &feasible_point, limits)?;
        let objective_improvement = dot(&self.root.objective, &improving_ray, limits)?;
        Ok(MilpOutcome::Unbounded(UnboundednessCertificate {
            feasible_point,
            improving_ray,
            initial_objective,
            objective_improvement,
        }))
    }

    fn original(&self, mut values: Vec<BigRational>) -> Vec<BigRational> {
        values.truncate(self.root.objective.len());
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
        Self {
            max_nodes: 1024,
            max_cuts: 4,
            relaxation: LinearProgramLimits::default(),
        }
    }
}

impl MilpLimits {
    /// Sets the total number of processed relaxation nodes, including re-solves after cuts.
    #[must_use]
    pub const fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    /// Sets the total number of cuts attempted before using only branching; zero disables cuts.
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
        if matrix.len() != rhs.len() {
            return Err(LinearProgramError::ConstraintCountMismatch.into());
        }
        let expected = objective.len();
        for (row, coefficients) in matrix.iter().enumerate() {
            if coefficients.len() != expected {
                let actual = coefficients.len();
                return Err(LinearProgramError::RaggedConstraint {
                    row,
                    expected,
                    actual,
                }
                .into());
            }
        }
        if integer.len() != expected {
            return Err(MilpError::IntegralityDimension {
                expected,
                actual: integer.len(),
            });
        }
        Ok(Self(Relaxation {
            matrix,
            rhs,
            objective,
            integer,
        }))
    }

    fn root(&self, limits: LinearProgramLimits) -> Result<&Relaxation, MilpError> {
        check_dimensions(self.0.objective.len(), self.0.rhs.len(), limits)?;
        Ok(&self.0)
    }

    /// Computes a certified result with the default finite search limits.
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
        Search::new(self.root(limits.relaxation)?, limits).run()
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

#[derive(Clone, Debug, Eq, PartialEq)]
struct Relaxation {
    matrix: Vec<Vec<BigRational>>,
    rhs: Vec<BigRational>,
    objective: Vec<BigRational>,
    integer: Vec<bool>,
}

impl Relaxation {
    fn lp(&self, feasibility_only: bool) -> StandardFormLinearProgram {
        let objective = if feasibility_only {
            vec![BigRational::zero(); self.objective.len()]
        } else {
            self.objective.clone()
        };
        StandardFormLinearProgram::new(self.matrix.clone(), self.rhs.clone(), objective)
            .expect("all relaxation rows share the objective dimensions")
    }

    fn fractional_variable(&self, point: &[BigRational]) -> Option<usize> {
        self.integer
            .iter()
            .zip(point)
            .position(|(integer, value)| *integer && !value.is_integer())
    }

    fn split(
        mut self,
        variable: usize,
        floor: &BigInt,
        limits: LinearProgramLimits,
    ) -> Result<[Self; 2], MilpError> {
        let mut lower = self.clone();
        let mut coefficients = vec![BigRational::zero(); self.objective.len()];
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
        check_dimensions(self.objective.len() + 1, self.rhs.len() + 1, limits)?;
        for row in &mut self.matrix {
            row.push(BigRational::zero());
        }
        coefficients.push(BigRational::one());
        self.matrix.push(coefficients);
        self.rhs.push(rhs);
        self.objective.push(BigRational::zero());
        self.integer.push(integer);
        Ok(())
    }
}

fn check_dimensions(
    variables: usize,
    constraints: usize,
    limits: LinearProgramLimits,
) -> Result<(), LinearProgramError> {
    for (resource, count, limit) in [
        (
            LinearProgramResource::Variables,
            variables,
            limits.max_variables,
        ),
        (
            LinearProgramResource::Constraints,
            constraints,
            limits.max_constraints,
        ),
    ] {
        if count > limit {
            return Err(LinearProgramError::ResourceLimit {
                resource,
                limit: u64::try_from(limit).unwrap_or(u64::MAX),
            });
        }
    }
    let cells = variables
        .checked_add(constraints)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(constraints));
    if cells.is_none_or(|cells| cells > limits.max_tableau_cells) {
        return Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::TableauCells,
            limit: u64::try_from(limits.max_tableau_cells).unwrap_or(u64::MAX),
        });
    }
    Ok(())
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
    if value.numer().bits().max(value.denom().bits()) > limits.max_coefficient_bits {
        return Err(LinearProgramError::ResourceLimit {
            resource: LinearProgramResource::CoefficientBits,
            limit: limits.max_coefficient_bits,
        });
    }
    Ok(())
}

fn dot(
    a: &[BigRational],
    b: &[BigRational],
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    a.iter()
        .zip(b)
        .try_fold(BigRational::zero(), |sum, (a, b)| {
            checked(sum + a * b, limits)
        })
}

fn denominator_lcm<'a>(
    values: impl IntoIterator<Item = &'a BigRational>,
    limits: LinearProgramLimits,
) -> Result<BigRational, LinearProgramError> {
    let mut lcm = BigInt::one();
    for value in values {
        let denominator = value.denom();
        let (mut a, mut b) = (denominator.clone(), &lcm % denominator);
        while !b.is_zero() {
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
    if point.len() != root.objective.len()
        || point.iter().any(Signed::is_negative)
        || root.fractional_variable(point).is_some()
    {
        return Ok(false);
    }
    for (row, rhs) in root.matrix.iter().zip(&root.rhs) {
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
    /// This LP relaxation cannot improve the reported incumbent.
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

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::Zero;

    use super::{MilpError, MilpLimits, MilpOutcome, MilpProofStep, MixedIntegerLinearProgram};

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
