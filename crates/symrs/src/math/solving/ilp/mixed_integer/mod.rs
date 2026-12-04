//! Exact mixed-integer branch-and-cut and its replayable proof.

mod gomory;
mod model;
mod proof;

pub use model::{MilpError, MilpLimits, MixedIntegerLinearProgram};
pub use proof::{MilpOptimality, MilpOutcome, MilpProof, MilpProofStep};

use num_rational::BigRational;

use crate::math::solving::linear_program::{LinearProgramOutcome, UnboundednessCertificate};

use self::model::{Relaxation, checked, denominator_lcm, dot};

impl MixedIntegerLinearProgram {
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
}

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

#[cfg(test)]
mod tests;
