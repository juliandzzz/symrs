use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, LinearProgramResource,
    StandardFormLinearProgram,
};
use symrs_algebra::{integer_lcm, linear::normal_forms::DenseMatrix};

use super::StoichiometricInteger as Integer;
use crate::CrntError;

/// Deterministic work limits for exact integer branch-and-bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IntegerSearchLimits {
    max_nodes: usize,
    linear_program: LinearProgramLimits,
}

impl Default for IntegerSearchLimits {
    fn default() -> Self {
        Self {
            max_nodes: 10_000,
            linear_program: LinearProgramLimits::default(),
        }
    }
}

impl IntegerSearchLimits {
    /// Maximum number of exact LP relaxations (including the root).
    #[must_use]
    pub const fn with_max_nodes(mut self, limit: usize) -> Self {
        self.max_nodes = limit;
        self
    }

    /// Limits applied separately to each exact LP relaxation.
    #[must_use]
    pub const fn with_linear_program_limits(mut self, limits: LinearProgramLimits) -> Self {
        self.linear_program = limits;
        self
    }

    pub(super) fn check_model_size(self, rows: usize, columns: usize) -> Result<(), CrntError> {
        let lp = self.linear_program;
        let (resource, cap) = if columns > lp.max_variables {
            (LinearProgramResource::Variables, lp.max_variables)
        } else if rows > lp.max_constraints {
            (LinearProgramResource::Constraints, lp.max_constraints)
        } else if rows
            .checked_mul(columns)
            .is_none_or(|cells| cells > lp.max_tableau_cells)
        {
            (LinearProgramResource::TableauCells, lp.max_tableau_cells)
        } else {
            return Ok(());
        };
        Err(LinearProgramError::ResourceLimit {
            resource,
            limit: u64::try_from(cap).unwrap_or(u64::MAX),
        }
        .into())
    }
}

pub(super) enum IntegerDomain {
    Nonnegative { max_sum: Option<u64> },
    PositiveKernel,
}

pub(super) enum IntegerMinimum {
    Optimal { point: Vec<Integer>, sum: Integer },
    Infeasible,
    InfeasibleWithinLimit { max_sum: u64 },
}

/// Minimize the sum of integer coordinates, using certified LP node bounds.
pub(super) fn minimize_integer_sum(
    matrix: &DenseMatrix<Integer>,
    rhs: &[Integer],
    domain: IntegerDomain,
    limits: IntegerSearchLimits,
) -> Result<IntegerMinimum, CrntError> {
    let (lower, max_sum) = match domain {
        IntegerDomain::Nonnegative { max_sum } => (Integer::zero(), max_sum),
        IntegerDomain::PositiveKernel => (Integer::one(), None),
    };
    let cap = max_sum.map(Integer::from);
    let mut pending = vec![BoxBounds {
        lower: vec![lower; matrix.cols()],
        upper: vec![None; matrix.cols()],
    }];
    let mut remaining = limits.max_nodes;
    let mut best: Option<(Vec<Integer>, Integer)> = None;
    let mut pruned_by_cap = false;
    while let Some(bounds) = pending.pop() {
        remaining = remaining
            .checked_sub(1)
            .ok_or(CrntError::StoichiometryBalanceLimit {
                resource: "integer search nodes",
                limit: limits.max_nodes,
            })?;
        let Some(relaxation) = bounds.relax(matrix, rhs, limits)? else {
            continue;
        };
        let lower_bound = relaxation.minimum.ceil().to_integer();
        if cap.as_ref().is_some_and(|cap| &lower_bound > cap) {
            pruned_by_cap = true;
            continue;
        }
        if best.as_ref().is_some_and(|(_, sum)| sum <= &lower_bound) {
            continue;
        }

        if let Some((column, value)) = relaxation
            .point
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_integer())
        {
            if best.is_none() && matches!(domain, IntegerDomain::PositiveKernel) {
                let (point, sum) = scale_positive_kernel_point(&relaxation.point);
                let optimal = sum == lower_bound;
                best = Some((point, sum));
                if optimal {
                    continue;
                }
            }
            let (left, right) = bounds.split(column, value);
            pending.push(right);
            pending.push(left);
        } else {
            let point = relaxation
                .point
                .iter()
                .map(BigRational::to_integer)
                .collect();
            best = Some((point, lower_bound));
        }
    }
    Ok(match (best, max_sum) {
        (Some((point, sum)), _) => IntegerMinimum::Optimal { point, sum },
        (None, Some(max_sum)) if pruned_by_cap => IntegerMinimum::InfeasibleWithinLimit { max_sum },
        (None, _) => IntegerMinimum::Infeasible,
    })
}

struct Relaxation {
    point: Vec<BigRational>,
    minimum: BigRational,
}

struct BoxBounds {
    lower: Vec<Integer>,
    upper: Vec<Option<Integer>>,
}

impl BoxBounds {
    fn relax(
        &self,
        matrix: &DenseMatrix<Integer>,
        rhs: &[Integer],
        limits: IntegerSearchLimits,
    ) -> Result<Option<Relaxation>, CrntError> {
        let n = matrix.cols();
        let upper_count = self.upper.iter().flatten().count();
        let constraints = matrix.rows() + upper_count;
        let variables = n + upper_count;
        limits.check_model_size(constraints, variables)?;

        // Substitute x = lower + z; each finite upper bound adds a slack.
        let mut lp_matrix = Vec::with_capacity(constraints);
        let mut lp_rhs = Vec::with_capacity(constraints);
        for (row_index, target) in rhs.iter().enumerate() {
            let mut row = vec![BigRational::zero(); variables];
            let mut shifted = target.clone();
            for (column, entry) in row[..n].iter_mut().enumerate() {
                let a = &matrix[(row_index, column)];
                shifted -= a * &self.lower[column];
                *entry = BigRational::from_integer(a.clone());
            }
            lp_matrix.push(row);
            lp_rhs.push(BigRational::from_integer(shifted));
        }
        for (slack, (column, upper)) in self
            .upper
            .iter()
            .enumerate()
            .filter_map(|(column, upper)| upper.as_ref().map(|value| (column, value)))
            .enumerate()
        {
            let mut row = vec![BigRational::zero(); variables];
            row[column] = BigRational::one();
            row[n + slack] = BigRational::one();
            lp_matrix.push(row);
            lp_rhs.push(BigRational::from_integer(upper - &self.lower[column]));
        }

        let mut costs = vec![BigRational::zero(); variables];
        costs[..n].fill(-BigRational::one());
        let lp = StandardFormLinearProgram::new(lp_matrix, lp_rhs, costs)?;
        match lp.solve_with_limits(limits.linear_program)? {
            LinearProgramOutcome::Infeasible(_) => Ok(None),
            LinearProgramOutcome::Optimal(certificate) => {
                let lower_sum = self.lower.iter().sum::<Integer>();
                let minimum = BigRational::from_integer(lower_sum) - certificate.objective_value;
                let point = certificate
                    .primal
                    .into_iter()
                    .zip(&self.lower)
                    .map(|(z, lower)| z + BigRational::from_integer(lower.clone()))
                    .collect();
                Ok(Some(Relaxation { point, minimum }))
            }
            LinearProgramOutcome::Unbounded(_) => Err(LinearProgramError::InvariantViolation(
                "sum minimization with nonnegative variables cannot be unbounded",
            )
            .into()),
        }
    }

    fn split(mut self, column: usize, value: &BigRational) -> (Self, Self) {
        let mut left = Self {
            lower: self.lower.clone(),
            upper: self.upper.clone(),
        };
        left.upper[column] = Some(value.floor().to_integer());
        self.lower[column] = value.ceil().to_integer();
        (left, self)
    }
}

fn scale_positive_kernel_point(point: &[BigRational]) -> (Vec<Integer>, Integer) {
    // The homogeneous equality and positivity survive clearing denominators.
    let scale = point.iter().fold(Integer::one(), |acc, value| {
        integer_lcm(&acc, value.denom())
    });
    let scaled: Vec<_> = point
        .iter()
        .map(|value| value.numer() * (&scale / value.denom()))
        .collect();
    let sum = scaled.iter().sum();
    (scaled, sum)
}
