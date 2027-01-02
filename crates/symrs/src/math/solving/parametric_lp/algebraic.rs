//! Exceptional fibers whose adjacent witnesses do not specialize. A revised
//! Bland step uses the same symbolic minors as the lift; only comparisons are
//! specialized, by exact sign determination at one isolated real root.

use std::cmp::Ordering;
use std::collections::HashMap;

use num_traits::Zero;

use super::{
    F, ParametricLp, ParametricLpError, ParametricLpLimits, ParametricLpOutcome, Polynomial,
    RealAlgebraic, RealFormula, RelationOp, Result, Symbol,
    basis::{self, Minor, column_dot, dot},
};

pub(super) fn solve(
    problem: &ParametricLp,
    parameter: &Symbol,
    point: &RealAlgebraic,
    neighbor: &ParametricLpOutcome,
    limits: ParametricLpLimits,
) -> Result<ParametricLpOutcome> {
    let mut fiber = Fiber {
        sample: [(parameter.clone(), point.clone())],
        signs: HashMap::new(),
        limits,
        pivots: 0,
    };
    if fiber.valid(problem, neighbor)? {
        return Ok(neighbor.clone());
    }
    let outcome = fiber.solve(problem)?;
    if !fiber.valid(problem, &outcome)? {
        return Err(ParametricLpError::Invariant(
            "invalid algebraic singleton witness",
        ));
    }
    Ok(outcome)
}

struct Fiber {
    sample: [(Symbol, RealAlgebraic); 1],
    signs: HashMap<Polynomial, Ordering>,
    limits: ParametricLpLimits,
    pivots: usize,
}

enum Stop {
    Optimal(Minor, Vec<F>),
    Ray(Minor, usize),
}

impl Fiber {
    fn solve(&mut self, problem: &ParametricLp) -> Result<ParametricLpOutcome> {
        let n = problem.objective.len();
        let m = problem.rhs.len();
        self.limits.lp_limits.check_dimensions(n, m)?;
        // Use signed unit columns instead of flipping the input equations,
        // so the phase-I prices are already a Farkas vector in input coordinates.
        let mut matrix = problem.matrix.clone();
        for (i, row) in matrix.iter_mut().enumerate() {
            crate::check_cancelled()?;
            row.resize(n + m, F::zero());
            row[n + i] = if self.sign(&problem.rhs[i])?.is_lt() {
                F::one().neg()
            } else {
                F::one()
            };
        }
        let mut costs = vec![F::zero(); n];
        costs.resize(n + m, F::one().neg());
        let auxiliary = ParametricLp::new(matrix, problem.rhs.clone(), costs);
        let start = Minor::artificial(&auxiliary, n, self.limits)?;
        let Stop::Optimal(mut minor, multipliers) = self.optimize(&auxiliary, start)? else {
            return Err(ParametricLpError::Invariant("unbounded phase I"));
        };
        if self.sign(&dot(&multipliers, &problem.rhs)?)?.is_lt() {
            return Ok(ParametricLpOutcome::Infeasible { multipliers });
        }
        while let Some(k) = minor.first_artificial(n) {
            crate::check_cancelled()?;
            let mut entering = None;
            for j in minor.nonbasic(n) {
                let direction = minor.direction(&auxiliary, j)?;
                if !self.sign(&direction[k])?.is_eq() {
                    entering = Some((j, direction));
                    break;
                }
            }
            if let Some((j, direction)) = entering {
                minor = self.exchange(minor, k, j, &direction)?;
            } else {
                minor = minor.drop_artificial(k, n)?;
            }
        }
        match self.optimize(problem, minor)? {
            Stop::Optimal(minor, _) => Ok(ParametricLpOutcome::Optimal(Box::new(
                minor.certificate(problem, self.limits)?,
            ))),
            Stop::Ray(minor, j) => minor.unbounded(problem, j),
        }
    }

    fn optimize(&mut self, problem: &ParametricLp, mut minor: Minor) -> Result<Stop> {
        loop {
            crate::check_cancelled()?;
            let y = minor.dual(&problem.objective, problem.rhs.len())?;
            let mut entering = None;
            for j in minor.nonbasic(problem.objective.len()) {
                crate::check_cancelled()?;
                if self
                    .sign(&problem.objective[j].sub(&column_dot(problem, j, &y)?)?)?
                    .is_gt()
                {
                    entering = Some(j);
                    break;
                }
            }
            let Some(j) = entering else {
                return Ok(Stop::Optimal(minor, y));
            };
            let mut best: Option<(usize, usize, F)> = None;
            let direction = minor.direction(problem, j)?;
            for (k, ((basic, x), d)) in minor.basic_values(problem)?.zip(&direction).enumerate() {
                crate::check_cancelled()?;
                if !self.sign(d)?.is_gt() {
                    continue;
                }
                let ratio = x.div(d)?;
                if let Some((_, old, bound)) = &best {
                    let comparison = self.sign(&ratio.sub(bound)?)?;
                    if comparison.is_gt() || (comparison.is_eq() && *old < basic) {
                        continue;
                    }
                }
                best = Some((k, basic, ratio));
            }
            let Some((k, _, _)) = best else {
                return Ok(Stop::Ray(minor, j));
            };
            minor = self.exchange(minor, k, j, &direction)?;
        }
    }

    fn exchange(&mut self, minor: Minor, k: usize, j: usize, direction: &[F]) -> Result<Minor> {
        if self.pivots >= self.limits.lp_limits.max_pivots {
            return Err(ParametricLpError::Limit("algebraic simplex pivots"));
        }
        self.pivots += 1;
        minor.exchange(k, j, direction, self.limits)
    }

    fn valid(&mut self, problem: &ParametricLp, outcome: &ParametricLpOutcome) -> Result<bool> {
        for (f, relation) in basis::conditions(problem, outcome, self.limits)?.iter() {
            crate::check_cancelled()?;
            if self.polynomial_sign(f.denominator())?.is_eq() || !relation.holds(self.sign(f)?) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn sign(&mut self, value: &F) -> Result<Ordering> {
        self.limits.check_function(value)?;
        let sign = self.polynomial_sign(value.numerator())?;
        match self.polynomial_sign(value.denominator())? {
            Ordering::Equal => Err(ParametricLpError::Invariant("pole during algebraic pivot")),
            Ordering::Greater => Ok(sign),
            Ordering::Less => Ok(sign.reverse()),
        }
    }

    fn polynomial_sign(&mut self, polynomial: &Polynomial) -> Result<Ordering> {
        if let Some(sign) = self.signs.get(polynomial) {
            return Ok(*sign);
        }
        let sign = if polynomial.is_zero() {
            Ordering::Equal
        } else if polynomial.variables().is_empty() {
            polynomial.terms().next().map_or(Ordering::Equal, |(_, q)| {
                q.cmp(&num_rational::BigRational::zero())
            })
        } else {
            let holds = |op| {
                RealFormula::atom(polynomial.clone(), op).evaluate(&self.sample, self.limits.cad())
            };
            if holds(RelationOp::Gt)? {
                Ordering::Greater
            } else if holds(RelationOp::Lt)? {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        };
        self.signs.insert(polynomial.clone(), sign);
        Ok(sign)
    }
}
