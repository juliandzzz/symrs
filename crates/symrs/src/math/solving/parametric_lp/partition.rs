//! Iterative exact cell decomposition. A pending gap is split only at the
//! nearest critical roots of its own witness, never at all possible minors.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;

use super::super::real_algebraic::real_roots_with_limits;
use super::{
    ParametricLp, ParametricLpChamber, ParametricLpDomain, ParametricLpError, ParametricLpLimits,
    ParametricLpOutcome, ParametricLpSolution, RealAlgebraic, RealAlgebraicLimits, Result, Symbol,
    algebraic, basis, sampling,
};

pub(super) fn solve(
    problem: &ParametricLp,
    parameter: &Symbol,
    domain: ParametricLpDomain,
    limits: ParametricLpLimits,
) -> Result<ParametricLpSolution> {
    let mut sweep = Sweep {
        problem,
        parameter,
        limits,
        pending: Vec::new(),
        chambers: Vec::new(),
    };
    let poles = sweep.seed(domain)?;
    while let Some(task) = sweep.pending.pop() {
        crate::check_cancelled()?;
        match task {
            Task::Gap(interval) => sweep.split(interval)?,
            Task::Ready(mut chamber) => {
                if let ParametricLpOutcome::Optimal(cert) = &mut chamber.outcome {
                    cert.certified = Some(true);
                }
                sweep.chambers.push(chamber);
            }
        }
    }
    Ok(ParametricLpSolution {
        parameter: parameter.clone(),
        chambers: sweep.chambers,
        poles,
    })
}

struct Sweep<'a> {
    problem: &'a ParametricLp,
    parameter: &'a Symbol,
    limits: ParametricLpLimits,
    pending: Vec<Task>,
    chambers: Vec<ParametricLpChamber>,
}

enum Task {
    Gap(Interval),
    Ready(ParametricLpChamber),
}

struct Interval {
    lower: Option<RealAlgebraic>,
    upper: Option<RealAlgebraic>,
}

impl Sweep<'_> {
    fn push(&mut self, task: Task) -> Result<()> {
        if self.pending.len().saturating_add(self.chambers.len()) >= self.limits.max_chambers {
            return Err(ParametricLpError::Limit("chambers"));
        }
        self.pending.push(task);
        Ok(())
    }

    fn endpoint(&self, value: BigRational) -> Result<RealAlgebraic> {
        let linear = UniPolynomial::from_coefficients([-value, BigRational::one()])
            .to_polynomial(self.parameter);
        real_roots_with_limits(&linear, self.limits.algebraic())?
            .pop()
            .ok_or(ParametricLpError::Invariant("linear endpoint has no root"))
    }

    fn seed(&mut self, domain: ParametricLpDomain) -> Result<Vec<RealAlgebraic>> {
        let limits = self.limits.algebraic();
        if (domain.lower.is_none() && domain.lower_closed)
            || (domain.upper.is_none() && domain.upper_closed)
        {
            return Err(ParametricLpError::Invalid(
                "infinite endpoints must be open",
            ));
        }
        let singleton = match (&domain.lower, &domain.upper) {
            (Some(l), Some(r)) if l > r => {
                return Err(ParametricLpError::Invalid("reversed domain"));
            }
            (Some(l), Some(r)) if l == r => true,
            _ => false,
        };
        if singleton && !(domain.lower_closed && domain.upper_closed) {
            return Ok(Vec::new());
        }
        let mut poles = Vec::new();
        let mut left = domain.lower_closed;
        let mut right = domain.upper_closed;
        for guard in self.problem.guards() {
            crate::check_cancelled()?;
            for root in real_roots_with_limits(guard, limits)? {
                crate::check_cancelled()?;
                if let Some(q) = &domain.lower {
                    let cmp = root.compare_rational_with_limits(q, limits)?;
                    if cmp.is_lt() || (cmp.is_eq() && !domain.lower_closed) {
                        continue;
                    }
                    left &= !cmp.is_eq();
                }
                if let Some(q) = &domain.upper {
                    let cmp = root.compare_rational_with_limits(q, limits)?;
                    if cmp.is_gt() || (cmp.is_eq() && !domain.upper_closed) {
                        continue;
                    }
                    right &= !cmp.is_eq();
                }
                insert_root(&mut poles, root, limits)?;
                if poles.len() > self.limits.max_chambers.saturating_add(1) {
                    return Err(ParametricLpError::Limit("chambers"));
                }
            }
        }
        let endpoint = |q| self.endpoint(q);
        let lower = domain.lower.map(endpoint).transpose()?;
        let mut upper = domain.upper.map(endpoint).transpose()?;
        if right && let Some(bound) = &upper {
            self.point(bound.clone(), None)?;
        }
        if !singleton {
            for pole in poles.iter().rev() {
                crate::check_cancelled()?;
                if lower
                    .as_ref()
                    .map(|l| l.equals_with_limits(pole, limits))
                    .transpose()?
                    .unwrap_or(false)
                    || upper
                        .as_ref()
                        .map(|u| u.equals_with_limits(pole, limits))
                        .transpose()?
                        .unwrap_or(false)
                {
                    continue;
                }
                self.push(Task::Gap(Interval {
                    lower: Some(pole.clone()),
                    upper,
                }))?;
                upper = Some(pole.clone());
            }
            self.push(Task::Gap(Interval {
                lower: lower.clone(),
                upper,
            }))?;
            if left && let Some(bound) = lower {
                self.point(bound, None)?;
            }
        }
        Ok(poles)
    }

    fn split(&mut self, gap: Interval) -> Result<()> {
        let sample = gap.sample(self.limits.algebraic())?;
        let outcome = self.rational(&sample)?;
        let Some(Interval {
            lower: left,
            upper: right,
        }) = self.critical_roots(&gap, &sample, &outcome)?
        else {
            // A rational sample may itself be singular or degenerate.
            // Its witness then certifies only the singleton for now.
            let point = self.endpoint(sample)?;
            self.push(Task::Gap(Interval {
                lower: Some(point.clone()),
                upper: gap.upper,
            }))?;
            self.push(Task::Ready(ParametricLpChamber {
                lower: Some(point.clone()),
                upper: Some(point.clone()),
                is_point: true,
                outcome,
            }))?;
            return self.push(Task::Gap(Interval {
                lower: gap.lower,
                upper: Some(point),
            }));
        };
        // No sign can change inside the chosen open interval. Endpoints are
        // separate tasks even at tangencies, where the active face changes.
        if let Some(root) = &right {
            self.push(Task::Gap(Interval {
                lower: Some(root.clone()),
                upper: gap.upper.clone(),
            }))?;
            self.point(root.clone(), Some(&outcome))?;
        }
        let point = if let Some(root) = &left {
            Some(self.singleton(root.clone(), Some(&outcome))?)
        } else {
            None
        };
        self.push(Task::Ready(ParametricLpChamber {
            lower: left.clone().or(gap.lower.clone()),
            upper: right.or(gap.upper),
            is_point: false,
            outcome,
        }))?;
        if let Some(point) = point {
            self.push(point)?;
            self.push(Task::Gap(Interval {
                lower: gap.lower,
                upper: left,
            }))?;
        }
        Ok(())
    }

    fn critical_roots(
        &self,
        gap: &Interval,
        sample: &BigRational,
        outcome: &ParametricLpOutcome,
    ) -> Result<Option<Interval>> {
        let mut left = None;
        let mut right = None;
        let limits = self.limits.algebraic();
        let conditions = basis::conditions(self.problem, outcome, self.limits)?;
        let mut seen = HashSet::new();
        for (f, _) in conditions.iter() {
            crate::check_cancelled()?;
            for polynomial in [f.numerator(), f.denominator()] {
                if polynomial.variables().is_empty()
                    || polynomial.is_zero()
                    || !seen.insert(polynomial)
                {
                    continue;
                }
                for root in real_roots_with_limits(polynomial, limits)? {
                    crate::check_cancelled()?;
                    match root.compare_rational_with_limits(sample, limits)? {
                        Ordering::Equal => return Ok(None),
                        Ordering::Less => {
                            if before(left.as_ref().or(gap.lower.as_ref()), &root, limits)? {
                                left = Some(root);
                            }
                        }
                        Ordering::Greater => {
                            if after(right.as_ref().or(gap.upper.as_ref()), &root, limits)? {
                                right = Some(root);
                            }
                        }
                    }
                }
            }
        }
        Ok(Some(Interval {
            lower: left,
            upper: right,
        }))
    }

    fn rational(&self, sample: &BigRational) -> Result<ParametricLpOutcome> {
        let outcome = sampling::solve(self.problem, self.parameter, sample, self.limits)?;
        let values = HashMap::from([(self.parameter.clone(), sample.clone())]);
        for (f, op) in basis::conditions(self.problem, &outcome, self.limits)?.iter() {
            crate::check_cancelled()?;
            if !op.holds(f.evaluate(&values)?.cmp(&BigRational::zero())) {
                return Err(ParametricLpError::Invariant(
                    "invalid lifted rational witness",
                ));
            }
        }
        Ok(outcome)
    }

    fn point(&mut self, root: RealAlgebraic, neighbor: Option<&ParametricLpOutcome>) -> Result<()> {
        self.push(self.singleton(root, neighbor)?)
    }

    fn singleton(
        &self,
        root: RealAlgebraic,
        neighbor: Option<&ParametricLpOutcome>,
    ) -> Result<Task> {
        let outcome = if let Some(q) = root.exact_rational() {
            self.rational(&q)?
        } else {
            let adjacent =
                neighbor.ok_or(ParametricLpError::Invariant("nonrational input endpoint"))?;
            algebraic::solve(self.problem, self.parameter, &root, adjacent, self.limits)?
        };
        Ok(Task::Ready(ParametricLpChamber {
            lower: Some(root.clone()),
            upper: Some(root),
            is_point: true,
            outcome,
        }))
    }
}

impl Interval {
    fn sample(&self, limits: RealAlgebraicLimits) -> Result<BigRational> {
        match (self.lower.clone(), self.upper.clone()) {
            (None, None) => Ok(BigRational::zero()),
            (Some(l), None) => Ok(l.exact_rational().map_or_else(
                || l.isolating_interval().upper().clone(),
                |q| q + BigRational::one(),
            )),
            (None, Some(r)) => Ok(r.exact_rational().map_or_else(
                || r.isolating_interval().lower().clone(),
                |q| q - BigRational::one(),
            )),
            (Some(mut l), Some(mut r)) => {
                for _ in 0..=limits.max_refinements {
                    crate::check_cancelled()?;
                    let a = l
                        .exact_rational()
                        .unwrap_or_else(|| l.isolating_interval().upper().clone());
                    let b = r
                        .exact_rational()
                        .unwrap_or_else(|| r.isolating_interval().lower().clone());
                    if a < b {
                        return Ok((a + b) / BigRational::from_integer(2.into()));
                    }
                    if l.exact_rational().is_none() {
                        l.refine_with_limits(limits)?;
                    }
                    if r.exact_rational().is_none() {
                        r.refine_with_limits(limits)?;
                    }
                }
                Err(ParametricLpError::Limit("rational sample refinements"))
            }
        }
    }
}

fn before(
    lower: Option<&RealAlgebraic>,
    root: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<bool> {
    Ok(match lower {
        Some(bound) => bound.compare_with_limits(root, limits)?.is_lt(),
        None => true,
    })
}

fn after(
    upper: Option<&RealAlgebraic>,
    root: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<bool> {
    Ok(match upper {
        Some(bound) => bound.compare_with_limits(root, limits)?.is_gt(),
        None => true,
    })
}

fn insert_root(
    roots: &mut Vec<RealAlgebraic>,
    root: RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<()> {
    let (mut lo, mut hi) = (0, roots.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match root.compare_with_limits(&roots[mid], limits)? {
            Ordering::Equal => return Ok(()),
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
        }
    }
    roots.insert(lo, root);
    Ok(())
}
