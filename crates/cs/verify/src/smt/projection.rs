//! Strict affine projection of a mixed cube and exact back-substitution.
//! A closed polyhedron projection loses open faces and the witnesses needed
//! to extend algebraic samples, so keep the two sides of each eliminated fiber.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::{GeometryError, formula::RelationOp};
use symrs::math::solving::real_algebraic::RealAlgebraicLimits;
use symrs::{Polynomial, Symbol, check_cancelled};
use symrs_algebra::polynomial::canonical_support;

use crate::polynomial::constant_sign;

type Row = (Polynomial, RelationOp);
type Point = BTreeMap<Symbol, RealAlgebraic>;

pub(super) struct Projection {
    rows: Vec<Row>,
    fibers: Vec<(Symbol, Fiber)>,
}

impl Projection {
    /// Keep nonlinear coordinates free. Equations substitute exactly; for
    /// inequalities, each lower bound must precede every upper bound.
    pub(super) fn new<'a>(
        rows: impl Iterator<Item = (&'a Polynomial, RelationOp)>,
        retained: &BTreeSet<Symbol>,
    ) -> Result<Self, GeometryError> {
        let mut rows: Vec<_> = rows
            .map(|(p, op)| (canonical_support(p.clone()), op))
            .collect();
        let mut axes: BTreeSet<_> = rows
            .iter()
            .flat_map(|(p, _)| p.variables())
            .filter(|x| !retained.contains(*x))
            .cloned()
            .collect();
        let mut fibers = Vec::new();
        while let Some(axis) = choose_axis(&axes, &rows)? {
            check_cancelled()?;
            axes.remove(&axis);
            let mut residual = Vec::new();
            let mut bounds = Vec::new();
            for (p, op) in rows {
                check_cancelled()?;
                if let Ok(i) = p.variables().binary_search(&axis) {
                    bounds.push(isolate(p, i, op));
                } else {
                    residual.push((p, op));
                }
            }
            let fiber = Fiber::project(bounds, &mut residual)?;
            fibers.push((axis, fiber));
            rows = residual;
        }
        Ok(Self { rows, fibers })
    }

    pub(super) fn constraints(&self) -> impl Iterator<Item = (&Polynomial, RelationOp)> {
        self.rows.iter().map(|(p, op)| (p, *op))
    }

    pub(super) fn lift(
        self,
        sample: Vec<(Symbol, RealAlgebraic)>,
        limits: RealAlgebraicLimits,
    ) -> Result<Vec<(Symbol, RealAlgebraic)>, GeometryError> {
        let mut point: Point = sample.into_iter().collect();
        for (axis, fiber) in self.fibers.into_iter().rev() {
            check_cancelled()?;
            let value = fiber.sample(&point, limits)?;
            point.insert(axis, value);
        }
        Ok(point.into_iter().collect())
    }
}

#[derive(Default)]
struct Incidence {
    equation: bool,
    excluded: bool,
    weak_lower: bool,
    weak_upper: bool,
    lower: usize,
    upper: usize,
}

// Prefer substitutions and one-sided fibers before introducing pairwise cuts.
// A puncture can remove an entire singleton. Only fibers with weak bounds
// on both sides can collapse to one point without an explicit equality.
fn choose_axis(axes: &BTreeSet<Symbol>, rows: &[Row]) -> Result<Option<Symbol>, GeometryError> {
    if axes.is_empty() {
        return Ok(None);
    }
    let mut counts: BTreeMap<_, _> = axes.iter().map(|x| (x, Incidence::default())).collect();
    for (p, op) in rows {
        check_cancelled()?;
        for (powers, coefficient) in p {
            let Some(i) = powers.iter().position(|&e| e != 0) else {
                continue;
            };
            let Some(count) = counts.get_mut(&p.variables()[i]) else {
                continue;
            };
            let op = orient(*op, coefficient);
            count.weak_lower |= op == RelationOp::Ge;
            count.weak_upper |= op == RelationOp::Le;
            match op {
                RelationOp::Eq => count.equation = true,
                RelationOp::Ne => count.excluded = true,
                RelationOp::Gt | RelationOp::Ge => count.lower += 1,
                RelationOp::Lt | RelationOp::Le => count.upper += 1,
            }
        }
    }
    Ok(counts
        .into_iter()
        .filter(|(_, c)| c.equation || !(c.excluded && c.weak_lower && c.weak_upper))
        .min_by_key(|(_, c)| (!c.equation, c.lower.saturating_mul(c.upper)))
        .map(|(name, _)| name.clone()))
}

fn orient(op: RelationOp, coefficient: &BigRational) -> RelationOp {
    if coefficient.numer().is_negative() == coefficient.denom().is_negative() {
        return op;
    }
    match op {
        RelationOp::Le => RelationOp::Ge,
        RelationOp::Lt => RelationOp::Gt,
        RelationOp::Ge => RelationOp::Le,
        RelationOp::Gt => RelationOp::Lt,
        _ => op,
    }
}

// a*x + b ⋈ 0 becomes x ⋈ -b/a, reversing the comparison for a < 0.
fn isolate(mut p: Polynomial, i: usize, op: RelationOp) -> Row {
    let pivot = p
        .terms
        .keys()
        .find(|m| m.0[i] != 0)
        .expect("active affine axis")
        .clone();
    let coefficient = p.terms.remove(&pivot).expect("pivot term");
    let scale = -coefficient.recip();
    for value in p.terms.values_mut() {
        *value *= &scale;
    }
    (canonical_support(p), orient(op, &coefficient))
}

enum Fiber {
    Section(Polynomial),
    Interval {
        lower: Vec<Row>,
        upper: Vec<Row>,
        excluded: Vec<Row>,
    },
}

impl Fiber {
    fn project(mut bounds: Vec<Row>, residual: &mut Vec<Row>) -> Result<Self, GeometryError> {
        use RelationOp::{Eq, Ge, Gt, Le, Lt};
        let mut seen = HashSet::new();
        let mut emit = |left: &Polynomial, right: &Polynomial, op: RelationOp| {
            check_cancelled()?;
            let cut = canonical_support(left - right);
            if let Some(sign) = constant_sign(&cut) {
                if !op.holds(sign) {
                    return Err(GeometryError::Invariant(
                        "inconsistent feasible affine projection",
                    ));
                }
            } else if seen.insert((cut.clone(), op)) {
                residual.push((cut, op));
            }
            Ok(())
        };
        if let Some(i) = bounds.iter().position(|(_, op)| *op == Eq) {
            let (section, _) = bounds.swap_remove(i);
            for (bound, op) in bounds {
                emit(&section, &bound, op)?;
            }
            return Ok(Self::Section(section));
        }
        let (excluded, bounds): (Vec<_>, Vec<_>) = bounds
            .into_iter()
            .partition(|(_, op)| *op == RelationOp::Ne);
        let (mut lower, mut upper): (Vec<_>, Vec<_>) = bounds
            .into_iter()
            .partition(|(_, op)| matches!(op, Ge | Gt));
        for (lo, l) in &lower {
            for (hi, h) in &upper {
                emit(lo, hi, if *l == Gt || *h == Lt { Lt } else { Le })?;
            }
        }
        // A sole weak endpoint is valid throughout the projected polyhedron.
        if excluded.is_empty() && matches!(lower.as_slice(), [(_, Ge)]) {
            return Ok(Self::Section(lower.pop().expect("only lower bound").0));
        }
        if excluded.is_empty() && matches!(upper.as_slice(), [(_, Le)]) {
            return Ok(Self::Section(upper.pop().expect("only upper bound").0));
        }
        Ok(Self::Interval {
            lower,
            upper,
            excluded,
        })
    }

    fn sample(
        &self,
        point: &Point,
        limits: RealAlgebraicLimits,
    ) -> Result<RealAlgebraic, GeometryError> {
        let (lower, upper, excluded) = match self {
            Self::Section(p) => return evaluate(p, point, limits),
            Self::Interval {
                lower,
                upper,
                excluded,
            } => (lower, upper, excluded),
        };
        let extremum = |bounds: &[Row], direction| -> Result<_, GeometryError> {
            let mut best = None;
            for (bound, _) in bounds {
                check_cancelled()?;
                let value = evaluate(bound, point, limits)?;
                if let Some(old) = &best
                    && value.compare_with_limits(old, limits)? != direction
                {
                    continue;
                }
                best = Some(value);
            }
            Ok(best)
        };
        let mut lower = extremum(lower, Ordering::Greater)?;
        let mut upper = extremum(upper, Ordering::Less)?;
        let holes = excluded
            .iter()
            .map(|(p, _)| evaluate(p, point, limits))
            .collect::<Result<Vec<_>, _>>()?;
        // Each rejected point is a new open endpoint. A nontrivial interval
        // cannot be exhausted by the finitely many forbidden values.
        for _ in 0..=holes.len() {
            let sample = interior(lower.as_ref(), upper.as_ref(), limits)?;
            let mut allowed = true;
            for hole in &holes {
                if hole.equals_with_limits(&sample, limits)? {
                    allowed = false;
                    break;
                }
            }
            if allowed {
                return Ok(sample);
            }
            if lower.is_none() && upper.is_some() {
                upper = Some(sample);
            } else {
                lower = Some(sample);
            }
        }
        Err(GeometryError::Invariant("empty open affine fiber"))
    }
}

fn interior(
    lower: Option<&RealAlgebraic>,
    upper: Option<&RealAlgebraic>,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, GeometryError> {
    let one = || RealAlgebraic::from_rational_with_limits(BigRational::one(), limits);
    Ok(match (lower, upper) {
        (Some(lo), Some(hi)) => lo
            .add_with_limits(hi, limits)?
            .scale_rational_with_limits(&BigRational::new(1.into(), 2.into()), limits)?,
        (Some(lo), None) => lo.add_with_limits(&one()?, limits)?,
        (None, Some(hi)) => hi.subtract_with_limits(&one()?, limits)?,
        (None, None) => RealAlgebraic::from_rational_with_limits(BigRational::zero(), limits)?,
    })
}

fn evaluate(
    p: &Polynomial,
    point: &Point,
    limits: RealAlgebraicLimits,
) -> Result<RealAlgebraic, GeometryError> {
    let mut rational = BigRational::zero();
    let mut algebraic = Vec::new();
    for (powers, coefficient) in p {
        check_cancelled()?;
        let Some(i) = powers.iter().position(|&e| e != 0) else {
            rational += coefficient;
            continue;
        };
        let name = &p.variables()[i];
        let value = point
            .get(name)
            .ok_or_else(|| GeometryError::MissingVariable(name.clone()))?;
        if let Some(q) = value.exact_rational() {
            rational += coefficient * q;
        } else {
            algebraic.push(value.scale_rational_with_limits(coefficient, limits)?);
        }
    }
    let mut result = RealAlgebraic::from_rational_with_limits(rational, limits)?;
    for value in algebraic {
        result = result.add_with_limits(&value, limits)?;
    }
    Ok(result)
}
