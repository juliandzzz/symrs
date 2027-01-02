//! Reversible-chain eigenvalue, conductance, and mixing bounds.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::{
    BinaryPrecision, RealAlgebraicLimits, evaluate_real, refine_real_algebraic_to_width,
};
use symrs::{Polynomial, RealAlgebraic, SymbolicExprMatrix, real_roots};
use symrs_core::{Expr, Symbol, WorkGuard, check_cancelled};

use super::{error::MarkovError, topology::ChainStructure};
use crate::expressions::{
    abs, add, complement, div, int, log, mul, neg, one, positive, rat, sub, zero,
};

/// Optional budget for the exact conductance search.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConductanceLimits {
    max_search_nodes: Option<usize>,
}

impl ConductanceLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_search_nodes: None,
        }
    }

    /// Counts visited partial cuts, including the root and pruned nodes.
    #[must_use]
    pub const fn with_max_search_nodes(mut self, limit: usize) -> Self {
        self.max_search_nodes = Some(limit);
        self
    }
}

/// Rational enclosure of the spectral gap obtained by real-root isolation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpectralGapBounds {
    pub lower: BigRational,
    pub upper: BigRational,
}

/// Exact conductance and Cheeger bounds on the non-absolute spectral gap.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConductanceBounds {
    pub conductance: BigRational,
    pub gap: SpectralGapBounds,
}

/// Bounds on worst-start total-variation mixing time, expressed in steps or time units.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MixingTimeBounds {
    pub lower: Expr,
    pub upper: Expr,
}

impl MixingTimeBounds {
    /// Binary64 approximations to the exact expressions, not outward-rounded certificates.
    pub fn approximate(&self) -> Result<(f64, f64), MarkovError> {
        let precision = BinaryPrecision::new(80).expect("80 bits is a supported precision");
        let evaluate = |bound| -> Result<f64, MarkovError> {
            evaluate_real(bound, &BTreeMap::new(), precision)?
                .to_f64()
                .filter(|x| x.is_finite())
                .ok_or(MarkovError::NumericalRange)
        };
        Ok((evaluate(&self.lower)?, evaluate(&self.upper)?))
    }
}

pub(super) fn exact_gap(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
    variable: &Symbol,
) -> Result<Expr, MarkovError> {
    let conditions = matrix.domain_conditions().iter().cloned();
    let gap = if !continuous && structure.has_single_periodic_class() {
        zero()
    } else if matrix.rows() == 1 {
        if continuous {
            return Err(MarkovError::NoNonconstantMode);
        }
        one()
    } else if matrix.rows() == 2 {
        let exits = add([matrix.entry(0, 1)?, matrix.entry(1, 0)?]);
        if continuous {
            exits
        } else {
            complement(abs(complement(exits)))
        }
    } else {
        let stationary = if continuous { zero() } else { one() };
        let modes = spectral_matrix(matrix, continuous, false)?.eigenvalues(variable)?;
        let (stationary_modes, nonconstant): (Vec<_>, Vec<_>) = modes
            .into_iter()
            .partition(|(value, _)| value.without_conditions() == stationary);
        if stationary_modes.first().map(|(_, m)| *m) != Some(1) {
            return Err(MarkovError::StationaryEigenvalueUnavailable);
        }
        let extremum = if continuous {
            nonconstant
                .into_iter()
                .map(|(value, _)| neg(value))
                .reduce(maximum)
                .map(neg)
        } else {
            nonconstant
                .into_iter()
                .map(|(value, _)| abs(value))
                .reduce(maximum)
                .map(complement)
        };
        extremum.ok_or(MarkovError::NoNonconstantMode)?
    };
    Ok(gap.with_conditions(conditions))
}

pub(super) fn numeric_gap(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
) -> Result<SpectralGapBounds, MarkovError> {
    if !continuous && structure.has_single_periodic_class() {
        return Ok(point(BigRational::zero()));
    }
    if matrix.rows() == 1 {
        return if continuous {
            Err(MarkovError::NoNonconstantMode)
        } else {
            Ok(point(BigRational::one()))
        };
    }
    if matrix
        .iter_stored()
        .any(|(_, _, v)| v.as_rational().is_none())
    {
        return Err(MarkovError::NonRationalSpectrum);
    }
    if matrix.rows() == 2 {
        let exits = rational(&matrix.entry(0, 1)?)? + rational(&matrix.entry(1, 0)?)?;
        return Ok(point(if continuous {
            exits
        } else {
            BigRational::one() - (BigRational::one() - exits).abs()
        }));
    }
    let variable = Symbol::new("lambda");
    let characteristic =
        spectral_matrix(matrix, continuous, true)?.characteristic_polynomial(&variable)?;
    let mut roots = real_roots(&Polynomial::from_expr(&characteristic)?)?;
    roots.sort_by(|x, y| {
        x.isolating_interval()
            .lower()
            .cmp(y.isolating_interval().lower())
    });
    if continuous {
        let root = roots.get_mut(1).ok_or(MarkovError::NoNonconstantMode)?;
        return root_bounds(root);
    }
    roots
        .pop()
        .ok_or(MarkovError::StationaryEigenvalueUnavailable)?;
    let highest = roots.last_mut().ok_or(MarkovError::NoNonconstantMode)?;
    let high_abs = magnitude_bounds(highest)?;
    let low_abs = magnitude_bounds(&mut roots[0])?;
    let unit = BigRational::one();
    Ok(SpectralGapBounds {
        lower: &unit - high_abs.upper.max(low_abs.upper).min(unit.clone()),
        upper: &unit - high_abs.lower.max(low_abs.lower),
    })
}

pub(super) fn cheeger(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    stationary: &[Expr],
    limits: ConductanceLimits,
) -> Result<ConductanceBounds, MarkovError> {
    let n = matrix.rows();
    if n < 2 {
        return Err(MarkovError::NoNonconstantMode);
    }
    let pi = stationary
        .iter()
        .map(rational)
        .collect::<Result<Vec<_>, _>>()?;
    let mut flux = vec![Vec::new(); n];
    for (i, j, entry) in matrix.iter_stored() {
        check_cancelled()?;
        if i != j {
            flux[i].push((j, &pi[i] * rational(entry)?));
        }
    }
    let conductance =
        minimum_conductance(&pi, &flux, WorkGuard::with_limit(limits.max_search_nodes))?;
    let rate = if continuous {
        (0..n)
            .map(|i| rational(&matrix.entry(i, i)?).map(|value| -value))
            .collect::<Result<Vec<_>, MarkovError>>()?
            .into_iter()
            .max()
            .expect("nonempty matrix")
    } else {
        BigRational::one()
    };
    let two = BigRational::from_integer(2.into());
    let gap = SpectralGapBounds {
        lower: &conductance * &conductance / (&two * rate),
        upper: &two * &conductance,
    };
    Ok(ConductanceBounds { conductance, gap })
}

pub(super) fn mixing(
    matrix: &SymbolicExprMatrix,
    structure: &ChainStructure,
    continuous: bool,
    stationary: &[Expr],
    epsilon: f64,
) -> Result<MixingTimeBounds, MarkovError> {
    if !(0.0 < epsilon && epsilon < 0.5) {
        return Err(MarkovError::MixingTolerance);
    }
    if matrix.rows() == 1 {
        return Ok(MixingTimeBounds {
            lower: zero(),
            upper: zero(),
        });
    }
    if !continuous && structure.has_single_periodic_class() {
        return Err(MarkovError::Periodic);
    }
    let gap = numeric_gap(matrix, structure, continuous)?;
    if !gap.lower.is_positive() {
        return Err(MarkovError::SpectralResolution);
    }
    let pi_min = stationary
        .iter()
        .map(rational)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .min()
        .expect("nonempty stationary law");
    let epsilon = BigRational::from_float(epsilon).expect("validated tolerance is finite");
    let (log_tol, log_upper) = mixing_logs(
        Expr::from_normalized_rational(epsilon),
        Expr::from_normalized_rational(pi_min),
    );
    let expr = Expr::from_normalized_rational;
    if !continuous && gap.lower.is_one() {
        return Ok(MixingTimeBounds {
            lower: one(),
            upper: one(),
        });
    }
    Ok(relaxation_bounds(
        log_tol,
        log_upper,
        expr(gap.lower),
        expr(gap.upper),
        continuous,
    ))
}

pub(super) fn symbolic_mixing(
    gap: Expr,
    stationary: &[Expr],
    continuous: bool,
    epsilon: Expr,
) -> Result<MixingTimeBounds, MarkovError> {
    let epsilon = positive(epsilon, "mixing tolerance must be positive")?;
    let margin = positive(
        sub(rat(1, 2), epsilon.clone()),
        "mixing tolerance must be below one half",
    )?;
    let epsilon = epsilon.with_conditions(margin.domain_conditions().iter().cloned());
    if stationary.len() == 1 {
        let value = zero().with_conditions(epsilon.domain_conditions().iter().cloned());
        return Ok(MixingTimeBounds {
            lower: value.clone(),
            upper: value,
        });
    }
    let minimum = stationary
        .iter()
        .cloned()
        .map(neg)
        .reduce(maximum)
        .map(neg)
        .expect("nonempty stationary law");
    let (log_lower, log_upper) = mixing_logs(epsilon, minimum);
    Ok(relaxation_bounds(
        log_lower,
        log_upper,
        gap.clone(),
        gap,
        continuous,
    ))
}

fn relaxation_bounds(
    log_lower: Expr,
    log_upper: Expr,
    gap_lower: Expr,
    gap_upper: Expr,
    continuous: bool,
) -> MixingTimeBounds {
    let lower = div(log_lower, gap_upper.clone());
    let upper = div(log_upper, gap_lower);
    if continuous {
        MixingTimeBounds { lower, upper }
    } else {
        // γ ≤ −log(1−γ) ≤ γ/(1−γ); adding one bounds the integer ceiling.
        MixingTimeBounds {
            lower: mul([complement(gap_upper), lower]),
            upper: add([one(), upper]),
        }
    }
}

fn mixing_logs(epsilon: Expr, minimum: Expr) -> (Expr, Expr) {
    let lower = log(div(one(), mul([int(2), epsilon])));
    let upper = sub(lower.clone(), mul([rat(1, 2), log(minimum)]));
    (lower, upper)
}

fn spectral_matrix(
    matrix: &SymbolicExprMatrix,
    continuous: bool,
    numeric: bool,
) -> Result<SymbolicExprMatrix, MarkovError> {
    let mut exits = vec![Vec::new(); matrix.rows()];
    let mut entries = Vec::with_capacity(matrix.stored_entries() + matrix.rows());
    for (i, j, value) in matrix.iter_stored().filter(|(i, j, _)| i != j) {
        let value = if numeric {
            value.without_conditions()
        } else {
            value.clone()
        };
        exits[i].push(value.clone());
        entries.push((i, j, if continuous { neg(value) } else { value }));
    }
    for (i, edges) in exits.into_iter().enumerate() {
        let rate = add(edges);
        let diagonal = if continuous { rate } else { complement(rate) };
        entries.push((i, i, diagonal));
    }
    if !numeric {
        entries.push((
            0,
            0,
            zero().with_conditions(matrix.domain_conditions().iter().cloned()),
        ));
    }
    Ok(SymbolicExprMatrix::from_triplets(
        matrix.rows(),
        matrix.columns(),
        entries,
    )?)
}

fn maximum(a: Expr, b: Expr) -> Expr {
    if let (Some(a_value), Some(b_value)) = (a.as_rational(), b.as_rational()) {
        return if a_value >= b_value { a } else { b };
    }
    let difference = sub(a.clone(), b.clone());
    mul([rat(1, 2), add([a, b, abs(difference)])])
}

fn point(value: BigRational) -> SpectralGapBounds {
    SpectralGapBounds {
        lower: value.clone(),
        upper: value,
    }
}

fn root_bounds(root: &mut RealAlgebraic) -> Result<SpectralGapBounds, MarkovError> {
    if root.is_zero() {
        return Ok(point(BigRational::zero()));
    }
    let width = BigRational::new(1.into(), num_bigint::BigInt::from(1u8) << 64);
    refine_real_algebraic_to_width(root, &width, RealAlgebraicLimits::default())?;
    let interval = root.isolating_interval();
    Ok(SpectralGapBounds {
        lower: interval.lower().clone(),
        upper: interval.upper().clone(),
    })
}

fn magnitude_bounds(root: &mut RealAlgebraic) -> Result<SpectralGapBounds, MarkovError> {
    let bounds = root_bounds(root)?;
    let crosses_zero = !bounds.lower.is_positive() && !bounds.upper.is_negative();
    let (a, b) = (bounds.lower.abs(), bounds.upper.abs());
    let lower = if crosses_zero {
        BigRational::zero()
    } else {
        a.clone().min(b.clone())
    };
    Ok(SpectralGapBounds {
        lower,
        upper: a.max(b),
    })
}

// Reversibility makes flux an undirected edge weight. A connected sweep
// supplies both an incumbent and a branching order with early exposed edges.
fn sweep_cuts(
    pi: &[BigRational],
    flux: &[Vec<(usize, BigRational)>],
) -> Result<(Vec<usize>, BigRational), MarkovError> {
    let n = pi.len();
    let start = (0..n)
        .max_by_key(|&i| flux[i].len())
        .expect("nonempty chain");
    let mut order = vec![start];
    let mut position = vec![usize::MAX; n];
    position[start] = 0;
    let mut mass = BigRational::zero();
    let mut flow = BigRational::zero();
    let mut best = None;
    for k in 0..n - 1 {
        check_cancelled()?;
        let i = order[k];
        mass += &pi[i];
        for (j, weight) in &flux[i] {
            if position[*j] == usize::MAX {
                position[*j] = order.len();
                order.push(*j);
            }
            if position[*j] < k {
                flow -= weight;
            } else {
                flow += weight;
            }
        }
        let ratio = &flow / mass.clone().min(BigRational::one() - &mass);
        if best.as_ref().is_none_or(|old| &ratio < old) {
            best = Some(ratio);
        }
    }
    Ok((order, best.expect("at least two states")))
}

fn minimum_conductance(
    pi: &[BigRational],
    flux: &[Vec<(usize, BigRational)>],
    mut work: WorkGuard,
) -> Result<BigRational, MarkovError> {
    let (order, mut best) = sweep_cuts(pi, flux)?;
    let n = pi.len();
    let half = if pi.iter().all(|weight| weight == &pi[0]) {
        BigRational::new((n / 2).into(), n.into())
    } else {
        BigRational::new(1.into(), 2.into())
    };
    let mut cut = PartialCut {
        mass: [BigRational::zero(), BigRational::zero()],
        flow: BigRational::zero(),
        attached: vec![[BigRational::zero(), BigRational::zero()]; n],
    };
    // A cut and its complement have the same ratio. Fix the first state
    // and use explicit backtracking so search depth is not a machine limit.
    enum Branch {
        Assign(usize, usize),
        Undo(usize, usize),
    }
    let mut pending = vec![Branch::Assign(0, 0)];
    while let Some(step) = pending.pop() {
        let (depth, side) = match step {
            Branch::Assign(depth, side) => (depth, side),
            Branch::Undo(i, side) => {
                cut.mass[side] -= &pi[i];
                cut.flow -= &cut.attached[i][1 - side];
                for (j, weight) in &flux[i] {
                    cut.attached[*j][side] -= weight;
                }
                continue;
            }
        };
        work.tick()
            .map_err(|error| error.into_error(|limit| MarkovError::ConductanceLimit { limit }))?;
        if depth == 0 && dense_cut_certificate(pi, flux, &half, &best)? {
            break;
        }
        let i = order[depth];
        cut.mass[side] += &pi[i];
        cut.flow += &cut.attached[i][1 - side];
        for (j, weight) in &flux[i] {
            cut.attached[*j][side] += weight;
        }
        pending.push(Branch::Undo(i, side));
        let next = depth + 1;
        if next == n {
            let mass = (&cut.mass[0]).min(&cut.mass[1]);
            if !mass.is_zero() {
                best = best.min(&cut.flow / mass);
            }
        } else if cut.can_improve(&order[next..], pi, &half, &best)? {
            pending.push(Branch::Assign(next, 1));
            pending.push(Branch::Assign(next, 0));
        }
    }
    Ok(best)
}

// If every edge dominates c π_i π_j, a cut of smaller mass m has ratio
// at least c(1-m). This certifies even large uniform complete chains at the root.
fn dense_cut_certificate(
    pi: &[BigRational],
    flux: &[Vec<(usize, BigRational)>],
    half: &BigRational,
    best: &BigRational,
) -> Result<bool, MarkovError> {
    let c = best / (BigRational::one() - half);
    for (i, edges) in flux.iter().enumerate() {
        check_cancelled()?;
        if edges.len() != pi.len() - 1
            || edges
                .iter()
                .any(|(j, w)| *j > i && w < &(&c * &pi[i] * &pi[*j]))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

struct PartialCut {
    mass: [BigRational; 2],
    flow: BigRational,
    attached: Vec<[BigRational; 2]>,
}

impl PartialCut {
    fn can_improve(
        &self,
        remaining: &[usize],
        pi: &[BigRational],
        half: &BigRational,
        best: &BigRational,
    ) -> Result<bool, MarkovError> {
        let cap = BigRational::one() - (&self.mass[0]).max(&self.mass[1]);
        let threshold = best * half.min(&cap);
        let mut forced = self.flow.clone();
        if forced >= threshold {
            return Ok(false);
        }
        // Relax the undecided vertices independently, dropping edges among
        // them. Improvement needs flow - best * mass[s] < 0 for BOTH sides.
        let mut deficit = self.mass.each_ref().map(|m| &self.flow - best * m);
        for &i in remaining {
            check_cancelled()?;
            let [left, right] = &self.attached[i];
            forced += left.min(right);
            if forced >= threshold {
                return Ok(false);
            }
            let credit = best * &pi[i];
            deficit[0] += left.min(&(right - &credit));
            deficit[1] += right.min(&(left - credit));
        }
        Ok(deficit.iter().all(Signed::is_negative))
    }
}

fn rational(expression: &Expr) -> Result<BigRational, MarkovError> {
    expression
        .as_rational()
        .cloned()
        .ok_or(MarkovError::NonRationalSpectrum)
}
