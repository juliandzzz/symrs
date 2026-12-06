//! Reversible-chain eigenvalue, conductance, and mixing bounds.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{
    BinaryPrecision, Polynomial, RealAlgebraic, RealAlgebraicLimits, SymbolicExprMatrix,
    evaluate_real, real_roots, refine_real_algebraic_to_width,
};
use symrs_core::{Expr, Symbol};

use super::{error::MarkovError, topology::ChainStructure};
use crate::expressions::{
    abs, add, complement, div, int, log, mul, neg, one, positive, rat, sub, zero,
};

const MAX_CONDUCTANCE_STATES: usize = 16;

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
) -> Result<ConductanceBounds, MarkovError> {
    let n = matrix.rows();
    if n > MAX_CONDUCTANCE_STATES {
        return Err(MarkovError::ConductanceLimit {
            limit: MAX_CONDUCTANCE_STATES,
        });
    }
    if n < 2 {
        return Err(MarkovError::NoNonconstantMode);
    }
    let pi = stationary
        .iter()
        .map(rational)
        .collect::<Result<Vec<_>, _>>()?;
    let mut flux = vec![Vec::new(); n];
    for (i, j, entry) in matrix.iter_stored() {
        if i != j {
            flux[i].push((j, &pi[i] * rational(entry)?));
        }
    }
    let conductance = (1..(1usize << n))
        .filter_map(|mask| cut_ratio(mask, &pi, &flux))
        .min()
        .expect("at least one singleton has stationary mass at most one half");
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

fn cut_ratio(
    mask: usize,
    pi: &[BigRational],
    flux: &[Vec<(usize, BigRational)>],
) -> Option<BigRational> {
    let contains = |i| mask & (1usize << i) != 0;
    let mass: BigRational = pi
        .iter()
        .enumerate()
        .filter(|(i, _)| contains(*i))
        .map(|(_, weight)| weight)
        .sum();
    if &mass + &mass > BigRational::one() {
        return None;
    }
    let flow: BigRational = flux
        .iter()
        .enumerate()
        .filter(|(i, _)| contains(*i))
        .flat_map(|(_, edges)| {
            edges
                .iter()
                .filter(|(j, _)| !contains(*j))
                .map(|(_, value)| value)
        })
        .sum();
    Some(flow / mass)
}

fn rational(expression: &Expr) -> Result<BigRational, MarkovError> {
    expression
        .as_rational()
        .cloned()
        .ok_or(MarkovError::NonRationalSpectrum)
}
