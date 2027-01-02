use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::solving::linear_program::{
    LinearProgramError, LinearProgramOutcome, StandardFormLinearProgram,
};
use symrs::{Expr, Polynomial, Symbol};

use crate::polynomial::Work;

use super::{Result, SosError};

pub(super) fn validate_variables(variables: &[Symbol]) -> Result<()> {
    symrs_core::check_cancelled()?;
    if variables.iter().collect::<BTreeSet<_>>().len() != variables.len() {
        return Err(SosError::Input("variables must be distinct"));
    }
    Ok(())
}

pub(super) fn validate_polynomial(polynomial: &Polynomial, work: &mut Work) -> Result<()> {
    work.validate(polynomial)?;
    let variables = polynomial.variables();
    if variables.windows(2).any(|pair| pair[0] >= pair[1])
        || polynomial
            .terms()
            .any(|(powers, c)| powers.len() != variables.len() || c.is_zero())
    {
        return Err(SosError::Input("malformed sparse polynomial"));
    }
    if polynomial.terms().any(|(_, c)| !c.denom().is_positive()) {
        return Err(SosError::Input("rational denominators must be positive"));
    }
    for (powers, _) in polynomial.terms() {
        powers
            .iter()
            .copied()
            .try_fold(0u32, u32::checked_add)
            .ok_or(SosError::DegreeLimit)?;
    }
    Ok(())
}

pub(super) type Terms = BTreeMap<Vec<u32>, BigRational>;

pub(super) fn degree(terms: &Terms) -> u32 {
    terms
        .keys()
        .map(|powers| powers.iter().sum())
        .max()
        .unwrap_or(0)
}

pub(super) fn polynomial_degree(p: &Polynomial) -> u32 {
    p.terms()
        .map(|(powers, _)| powers.iter().sum())
        .max()
        .unwrap_or(0)
}

pub(super) fn terms_in(polynomial: &Polynomial, variables: &[Symbol]) -> Terms {
    if polynomial.variables() == variables {
        return polynomial
            .terms()
            .map(|(powers, c)| (powers.to_vec(), c.clone()))
            .collect();
    }
    let indices: Vec<_> = polynomial
        .variables()
        .iter()
        .map(|variable| {
            variables
                .iter()
                .position(|v| v == variable)
                .expect("validated ring")
        })
        .collect();
    polynomial
        .terms()
        .map(|(powers, coefficient)| {
            let mut lifted = vec![0; variables.len()];
            for (&index, &power) in indices.iter().zip(powers) {
                lifted[index] = power;
            }
            (lifted, coefficient.clone())
        })
        .collect()
}

pub(super) fn polynomial_from_terms(variables: &[Symbol], terms: Terms) -> Result<Polynomial> {
    symrs_core::check_cancelled()?;
    let expression = Expr::add(terms.into_iter().filter(|(_, c)| !c.is_zero()).map(
        |(powers, coefficient)| {
            assert_eq!(powers.len(), variables.len());
            Expr::mul(
                std::iter::once(Expr::from_normalized_rational(coefficient)).chain(
                    variables
                        .iter()
                        .zip(powers)
                        .filter(|(_, p)| *p != 0)
                        .map(|(s, p)| {
                            Expr::pow(Expr::symbol(s.name()), p).expect("positive integer power")
                        }),
                ),
            )
        },
    ));
    Ok(Polynomial::from_expr(&expression)?)
}

pub(super) fn add_powers(lhs: &[u32], rhs: &[u32]) -> Vec<u32> {
    assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs).map(|(&a, &b)| a + b).collect()
}

pub(super) fn subtract_powers(powers: &[u32], factor: &[u32]) -> Option<Vec<u32>> {
    powers
        .iter()
        .zip(factor)
        .map(|(p, q)| p.checked_sub(*q))
        .collect()
}

// An inner relaxation: require every term of m² g to occur in the target.
// A missing diagonal may cancel, so failure must leave the full search intact.
pub(super) fn supported_diagonals(
    target: &BTreeSet<Vec<u32>>,
    factor: &Terms,
    limit: usize,
    work: &mut Work,
) -> Result<Vec<Vec<u32>>> {
    let mut basis = Vec::new();
    // Anchor at maximum degree: every shifted term then has degree at most
    // that of the matched target monomial, so its exponents fit in u32.
    work.charge(factor.len())?;
    let Some(anchor) = factor.keys().max_by_key(|p| p.iter().sum::<u32>()) else {
        return Ok(basis);
    };
    for powers in target {
        work.charge(anchor.len().saturating_mul(factor.len()))?;
        let Some(mut shift) = subtract_powers(powers, anchor) else {
            continue;
        };
        if shift.iter().any(|e| !e.is_multiple_of(2))
            || !factor
                .keys()
                .all(|p| target.contains(&add_powers(p, &shift)))
        {
            continue;
        }
        if basis.len() == limit {
            return Err(SosError::ColumnLimit(limit));
        }
        check_basis_size(basis.len() + 1, shift.len())?;
        shift.iter_mut().for_each(|p| *p /= 2);
        basis.push(shift);
    }
    Ok(basis)
}

pub(super) fn bounded(
    arity: usize,
    minimum: u32,
    maximum: u32,
    limit: usize,
    work: &mut Work,
) -> Result<Vec<Vec<u32>>> {
    symrs_core::check_cancelled()?;
    // Putinar includes the constant, Lyapunov excludes it. The dense count is
    // C(arity + maximum, maximum), before omitting the constant if necessary.
    if minimum > maximum {
        return Ok(Vec::new());
    }
    let count = monomial_count(arity, maximum).ok_or(SosError::ColumnLimit(limit))?;
    let omitted = if minimum == 0 {
        0
    } else {
        monomial_count(arity, minimum - 1).ok_or(SosError::ColumnLimit(limit))?
    };
    if count - omitted > limit {
        return Err(SosError::ColumnLimit(limit));
    }
    check_basis_size(count - omitted, arity)?;
    enumerate(
        &vec![0; arity],
        &vec![maximum; arity],
        minimum,
        maximum,
        work,
        |_, _| Ok(true),
        limit,
    )
}

pub(super) fn homogeneous(
    axes: &[bool],
    degree: u32,
    limit: usize,
    work: &mut Work,
) -> Result<Vec<Vec<u32>>> {
    let upper: Vec<_> = axes.iter().map(|&on| if on { degree } else { 0 }).collect();
    enumerate(
        &vec![0; axes.len()],
        &upper,
        degree,
        degree,
        work,
        |_, _| Ok(true),
        limit,
    )
}

pub(super) fn monomial_count(arity: usize, maximum: u32) -> Option<usize> {
    let degree = maximum as usize;
    let n = arity.checked_add(degree)?;
    // The accumulator fits usize at every step. Widen *before* multiplying
    // so the exact division cannot cause a false overflow.
    (1..=arity.min(degree)).try_fold(1usize, |count, i| {
        usize::try_from((count as u128) * ((n - i + 1) as u128) / (i as u128)).ok()
    })
}

fn check_basis_size(count: usize, arity: usize) -> Result<()> {
    super::check_workspace::<u32>(count, arity)?;
    super::check_workspace::<Vec<u32>>(count, 1)
}

pub(super) fn newton(target: &Terms, limit: usize, work: &mut Work) -> Result<Vec<Vec<u32>>> {
    let Some(first) = target.keys().next() else {
        return Ok(Vec::new());
    };
    let mut lower = first.clone();
    let mut upper = first.clone();
    let mut minimum = u32::MAX;
    let mut maximum = 0;
    let support: BTreeSet<_> = target.keys().collect();
    for powers in &support {
        symrs_core::check_cancelled()?;
        let total = powers.iter().sum();
        minimum = minimum.min(total);
        maximum = maximum.max(total);
        for ((lo, hi), &p) in lower.iter_mut().zip(&mut upper).zip(*powers) {
            *lo = (*lo).min(p);
            *hi = (*hi).max(p);
        }
    }
    // The convex hull of the axis points at the two extreme total degrees
    // is the whole slab {x >= 0 : min <= |x| <= max}. No per-point LP.
    let mut vertex = vec![0; lower.len()];
    let mut slab = true;
    for i in 0..vertex.len() {
        work.charge(vertex.len())?;
        vertex[i] = minimum;
        slab &= support.contains(&vertex);
        vertex[i] = maximum;
        slab &= support.contains(&vertex);
        if !slab {
            break;
        }
        vertex[i] = 0;
    }
    if slab && minimum == 0 {
        return bounded(lower.len(), 0, maximum / 2, limit, work);
    }
    for p in &mut lower {
        *p = p.div_ceil(2);
    }
    for p in &mut upper {
        *p /= 2;
    }
    let mut matrix = None;
    enumerate(
        &lower,
        &upper,
        minimum.div_ceil(2),
        maximum / 2,
        work,
        |powers, work| {
            let doubled = add_powers(powers, powers);
            if slab || support.contains(&doubled) {
                return Ok(true);
            }
            work.charge((lower.len() + 1).saturating_mul(support.len()))?;
            // An exact two-vertex convex combination avoids a full LP for
            // the mixed terms of a sparse quartic with pure fourth powers.
            let mut other = Vec::with_capacity(doubled.len());
            for p in &support {
                symrs_core::check_cancelled()?;
                other.clear();
                for (&d, &a) in doubled.iter().zip(*p) {
                    let Ok(b) = u32::try_from(2 * i64::from(d) - i64::from(a)) else {
                        break;
                    };
                    other.push(b);
                }
                if other.len() == doubled.len() && support.contains(&other) {
                    return Ok(true);
                }
            }
            // Most sparse supports need no LP. Materialize its dense matrix only
            // when the cheap membership and midpoint tests are inconclusive.
            super::check_workspace::<BigRational>(lower.len() + 1, support.len())?;
            let matrix = matrix.get_or_insert_with(|| {
                let mut rows = vec![vec![BigRational::one(); support.len()]];
                rows.extend(
                    (0..lower.len()).map(|i| support.iter().map(|p| rational(p[i])).collect()),
                );
                rows
            });
            let rhs = std::iter::once(BigRational::one())
                .chain(doubled.into_iter().map(rational))
                .collect();
            let lp = StandardFormLinearProgram::new(
                matrix.clone(),
                rhs,
                vec![BigRational::zero(); support.len()],
            )
            .map_err(SosError::NewtonPolytope)?;
            match lp.solve() {
                Ok(LinearProgramOutcome::Optimal(_)) => Ok(true),
                Ok(LinearProgramOutcome::Infeasible(_)) => Ok(false),
                Ok(LinearProgramOutcome::Unbounded(_)) => unreachable!("zero objective is bounded"),
                Err(LinearProgramError::Cancelled(e)) => Err(e.into()),
                Err(e) => Err(SosError::NewtonPolytope(e)),
            }
        },
        limit,
    )
}

fn enumerate(
    lower: &[u32],
    upper: &[u32],
    minimum: u32,
    maximum: u32,
    work: &mut Work,
    mut keep: impl FnMut(&[u32], &mut Work) -> Result<bool>,
    limit: usize,
) -> Result<Vec<Vec<u32>>> {
    let mut result = Vec::new();
    if minimum > maximum || lower.iter().zip(upper).any(|(lo, hi)| lo > hi) {
        return Ok(result);
    }
    // Iterative lexicographic traversal: arity is not bounded by the call stack.
    // Start at the lower corner and reset each exhausted suffix to its minimum.
    let Some(mut total) = lower.iter().copied().try_fold(0u32, u32::checked_add) else {
        return Ok(result);
    };
    if total > maximum {
        return Ok(result);
    }
    let mut path = lower.to_vec();
    loop {
        work.charge(1)?;
        if total >= minimum && keep(&path, work)? {
            if result.len() == limit {
                return Err(SosError::ColumnLimit(limit));
            }
            check_basis_size(result.len() + 1, path.len())?;
            result.push(path.clone());
        }
        let mut i = path.len();
        loop {
            if i == 0 {
                return Ok(result);
            }
            i -= 1;
            if path[i] < upper[i] && total < maximum {
                path[i] += 1;
                total += 1;
                break;
            }
            total -= path[i] - lower[i];
            path[i] = lower[i];
        }
    }
}

pub(super) fn rational(value: u32) -> BigRational {
    BigRational::from_integer(value.into())
}
