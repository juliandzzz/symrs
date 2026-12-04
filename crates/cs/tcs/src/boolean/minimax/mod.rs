//! Exact minimax approximation on small, not necessarily symmetric cubes.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{LinearProgramLimits, LinearProgramOutcome, StandardFormLinearProgram};

use super::{normalize_rational, require_work_product, validate_cube_length};
use crate::{TcsError, TcsLimits};

/// A matching upper and lower bound on uniform error. Coefficient j corresponds
/// to the j-th subset mask in increasing numerical order among masks of weight
/// at most the requested degree. Signed point masses are in truth-table order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalshApproximation {
    pub coefficients: Vec<BigRational>,
    pub dual_mass: Vec<BigRational>,
    pub error: BigRational,
}

/// Minimizes `max_x |f(x) − sum_{|S|≤d} c_S (−1)^popcount(x&S)|` over Q.
/// The primal LP maximizes correlation subject to low-degree annihilation and
/// total variation ≤ 1; the LP dual gives the approximating polynomial. There
/// is no factor `2^-n` in the mass/correlation convention. In particular a
/// strictly positive optimum gives a dual witness of L1 norm exactly one.
pub fn minimax_walsh_approximation(
    values: &[BigRational],
    degree: usize,
    limits: &TcsLimits,
    simplex: LinearProgramLimits,
) -> Result<WalshApproximation, TcsError> {
    let masks = admissible_masks(values.len(), degree, limits)?;
    let count = values.len();
    let cols = count
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or(TcsError::LimitExceeded("signed cube masses"))?;
    let rows = masks.len() + 1;
    limits.require_matrix(rows, cols)?;
    require_work_product(limits, &[rows, cols])?;
    if cols > simplex.max_variables || rows > simplex.max_constraints {
        return Err(TcsError::LimitExceeded("minimax LP size"));
    }
    let mut matrix = vec![vec![BigRational::zero(); cols]; rows];
    for (&mask, row) in masks.iter().zip(&mut matrix) {
        for x in 0..count {
            row[x] = signed(mask, x, &BigRational::one());
            row[count + x] = -&row[x];
        }
    }
    matrix[masks.len()].fill(BigRational::one());
    let mut rhs = vec![BigRational::zero(); rows];
    rhs[masks.len()] = BigRational::one();
    let mut objective = normalized(values)?;
    objective.extend_from_within(..);
    for f in &mut objective[count..] {
        *f = -f.clone();
    }
    objective.push(BigRational::zero());
    let lp = StandardFormLinearProgram::new(matrix, rhs, objective)?;
    let LinearProgramOutcome::Optimal(proof) = lp.solve_with_limits(simplex)? else {
        return Err(TcsError::InvalidCertificate(
            "minimax LP has no finite optimum",
        ));
    };
    let dual_mass = proof.primal[..count]
        .iter()
        .zip(&proof.primal[count..])
        .map(|(p, n)| p - n)
        .collect();
    let approximation = WalshApproximation {
        error: proof.objective_value,
        coefficients: proof.boundedness.dual_multipliers[..masks.len()].to_vec(),
        dual_mass,
    };
    if !approximation.verify(values, degree, limits)? {
        return Err(TcsError::InvalidCertificate(
            "Walsh minimax witnesses disagree",
        ));
    }
    Ok(approximation)
}

impl WalshApproximation {
    /// Checks both witnesses directly on the cube, without invoking an LP solver.
    pub fn verify(
        &self,
        values: &[BigRational],
        degree: usize,
        limits: &TcsLimits,
    ) -> Result<bool, TcsError> {
        let masks = admissible_masks(values.len(), degree, limits)?;
        if self.coefficients.len() != masks.len() || self.dual_mass.len() != values.len() {
            return Ok(false);
        }
        require_work_product(limits, &[masks.len(), values.len()])?;
        let coefficients = normalized(&self.coefficients)?;
        let mass = normalized(&self.dual_mass)?;
        let error = normalize_rational(self.error.clone())?;
        let variation: BigRational = mass.iter().map(Signed::abs).sum();
        if error.is_negative() || variation > BigRational::one() {
            return Ok(false);
        }
        let mut moments = vec![BigRational::zero(); masks.len()];
        let mut correlation = BigRational::zero();
        for (x, (weight, f)) in mass.iter().zip(values).enumerate() {
            let f = normalize_rational(f.clone())?;
            correlation += weight * &f;
            let mut prediction = BigRational::zero();
            for ((moment, coefficient), &mask) in moments.iter_mut().zip(&coefficients).zip(&masks)
            {
                *moment += signed(mask, x, weight);
                prediction += signed(mask, x, coefficient);
            }
            if (f - prediction).abs() > error {
                return Ok(false);
            }
        }
        Ok(moments.iter().all(Zero::is_zero) && correlation == error)
    }
}

fn admissible_masks(
    count: usize,
    degree: usize,
    limits: &TcsLimits,
) -> Result<Vec<usize>, TcsError> {
    validate_cube_length(count, limits)?;
    limits.require_work(count)?;
    Ok((0..count)
        .filter(|m| m.count_ones() as usize <= degree)
        .collect())
}

fn normalized(values: &[BigRational]) -> Result<Vec<BigRational>, TcsError> {
    values.iter().cloned().map(normalize_rational).collect()
}

fn signed(mask: usize, x: usize, value: &BigRational) -> BigRational {
    if (mask & x).count_ones().is_multiple_of(2) {
        value.clone()
    } else {
        -value
    }
}

#[cfg(test)]
mod tests;
