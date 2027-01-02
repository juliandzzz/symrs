//! Numerical Gram proposals for scalar SOS. Only exact rational replay can certify a result.

use std::f64::consts::SQRT_2;

use num_traits::{ToPrimitive, Zero};
use symrs::Polynomial;
use symrs_core::check_cancelled;

use super::basis::Terms;
use super::rounding::{self, Projection};
use super::{Result, SosCertificate, SosError, SosOptions, SosSparsity, gram_columns};
use crate::polynomial::ExpansionError;

/// A numerical proposal is not evidence of feasibility or infeasibility.
pub trait ExternalSdpOracle {
    /// Return a square Gram matrix in the supplied coordinate order, or `Ok(None)`
    /// if the solver is unavailable, inconclusive, or reports infeasibility.
    /// Use `Err` for fatal errors. Numerical range and resource exhaustion
    /// during the external attempt allow native search to proceed.
    fn gram_candidate(&self, problem: GramSdp) -> Result<Option<Vec<Vec<f64>>>>;
}

/// Zero-objective feasibility `A x + s = b`, with `A` in zero-based CSC format.
/// The cones are a zero cone of size `equalities` followed by a PSD triangle
/// of order `dimension`. `x` packs the upper triangle **column by column**,
/// multiplying off-diagonal entries by √2. Each column has one coefficient
/// equation and one negative identity entry, making the PSD slack equal to `x`.
#[derive(Debug)]
#[non_exhaustive]
pub struct GramSdp {
    pub dimension: usize,
    pub equalities: usize,
    pub colptr: Vec<usize>,
    pub rowval: Vec<usize>,
    pub nzval: Vec<f64>,
    pub b: Vec<f64>,
    pub max_iterations: usize,
}

/// Adapt an in-process Clarabel solve to a Gram oracle without linking a solver.
/// Supply zero `P` and `q`, use `ZeroConeT` then `PSDTriangleConeT`, and return
/// the primal `x` vector, not the dual vector or the complete slack.
#[derive(Clone, Debug)]
pub struct ClarabelBackend<F> {
    solve: F,
}

impl<F: Fn(GramSdp) -> Result<Option<Vec<f64>>>> ClarabelBackend<F> {
    pub fn new(solve: F) -> Self {
        Self { solve }
    }
}

impl<F: Fn(GramSdp) -> Result<Option<Vec<f64>>>> ExternalSdpOracle for ClarabelBackend<F> {
    fn gram_candidate(&self, problem: GramSdp) -> Result<Option<Vec<Vec<f64>>>> {
        let n = problem.dimension;
        let candidate = (self.solve)(problem);
        check_cancelled()?;
        let Some(packed) = candidate? else {
            return Ok(None);
        };
        if packed.len() != gram_columns(n)? {
            return Ok(None);
        }
        super::check_workspace::<f64>(n, n)?;
        let mut gram = vec![vec![0.0; n]; n];
        for j in 0..n {
            check_cancelled()?;
            let start = gram_columns(j)?;
            for (i, &value) in packed[start..=start + j].iter().enumerate() {
                let entry = if i == j { value } else { value / SQRT_2 };
                gram[i][j] = entry;
                gram[j][i] = entry;
            }
        }
        Ok(Some(gram))
    }
}

/// Try one external Newton-basis Gram proposal before native SOS search.
/// The proposal must survive rational projection, exact PSD factorization and
/// polynomial reconstruction. A malformed matrix, a failed recovery or no
/// proposal leaves the native search budget intact. Explicit sparse modes and
/// bases exceeding the dense column budget go directly to native search.
///
/// # Errors
/// Propagates cancellation, invalid inputs, fatal oracle errors and native
/// resource failures. `Ok(None)` is inconclusive, never a proof of non-SOS.
pub fn decompose_sos_with_oracle(
    polynomial: &Polynomial,
    options: SosOptions,
    oracle: &dyn ExternalSdpOracle,
) -> Result<Option<SosCertificate>> {
    let mut work = options.work();
    let Some((target, multiplier)) = super::sos_basis(polynomial, options, &mut work)? else {
        return Ok(None);
    };
    if matches!(options.sparsity, SosSparsity::Auto | SosSparsity::Dense) {
        match try_external(polynomial, &target, &multiplier.basis, options, oracle) {
            Ok(Some(proof)) => return Ok(Some(proof)),
            Ok(None)
            | Err(
                SosError::NumericalRange
                | SosError::AllocationLimit
                | SosError::Expansion(ExpansionError::Limit(_)),
            ) => {}
            Err(error) => return Err(error),
        }
    }
    super::solve_sos(polynomial, &[], options, target, multiplier, &mut work)
}

fn try_external(
    polynomial: &Polynomial,
    target: &Terms,
    basis: &[Vec<u32>],
    options: SosOptions,
    oracle: &dyn ExternalSdpOracle,
) -> Result<Option<SosCertificate>> {
    let n = basis.len();
    let columns = gram_columns(n)?;
    if columns == 0 || columns > options.max_columns {
        return Ok(None);
    }
    let variables = polynomial.variables();
    rounding::check_gram_workspace(n, variables.len())?;
    let mut work = options.work();
    work.charge(columns)?;
    let Some(projection) = Projection::for_basis(basis, target)? else {
        return Ok(None);
    };
    let problem = GramSdp::from_projection(n, columns, &projection, options.max_iterations)?;
    check_cancelled()?;
    let result = oracle.gram_candidate(problem);
    check_cancelled()?;
    let Some(gram) = result? else {
        return Ok(None);
    };
    let candidate = match rounding::pack_candidate(n, &gram, &mut work) {
        Ok(entries) => entries,
        Err(SosError::Input(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    projection.recover_checked(
        polynomial,
        variables,
        basis,
        &candidate,
        options.max_denominator.ilog2(),
        &mut work,
    )
}

impl GramSdp {
    fn from_projection(
        dimension: usize,
        columns: usize,
        projection: &Projection,
        max_iterations: usize,
    ) -> Result<Self> {
        let equalities = projection.equations().len();
        let rows = equalities
            .checked_add(columns)
            .ok_or(SosError::AllocationLimit)?;
        let nnz = columns.checked_mul(2).ok_or(SosError::AllocationLimit)?;
        super::check_workspace::<f64>(nnz, 1)?;
        super::check_workspace::<usize>(nnz, 1)?;
        let mut b = vec![0.0; rows];
        let mut equation = vec![0; columns];
        for (row, (target, indices)) in projection.equations().enumerate() {
            check_cancelled()?;
            b[row] = target
                .to_f64()
                .filter(|v| v.is_finite() && (*v != 0.0 || target.is_zero()))
                .ok_or(SosError::NumericalRange)?;
            for &(index, _) in indices {
                equation[index] = row;
            }
        }
        // Projection packs by rows; Clarabel packs by columns. In svec units
        // the off-diagonal coefficient is 2 / √2 rather than 2.
        let mut rowval = vec![0; nnz];
        let mut nzval = vec![-1.0; nnz];
        for ((i, j), row) in rounding::upper_triangle(dimension).zip(equation) {
            check_cancelled()?;
            let column = gram_columns(j)? + i;
            rowval[2 * column] = row;
            rowval[2 * column + 1] = equalities + column;
            nzval[2 * column] = if i == j { 1.0 } else { SQRT_2 };
        }
        Ok(Self {
            dimension,
            equalities,
            colptr: (0..=nnz).step_by(2).collect(),
            rowval,
            nzval,
            b,
            max_iterations,
        })
    }
}
