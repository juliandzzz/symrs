//! Cartesian stencil assembly in row-major order (last coordinate contiguous).

use std::collections::BTreeMap;

use num_traits::{ToPrimitive, Zero};
use symrs::discretize::stencil::GridStencil;
use symrs_core::check_cancelled;

use super::{AssemblyError, LinearSystem, SparsityPattern, constraints, ensure_finite};

/// Extension used by taps outside the Cartesian grid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GridBoundary {
    /// All rows whose stencil would leave the grid must have prescribed values.
    Dirichlet,
    /// Periodic nodes do not include a second copy of the right endpoint.
    Periodic,
    /// Even reflection through each boundary node (zero outward derivative).
    HomogeneousNeumann,
}

/// Assemble `stencil(u) = forcing`. The sign and spacing come from the supplied
/// exact stencil. Prescribed `(flat index, value)` pairs override any extension.
pub fn assemble_stencil(
    stencil: &GridStencil,
    shape: &[usize],
    forcing: &[f64],
    boundary: GridBoundary,
    dirichlet: &[(usize, f64)],
) -> Result<LinearSystem, AssemblyError> {
    check_cancelled()?;
    if shape.len() != stencil.dimension() || shape.contains(&0) {
        return Err(AssemblyError::Mesh("invalid Cartesian dimensions"));
    }
    let n = shape
        .iter()
        .try_fold(1usize, |n, &k| n.checked_mul(k))
        .ok_or(AssemblyError::Size)?;
    SparsityPattern::check_dimensions(n, n)?;
    if forcing.len() != n {
        return Err(AssemblyError::Dimension("forcing values"));
    }
    ensure_finite(forcing)?;
    let fixed = constraints(n, dirichlet)?;
    let mut taps = Vec::new();
    for (offset, weight) in stencil.terms() {
        if weight.is_zero() {
            continue;
        }
        let value = weight
            .to_f64()
            .filter(|v| v.is_finite() && *v != 0.0)
            .ok_or(AssemblyError::Nonfinite)?;
        taps.push((offset, value));
    }
    let mut offsets = Vec::with_capacity(n + 1);
    let mut columns = Vec::new();
    let mut values = Vec::new();
    offsets.push(0);
    for (row, condition) in fixed.iter().enumerate() {
        check_cancelled()?;
        if condition.is_none() {
            let mut merged = BTreeMap::new();
            for &(offset, weight) in &taps {
                let j = neighbor(row, shape, offset, boundary)?;
                *merged.entry(j).or_insert(0.0) += weight;
            }
            for (j, a) in merged {
                columns.push(j);
                values.push(a);
            }
        }
        offsets.push(columns.len());
    }
    let pattern = SparsityPattern::from_csr(n, n, offsets, columns)?;
    LinearSystem::eliminate(&pattern, &values, forcing.to_vec(), &fixed)
}

fn neighbor(
    mut row: usize,
    shape: &[usize],
    offset: &[i32],
    boundary: GridBoundary,
) -> Result<usize, AssemblyError> {
    let mut j = 0;
    let mut stride = 1;
    for (&n, &delta) in shape.iter().zip(offset).rev() {
        let x = (row % n) as i128 + i128::from(delta);
        let width = n as i128;
        let index = match boundary {
            GridBoundary::Dirichlet if !(0..width).contains(&x) => {
                return Err(AssemblyError::Boundary(
                    "unconstrained row needs an exterior grid value",
                ));
            }
            GridBoundary::Dirichlet => x,
            GridBoundary::Periodic => x.rem_euclid(width),
            GridBoundary::HomogeneousNeumann if n == 1 => 0,
            GridBoundary::HomogeneousNeumann => {
                let period = 2 * (width - 1);
                let folded = x.rem_euclid(period);
                folded.min(period - folded)
            }
        };
        j += stride * index as usize;
        stride *= n;
        row /= n;
    }
    Ok(j)
}
