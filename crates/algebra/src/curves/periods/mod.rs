//! Numerical periods for real-branched hyperelliptic curves of genus one and two.

mod branch;
mod quadrature;

use super::CurveError;
use crate::univariate::UniPolynomial;
use branch::RealBranches;

/// Resource and discretization limits for [`hyperelliptic_periods`].
#[derive(Clone, Copy, Debug)]
pub struct PeriodLimits {
    max_coefficient_bits: u64,
    max_panels: u32,
    quadrature_tolerance: f64,
}

impl Default for PeriodLimits {
    fn default() -> Self {
        Self {
            max_coefficient_bits: 256,
            max_panels: 16_384,
            quadrature_tolerance: 1e-12,
        }
    }
}

impl PeriodLimits {
    /// Caps the bit length of each numerator and denominator of the input.
    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, bits: u64) -> Self {
        self.max_coefficient_bits = bits;
        self
    }

    /// Caps the number of quadrature panels per branch interval.
    #[must_use]
    pub const fn with_max_panels(mut self, panels: u32) -> Self {
        self.max_panels = panels;
        self
    }

    /// Sets the absolute quadrature discretization target in the internal affine chart.
    ///
    /// This does not bound roundoff or error amplification in the raw and normalized matrices.
    #[must_use]
    pub const fn with_quadrature_tolerance(mut self, tolerance: f64) -> Self {
        self.quadrature_tolerance = tolerance;
        self
    }
}

/// One complex period in double precision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PeriodComplex {
    pub re: f64,
    pub im: f64,
}

/// Period matrices in the canonical cycle convention of [`hyperelliptic_periods`].
#[derive(Clone, Debug)]
pub struct PeriodMatrix {
    a: Vec<Vec<PeriodComplex>>,
    b: Vec<Vec<PeriodComplex>>,
    normalized: Vec<Vec<PeriodComplex>>,
}

impl PeriodMatrix {
    pub fn genus(&self) -> usize {
        self.a.len()
    }

    /// `A`, with form index as row and cycle index as column.
    pub fn a(&self) -> &[Vec<PeriodComplex>] {
        &self.a
    }

    /// `B`, with form index as row and cycle index as column.
    pub fn b(&self) -> &[Vec<PeriodComplex>] {
        &self.b
    }

    /// `A⁻¹B`, purely imaginary in this cycle convention.
    ///
    /// Numerical symmetry and positive definiteness of its imaginary part are
    /// checked, not imposed by averaging the returned matrix.
    pub fn normalized(&self) -> &[Vec<PeriodComplex>] {
        &self.normalized
    }
}

/// Integrates `x^k dx/y`, `0 ≤ k < g`, on `y² = p(x)`.
///
/// The degree of `p` must be 3–6 and all finite roots must be real and simple.
/// With roots in increasing order, `c_j` lifts the interval from root `j` to
/// root `j+1` left-to-right on the sheet `y = sqrt(lc(p)) ∏ sqrt(z - root)`,
/// using upper-half-plane boundary values of the principal square roots, and
/// returns on the other sheet. With zero-based indices, the canonical cycles
/// are `a_j = c_(2j)` and `b_j = ∑_{k=j}^{g-1} c_(2k+1)`.
/// This orientation has `c_j · c_(j+1) = +1`, hence `a_i · b_j = δ_ij`.
/// Only finite intervals are needed, including when infinity is a branch point.
///
/// Root reality and simplicity are certified by exact arithmetic; integration
/// and normalization are numerical. Roots too close in the scaled chart,
/// out-of-range raw periods, or failed numerical Riemann checks are rejected.
///
/// # Errors
///
/// Returns [`CurveError::InvalidInput`] for a zero or nonsquarefree polynomial,
/// zero panel cap, or a discretization target outside `[64 ε, 10⁻⁴]`, where
/// `ε = f64::EPSILON`. Returns [`CurveError::Unsupported`] for other degrees or
/// uncertified branch reality, [`CurveError::LimitExceeded`] when a resource
/// cap is reached, and [`CurveError::Arithmetic`] on numerical breakdown.
pub fn hyperelliptic_periods(
    polynomial: &UniPolynomial,
    limits: PeriodLimits,
) -> Result<PeriodMatrix, CurveError> {
    const MIN_TOLERANCE: f64 = 64.0 * f64::EPSILON;
    if limits.max_panels == 0 || !(MIN_TOLERANCE..=1e-4).contains(&limits.quadrature_tolerance) {
        return Err(CurveError::InvalidInput("invalid period quadrature limits"));
    }
    let branches = RealBranches::new(polynomial, limits.max_coefficient_bits)?;
    let genus = branches.genus();
    let (a, b) = canonical_integrals(&branches, genus, limits)?;
    let normalized = normalize(a, b, genus, limits.quadrature_tolerance)?;
    let raw_a = raw_periods(&branches, a, genus)?;
    let raw_b = raw_periods(&branches, b, genus)?;
    Ok(PeriodMatrix {
        a: phased_rows(raw_a, genus, branches.phase()),
        b: phased_rows(raw_b, genus, (branches.phase() + 1) % 4),
        normalized: phased_rows(normalized, genus, 1),
    })
}

// Internally store matrices by column, each column being the moments of one cycle.
// The a- and b-columns have a common phase within each family, with phase(b) = i*phase(a).
type Columns = [[f64; 2]; 2];

fn canonical_integrals(
    branches: &RealBranches,
    genus: usize,
    limits: PeriodLimits,
) -> Result<(Columns, Columns), CurveError> {
    let mut a = [[0.0; 2]; 2];
    let mut b = [[0.0; 2]; 2];
    let mut tail = [0.0; 2];
    for j in (0..genus).rev() {
        let integrate = |interval| {
            branches.cycle_moments(interval, limits.max_panels, limits.quadrature_tolerance)
        };
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        a[j] = integrate(2 * j)?.map(|value| sign * value);
        let odd = integrate(2 * j + 1)?;
        tail = std::array::from_fn(|i| sign.mul_add(odd[i], tail[i]));
        b[j] = tail;
    }
    Ok((a, b))
}

fn normalize(a: Columns, b: Columns, genus: usize, tolerance: f64) -> Result<Columns, CurveError> {
    if genus == 1 {
        let tau = b[0][0] / a[0][0];
        if tau.is_finite() && tau > 0.0 {
            return Ok([[tau, 0.0], [0.0; 2]]);
        }
        return Err(CurveError::Arithmetic(
            "failed positivity check for elliptic periods",
        ));
    }

    let [[a00, a10], [a01, a11]] = a;
    let determinant = a00.mul_add(a11, -a01 * a10);
    let norm = (a00.abs() + a01.abs()).max(a10.abs() + a11.abs());
    let adjugate_norm = (a11.abs() + a01.abs()).max(a10.abs() + a00.abs());
    if determinant.abs() <= 1024.0 * f64::EPSILON * norm * adjugate_norm {
        return Err(CurveError::Arithmetic("a-period matrix is ill-conditioned"));
    }
    let tau = b.map(|[b0, b1]| {
        [
            a11.mul_add(b0, -a01 * b1) / determinant,
            a00.mul_add(b1, -a10 * b0) / determinant,
        ]
    });
    check_riemann(tau, tolerance)?;
    Ok(tau)
}

fn check_riemann(tau: Columns, tolerance: f64) -> Result<(), CurveError> {
    let [[d0, lower], [upper, d1]] = tau;
    let scale = tau.into_iter().flatten().map(f64::abs).fold(1.0, f64::max);
    let difference = (upper - lower).abs();
    let roundoff = 128.0 * f64::EPSILON * scale;
    if !tau.into_iter().flatten().all(f64::is_finite)
        || difference > 32.0 * tolerance * scale + roundoff
    {
        return Err(CurveError::Arithmetic(
            "failed numerical Riemann symmetry check",
        ));
    }
    // Test the Hermitian part minus a margin for observed asymmetry and roundoff.
    let off = upper.midpoint(lower);
    let margin = 0.5 * difference + roundoff;
    let d0 = d0 - margin;
    let d1 = d1 - margin;
    if d0 <= 0.0 || d1 <= 0.0 || d0.mul_add(d1, -off * off) <= 0.0 {
        return Err(CurveError::Arithmetic(
            "imaginary part of normalized periods is not numerically positive definite",
        ));
    }
    Ok(())
}

fn raw_periods(
    branches: &RealBranches,
    periods: Columns,
    genus: usize,
) -> Result<Columns, CurveError> {
    let mut result = [[0.0; 2]; 2];
    for j in 0..genus {
        result[j] = branches.unscale(periods[j])?;
    }
    Ok(result)
}

fn phased_rows(columns: Columns, genus: usize, phase: usize) -> Vec<Vec<PeriodComplex>> {
    (0..genus)
        .map(|i| {
            columns[..genus]
                .iter()
                .map(|column| {
                    let value = column[i];
                    let (re, im) = match phase {
                        0 => (value, 0.0),
                        1 => (0.0, value),
                        2 => (-value, 0.0),
                        3 => (0.0, -value),
                        _ => unreachable!("phase is a power of i modulo four"),
                    };
                    PeriodComplex { re, im }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests;
