//! Polyhedral continuation for square sparse systems in the complex torus.
//!
//! A successful solve attains the exact BKK bound with pairwise disjoint,
//! simple torus roots. Singular, escaping, or numerically unresolved paths
//! cannot produce an uncertified answer.

mod binomial;
mod mixed;
mod tracking;
mod triangular;

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use symrs_algebra::Polynomial;
use symrs_algebra::ball::ComplexBall;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_algebra::linear::normal_forms::NormalFormLimits;
use symrs_core::Symbol;
use thiserror::Error;

pub use binomial::{BinomialStart, binomial_starts};
pub use mixed::{MixedCell, mixed_cells, mixed_volume, newton_polytope};

/// Limits for exact subdivision, start enumeration, and certified tracking.
#[derive(Clone, Copy, Debug)]
pub struct HomotopyLimits {
    max_cell_candidates: u64,
    max_lift_attempts: u32,
    max_paths: usize,
    max_steps_per_path: usize,
    max_newton_iterations: usize,
    precision: Option<BinaryPrecision>,
    normal_forms: Option<NormalFormLimits>,
}

impl Default for HomotopyLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl HomotopyLimits {
    /// Removes work limits, retaining the default 80-bit certification grid.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_cell_candidates: u64::MAX,
            max_lift_attempts: u32::MAX,
            max_paths: usize::MAX,
            max_steps_per_path: usize::MAX,
            max_newton_iterations: usize::MAX,
            precision: None,
            normal_forms: None,
        }
    }

    #[must_use]
    pub const fn with_max_cell_candidates(mut self, count: u64) -> Self {
        self.max_cell_candidates = count;
        self
    }

    #[must_use]
    pub const fn with_max_lift_attempts(mut self, count: u32) -> Self {
        self.max_lift_attempts = count;
        self
    }

    #[must_use]
    pub const fn with_max_paths(mut self, count: usize) -> Self {
        self.max_paths = count;
        self
    }

    #[must_use]
    pub const fn with_max_steps_per_path(mut self, count: usize) -> Self {
        self.max_steps_per_path = count;
        self
    }

    #[must_use]
    pub const fn with_max_newton_iterations(mut self, count: usize) -> Self {
        self.max_newton_iterations = count;
        self
    }

    /// Sets the initial certification grid. Unresolved endpoints can refine it.
    #[must_use]
    pub const fn with_precision(mut self, precision: BinaryPrecision) -> Self {
        self.precision = Some(precision);
        self
    }

    /// Sets the limits on both Smith and Hermite reductions.
    #[must_use]
    pub const fn with_normal_form_limits(mut self, limits: NormalFormLimits) -> Self {
        self.normal_forms = Some(limits);
        self
    }

    fn normal_form_limits(self) -> NormalFormLimits {
        self.normal_forms.unwrap_or_else(|| {
            NormalFormLimits::default()
                .with_max_matrix_entries(usize::MAX)
                .with_max_operations(usize::MAX)
                .with_max_polynomial_degree(usize::MAX)
                .with_max_coefficient_bits(u64::MAX)
        })
    }

    fn precision(self) -> BinaryPrecision {
        self.precision
            .unwrap_or_else(|| BinaryPrecision::new(80).expect("valid default ball precision"))
    }
}

/// Invalid inputs, exhausted budgets, or a failed completeness certificate.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum HomotopyError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("invalid Newton support or square polynomial system")]
    InvalidSupport,
    #[error("expected a nonsingular square binomial exponent matrix and matching nonzero ratios")]
    InvalidBinomial,
    #[error("homotopy resource limit: {0}")]
    ResourceLimit(&'static str),
    #[error("could not find a fine regular mixed subdivision within the lifting budget")]
    DegenerateLifting,
    #[error("a homotopy exponent exceeds its supported range")]
    ExponentOverflow,
    #[error("could not certify path {path} of mixed cell {cell}")]
    PathTracking { cell: usize, path: usize },
    #[error("certified endpoint boxes overlap; a complete distinct torus root set was not proved")]
    OverlappingRoots,
    #[error(transparent)]
    Ball(#[from] symrs_algebra::ball::Error),
    #[error(transparent)]
    NormalForm(#[from] symrs_algebra::linear::normal_forms::NormalFormError),
    #[error(transparent)]
    Polyhedron(#[from] super::polyhedra::PolyhedronError),
    #[error(transparent)]
    LinearProgram(super::linear_program::LinearProgramError),
}

pub type Result<T> = std::result::Result<T, HomotopyError>;

/// A box containing exactly one nonsingular torus root, in input variable order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CertifiedRoot(Vec<ComplexBall>);

impl CertifiedRoot {
    #[must_use]
    pub fn coordinates(&self) -> &[ComplexBall] {
        &self.0
    }

    /// Whether a coordinate separates the boxes, or their dimensions differ.
    #[must_use]
    pub fn disjoint(&self, other: &Self) -> bool {
        self.0.len() != other.0.len() || self.0.iter().zip(&other.0).any(|(x, y)| x.disjoint(y))
    }
}

/// Certifies a complete set of simple torus roots.
///
/// Triangular systems can attain the mixed volume directly by successive
/// interval root isolation. Otherwise, numerical continuation proposes candidates;
/// interval Krawczyk inclusion proves the roots independently of path accuracy.
/// Returns an error, not partial roots, if the BKK bound cannot be
/// attained with pairwise disjoint boxes. Roots on coordinate hyperplanes and
/// positive-dimensional solution sets are not computed.
///
/// # Errors
///
/// Rejects invalid supports and exhausted limits, or returns a typed error if
/// no attempted deformation yields a complete certified root set.
pub fn polyhedral_homotopy(
    polynomials: &[Polynomial],
    variables: &[Symbol],
    limits: HomotopyLimits,
) -> Result<Vec<CertifiedRoot>> {
    symrs_core::check_cancelled()?;
    let system = OrderedSystem::new(polynomials, variables)?;
    if variables.len() > 1
        && let Some(roots) = system.triangular_roots(polynomials, variables, limits)?
    {
        return Ok(roots);
    }
    let cells = mixed_cells(&system.supports, limits)?;
    let path_count = cells
        .iter()
        .map(MixedCell::volume)
        .sum::<BigInt>()
        .to_usize()
        .filter(|&count| count <= limits.max_paths)
        .ok_or(HomotopyError::ResourceLimit("paths"))?;
    let starts = cells
        .iter()
        .map(|cell| system.starts(cell, limits))
        .collect::<Result<Vec<_>>>()?;
    let mut failure = HomotopyError::OverlappingRoots;
    // A nonreal arc can avoid discriminant crossings on the real segment.
    for bend in [0.75, 0.25, 1.0, 0.125] {
        match system.track(&cells, &starts, bend, path_count, limits) {
            Ok(roots) => return Ok(roots),
            Err(error @ (HomotopyError::PathTracking { .. } | HomotopyError::OverlappingRoots)) => {
                failure = error;
            }
            Err(error) => return Err(error),
        }
    }
    Err(failure)
}

struct OrderedSystem {
    supports: Vec<Vec<Vec<u32>>>,
    coefficients: Vec<Vec<BigRational>>,
}

impl OrderedSystem {
    fn new(polynomials: &[Polynomial], variables: &[Symbol]) -> Result<Self> {
        let n = polynomials.len();
        let indices: BTreeMap<_, _> = variables.iter().enumerate().map(|(i, v)| (v, i)).collect();
        if n == 0 || variables.len() != n || indices.len() != n {
            return Err(HomotopyError::InvalidSupport);
        }
        let mut supports = Vec::with_capacity(n);
        let mut coefficients = Vec::with_capacity(n);
        for polynomial in polynomials {
            symrs_core::check_cancelled()?;
            let order = polynomial
                .variables()
                .iter()
                .map(|v| indices.get(v).copied().ok_or(HomotopyError::InvalidSupport))
                .collect::<Result<Vec<_>>>()?;
            let (support, coefficients_row) = polynomial
                .terms()
                .map(|(exponents, coefficient)| {
                    let mut point = vec![0; n];
                    for (&column, &exponent) in order.iter().zip(exponents) {
                        point[column] = exponent;
                    }
                    (point, coefficient.clone())
                })
                .unzip();
            supports.push(support);
            coefficients.push(coefficients_row);
        }
        Ok(Self {
            supports,
            coefficients,
        })
    }

    fn starts(&self, cell: &MixedCell, limits: HomotopyLimits) -> Result<Vec<Vec<ComplexBall>>> {
        let (exponents, ratios): (Vec<_>, Vec<_>) = cell
            .pairs()
            .iter()
            .enumerate()
            .map(|(row, &(a, b))| {
                let support = &self.supports[row];
                let coefficient = &self.coefficients[row];
                let exponent = support[a]
                    .iter()
                    .zip(&support[b])
                    .map(|(&left, &right)| BigInt::from(i64::from(left) - i64::from(right)))
                    .collect();
                (exponent, -&coefficient[b] / &coefficient[a])
            })
            .unzip();
        let branches = binomial_starts(&exponents, &ratios, limits)?;
        assert_eq!(&BigInt::from(branches.len()), cell.volume());
        branches
            .iter()
            .map(|start| start.enclose(limits.precision()))
            .collect()
    }

    fn track(
        &self,
        cells: &[MixedCell],
        starts: &[Vec<Vec<ComplexBall>>],
        bend: f64,
        path_count: usize,
        limits: HomotopyLimits,
    ) -> Result<Vec<CertifiedRoot>> {
        let mut roots = Vec::new();
        roots
            .try_reserve_exact(path_count)
            .map_err(|_| HomotopyError::ResourceLimit("root allocation"))?;
        for (cell, (mixed_cell, seeds)) in cells.iter().zip(starts).enumerate() {
            let homotopy = tracking::LiftedSystem::new(
                &self.supports,
                &self.coefficients,
                mixed_cell.powers(),
                bend,
                limits.precision(),
            )?;
            for endpoint in homotopy.track_paths(cell, seeds, limits) {
                symrs_core::check_cancelled()?;
                let root = endpoint?;
                for other in &roots {
                    symrs_core::check_cancelled()?;
                    if !root.disjoint(other) {
                        return Err(HomotopyError::OverlappingRoots);
                    }
                }
                roots.push(root);
            }
        }
        Ok(roots)
    }
}

#[cfg(test)]
mod tests;
