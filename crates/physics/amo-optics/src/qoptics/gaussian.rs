//! Exact Gaussian covariance optics in the order `(q₀, p₀, q₁, p₁, …)`.
//!
//! The commutator is `[R_j, R_k] = i Ω_jk` and vacuum has covariance `I/2`.
//! Scalar inputs are interpreted on their finite real domain.

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::{
    ElementarySimplifyError, PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicExprMatrix, SymbolicMatrixError, exact_equal,
    exact_greater_or_equal, exact_greater_than, is_exact_nonreal_gaussian, simplify_elementary,
};
use symrs_core::{DomainCondition, Expr, ExprError};
use thiserror::Error;

/// Maximum number of modes for exact dense covariance analysis.
pub const MAX_ANALYSIS_MODES: usize = 32;

/// A real symmetric covariance candidate; quantum physicality is checked separately.
#[derive(Clone, Debug)]
pub struct Covariance {
    matrix: Arc<SymbolicExprMatrix>,
    invariant_source: Option<Arc<SymbolicExprMatrix>>,
}

/// A real symplectic matrix constructed from Gaussian gates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymplecticTransform(SymbolicExprMatrix);

/// The exact symplectic spectrum of a positive definite covariance.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WilliamsonSpectrum {
    /// One or two positive symplectic eigenvalues, in nonincreasing order.
    Explicit(Vec<Expr>),
    /// Descending coefficients of the monic polynomial in `x = ν²`.
    ///
    /// Each positive root gives a symplectic eigenvalue by taking its square
    /// root. Multiplicity in this polynomial is the Williamson multiplicity.
    SquaredPolynomial(Vec<Expr>),
}

/// Invalid covariance or gate inputs, or an exact arithmetic failure.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum GaussianError {
    /// A covariance needs a nonempty square matrix of even order.
    #[error("covariance must have nonzero even square shape, got {0} by {1}")]
    CovarianceShape(usize, usize),
    /// Symmetry could not be established for the given pair of entries.
    #[error("covariance entries ({0}, {1}) and ({1}, {0}) must be equal")]
    CovarianceSymmetry(usize, usize),
    /// An input is known to be nonreal.
    #[error("Gaussian covariance entries and gate parameters must be real")]
    NonrealInput,
    /// The covariance is provably not positive definite.
    #[error("Williamson eigenvalues require a positive definite covariance")]
    NonpositiveCovariance,
    /// The covariance is provably inadmissible as a quantum covariance.
    #[error("Gaussian purity requires a covariance obeying quantum uncertainty")]
    NonphysicalCovariance,
    /// Zero modes or an unrepresentable count of quadratures was requested.
    #[error("cannot represent the Gaussian quadratures for {0} modes")]
    ModeCount(usize),
    /// The gate and covariance have different mode counts.
    #[error("gate has {gate} modes, but covariance has {covariance}")]
    ModeMismatch {
        /// Number of gate modes.
        gate: usize,
        /// Number of covariance modes.
        covariance: usize,
    },
    /// A gate embedding did not assign each local mode to a distinct valid mode.
    #[error("gate embedding needs {0} distinct, in-range mode indices")]
    InvalidEmbedding(usize),
    /// The requested dense spectral analysis exceeds its mode bound.
    #[error("covariance analysis supports at most {MAX_ANALYSIS_MODES} modes, got {0}")]
    AnalysisLimit(usize),
    /// The underlying symbolic matrix operation failed.
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    /// An exact expression could not be constructed.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact elementary gate normalization exceeded its bounds.
    #[error(transparent)]
    Simplification(#[from] ElementarySimplifyError),
}

impl Covariance {
    /// Wraps a real symmetric matrix in interleaved quadrature order.
    ///
    /// Entries need not satisfy uncertainty. Symbolic entries are interpreted
    /// as real on the matrix domain, not as arbitrary complex amplitudes.
    ///
    /// # Errors
    /// Rejects invalid shape, unproved symmetry, and known nonreal entries.
    pub fn new(matrix: SymbolicExprMatrix) -> Result<Self, GaussianError> {
        let (rows, columns) = matrix.shape();
        if rows != columns || rows == 0 || !rows.is_multiple_of(2) {
            return Err(GaussianError::CovarianceShape(rows, columns));
        }
        for (row, column, value) in matrix.iter_stored() {
            require_real(value)?;
            if row != column
                && exact_equal(value, &matrix.entry(column, row)?) != PredicateDecision::True
            {
                return Err(GaussianError::CovarianceSymmetry(row, column));
            }
        }
        Ok(Self {
            matrix: Arc::new(matrix),
            invariant_source: None,
        })
    }

    /// Returns the `modes`-mode product vacuum with covariance `I/2`.
    ///
    /// # Errors
    /// Rejects a zero or unrepresentable number of modes and matrix resource limits.
    pub fn vacuum(modes: usize) -> Result<Self, GaussianError> {
        let dimension = quadratures(modes)?;
        let half = rational(1, 2);
        let matrix = SymbolicExprMatrix::from_triplets(
            dimension,
            dimension,
            (0..dimension).map(|i| (i, i, half.clone())),
        )?;
        Ok(Self {
            matrix: Arc::new(matrix),
            invariant_source: None,
        })
    }

    /// Returns the interleaved covariance matrix.
    pub fn matrix(&self) -> &SymbolicExprMatrix {
        &self.matrix
    }

    /// Returns the number of optical modes.
    pub fn modes(&self) -> usize {
        self.matrix.rows() / 2
    }

    /// Applies a symplectic gate as `V ↦ S V Sᵀ`.
    ///
    /// # Errors
    /// Rejects incompatible mode counts or symbolic matrix resource limits.
    pub fn transformed(&self, gate: &SymplecticTransform) -> Result<Self, GaussianError> {
        if self.modes() != gate.modes() {
            return Err(GaussianError::ModeMismatch {
                gate: gate.modes(),
                covariance: self.modes(),
            });
        }
        let matrix = gate.0.mul(&self.matrix)?.mul(&gate.0.transpose()?)?;
        // Exact symplectic congruence preserves all three analyzed invariants,
        // even when symbolic trig or squeezing identities do not normalize.
        let source = self.invariant_source.as_ref().unwrap_or(&self.matrix);
        Ok(Self {
            matrix: Arc::new(matrix),
            invariant_source: Some(Arc::clone(source)),
        })
    }

    /// Computes the exact Williamson spectrum, with positivity guards as needed.
    ///
    /// For more than two modes the result uses a polynomial representation
    /// rather than selecting numerical or radical roots.
    ///
    /// # Errors
    /// Rejects a provably non-positive-definite matrix or exhausted analysis bounds.
    pub fn williamson_spectrum(&self) -> Result<WilliamsonSpectrum, GaussianError> {
        let source = self.analysis_source()?;
        let mut guards =
            positivity_requirements(source)?.ok_or(GaussianError::NonpositiveCovariance)?;
        guards.extend(self.matrix.domain_conditions().iter().cloned());
        let coefficients = squared_spectrum_polynomial(source)?;
        let on_domain = |expr: Expr| expr.with_conditions(guards.iter().cloned());
        Ok(match coefficients.as_slice() {
            [_, c] => WilliamsonSpectrum::Explicit(vec![on_domain(sqrt(negate(c.clone()))?)]),
            [_, b, c] => {
                let delta = Expr::add([square(b), scale(-4, 1, c.clone())]);
                let gap = sqrt(delta)?;
                let sum = negate(b.clone());
                let larger = sqrt(scale(1, 2, Expr::add([sum.clone(), gap.clone()])))?;
                let smaller = sqrt(scale(1, 2, subtract(sum, gap)))?;
                WilliamsonSpectrum::Explicit(vec![on_domain(larger), on_domain(smaller)])
            }
            _ => WilliamsonSpectrum::SquaredPolynomial(
                coefficients.into_iter().map(on_domain).collect(),
            ),
        })
    }

    /// Checks the Robertson–Schrödinger inequality `V + i Ω/2 ⪰ 0` exactly.
    ///
    /// `Unknown` indicates an unresolved symbolic inequality. Decisions are
    /// made on the input domain; they do not discharge scalar domain guards.
    ///
    /// # Errors
    /// Returns an error if the exact analysis exceeds its resource bounds.
    pub fn uncertainty(&self) -> Result<PredicateDecision, GaussianError> {
        let source = self.analysis_source()?;
        let Some(mut guards) = positivity_requirements(source)? else {
            return Ok(PredicateDecision::False);
        };
        let coefficients = squared_spectrum_polynomial(source)?;
        Ok(if !require_uncertainty(&coefficients, &mut guards) {
            PredicateDecision::False
        } else if guards.is_empty() {
            PredicateDecision::True
        } else {
            PredicateDecision::Unknown
        })
    }

    /// Returns Gaussian purity `1 / sqrt(det(2 V))` on the physical domain.
    ///
    /// Unproved positivity and uncertainty requirements become expression
    /// guards, not claims that this candidate is physical.
    ///
    /// # Errors
    /// Rejects a provably nonphysical covariance or exhausted analysis bounds.
    pub fn purity(&self) -> Result<Expr, GaussianError> {
        let source = self.analysis_source()?;
        let mut guards =
            positivity_requirements(source)?.ok_or(GaussianError::NonphysicalCovariance)?;
        let coefficients = squared_spectrum_polynomial(source)?;
        if !require_uncertainty(&coefficients, &mut guards) {
            return Err(GaussianError::NonphysicalCovariance);
        }
        guards.extend(self.matrix.domain_conditions().iter().cloned());
        let modes = self.modes();
        let signed_power_of_four = Expr::pow(Expr::integer(-4), modes)?;
        let determinant = Expr::mul([signed_power_of_four, coefficients[modes].clone()]);
        let purity = Expr::pow_rational(determinant, BigRational::new((-1).into(), 2.into()))?;
        Ok(purity.with_conditions(guards))
    }

    fn analysis_source(&self) -> Result<&SymbolicExprMatrix, GaussianError> {
        if self.modes() > MAX_ANALYSIS_MODES {
            return Err(GaussianError::AnalysisLimit(self.modes()));
        }
        Ok(self.invariant_source.as_deref().unwrap_or(&self.matrix))
    }
}

impl SymplecticTransform {
    /// Returns the interleaved symplectic gate matrix.
    pub fn matrix(&self) -> &SymbolicExprMatrix {
        &self.0
    }

    /// Returns the number of modes acted on by the gate matrix.
    pub fn modes(&self) -> usize {
        self.0.rows() / 2
    }

    /// Embeds this gate in a larger mode space, acting trivially on other modes.
    ///
    /// The ordered list `targets` maps each local mode to its global index.
    ///
    /// # Errors
    /// Rejects an invalid mode assignment or exhausted matrix bounds.
    pub fn embed(&self, modes: usize, targets: &[usize]) -> Result<Self, GaussianError> {
        let dimension = quadratures(modes)?;
        if targets.len() != self.modes()
            || targets
                .iter()
                .enumerate()
                .any(|(i, target)| *target >= modes || targets[..i].contains(target))
        {
            return Err(GaussianError::InvalidEmbedding(self.modes()));
        }
        let global = |i: usize| 2 * targets[i / 2] + i % 2;
        let active = self
            .0
            .iter_stored()
            .map(|(row, col, value)| (global(row), global(col), value.clone()));
        let idle = (0..dimension)
            .filter(|&i| !targets.contains(&(i / 2)))
            .map(|i| (i, i, Expr::integer(1)));
        let domain = Expr::integer(0).with_conditions(self.0.domain_conditions().iter().cloned());
        Ok(Self(SymbolicExprMatrix::from_triplets(
            dimension,
            dimension,
            active.chain(idle).chain([(0, 0, domain)]),
        )?))
    }
}

/// Returns `Ω = ⊕ [[0, 1], [-1, 0]]` for interleaved quadratures.
///
/// # Errors
/// Rejects invalid mode counts and exhausted matrix bounds.
pub fn symplectic_form(modes: usize) -> Result<SymbolicExprMatrix, GaussianError> {
    let dimension = quadratures(modes)?;
    Ok(SymbolicExprMatrix::from_triplets(
        dimension,
        dimension,
        (0..dimension).map(|row| {
            (
                row,
                row ^ 1,
                Expr::integer(if row % 2 == 0 { 1 } else { -1 }),
            )
        }),
    )?)
}

/// Returns the phase shift `a ↦ exp(i angle) a` for a single mode.
///
/// # Errors
/// Rejects a known nonreal angle or exhausted expression bounds.
pub fn phase_shift(angle: &Expr) -> Result<SymplecticTransform, GaussianError> {
    let (c, s) = rotation_components(angle)?;
    gate([[c.clone(), negate(s.clone())], [s, c]])
}

/// Returns the real beam splitter with blocks `[[c I, s I], [-s I, c I]]`,
/// where `c = cos(angle)` and `s = sin(angle)`.
///
/// # Errors
/// Rejects a known nonreal angle or exhausted expression bounds.
pub fn beam_splitter(angle: &Expr) -> Result<SymplecticTransform, GaussianError> {
    let (c, s) = rotation_components(angle)?;
    let z = Expr::integer(0);
    let minus_s = negate(s.clone());
    gate([
        [c.clone(), z.clone(), s.clone(), z.clone()],
        [z.clone(), c.clone(), z.clone(), s],
        [minus_s.clone(), z.clone(), c.clone(), z.clone()],
        [z.clone(), minus_s, z, c],
    ])
}

/// Returns `diag(exp(-r), exp(r))`, squeezing the position axis for `r > 0`.
///
/// # Errors
/// Rejects a known nonreal squeezing parameter or exhausted expression bounds.
pub fn single_mode_squeezing(r: &Expr) -> Result<SymplecticTransform, GaussianError> {
    require_real(r)?;
    let z = Expr::integer(0);
    gate([
        [function_at_real("exp", &negate(r.clone()), 1), z.clone()],
        [z, function_at_real("exp", r, 1)],
    ])
}

/// Returns the two-mode squeezer with diagonal blocks `cosh(r) I` and
/// off-diagonal blocks `sinh(r) diag(1, -1)`.
/// Changing the sign of `r` reverses both intermode correlations.
///
/// # Errors
/// Rejects a known nonreal squeezing parameter or exhausted expression bounds.
pub fn two_mode_squeezing(r: &Expr) -> Result<SymplecticTransform, GaussianError> {
    require_real(r)?;
    let c = function_at_real("cosh", r, 1);
    let s = function_at_real("sinh", r, 0);
    let minus_s = negate(s.clone());
    let z = Expr::integer(0);
    gate([
        [c.clone(), z.clone(), s.clone(), z.clone()],
        [z.clone(), c.clone(), z.clone(), minus_s.clone()],
        [s, z.clone(), c.clone(), z.clone()],
        [z.clone(), minus_s, z, c],
    ])
}

/// Returns the two-mode squeezed vacuum logarithmic negativity `2 |r|` in nats.
///
/// The smaller symplectic eigenvalue after partial transpose is `exp(-2 |r|)/2`.
/// Divide by `log(2)` for bits.
///
/// # Errors
/// Rejects a known nonreal squeezing parameter.
pub fn tmsv_log_negativity(r: &Expr) -> Result<Expr, GaussianError> {
    require_real(r)?;
    let magnitude = match r.as_rational() {
        Some(value) => Expr::from_normalized_rational(value.abs())
            .with_conditions(r.domain_conditions().iter().cloned()),
        None => Expr::apply("abs", [r.clone()]),
    };
    Ok(scale(2, 1, magnitude))
}

fn positivity_requirements(
    matrix: &SymbolicExprMatrix,
) -> Result<Option<Vec<DomainCondition>>, GaussianError> {
    let dimension = matrix.rows();
    let mut upper = (0..dimension)
        .map(|row| {
            (row..dimension)
                .map(|col| matrix.entry(row, col))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut guards = Vec::new();
    let zero = Expr::integer(0);
    // The Schur complement preserves positive definiteness exactly when the
    // pivot is positive. Unknown pivots become requirements before division.
    for i in 0..dimension {
        let (leading, trailing) = upper.split_at_mut(i + 1);
        let pivot_row = &leading[i];
        let pivot = &pivot_row[0];
        match exact_greater_than(pivot, &zero) {
            PredicateDecision::False => return Ok(None),
            PredicateDecision::Unknown => guards.push(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [pivot.clone()],
            )),
            PredicateDecision::True => {}
        }
        for (offset, row) in trailing.iter_mut().enumerate() {
            let start = offset + 1;
            let coupling = &pivot_row[start];
            if coupling.is_zero() {
                continue;
            }
            let multiplier = Expr::mul([coupling.clone(), Expr::pow(pivot.clone(), -1)?]);
            for (entry, other) in row.iter_mut().zip(&pivot_row[start..]) {
                if !other.is_zero() {
                    *entry = subtract(
                        entry.clone(),
                        Expr::mul([multiplier.clone(), other.clone()]),
                    );
                }
            }
        }
    }
    Ok(Some(guards))
}

fn squared_spectrum_polynomial(matrix: &SymbolicExprMatrix) -> Result<Vec<Expr>, GaussianError> {
    let modes = matrix.rows() / 2;
    let omega_v = symplectic_form(modes)?.mul(matrix)?;
    let omega_v_squared = omega_v.mul(&omega_v)?;
    let mut powers = Vec::with_capacity(modes);
    let mut power = omega_v_squared.clone();
    // The eigenvalues of (ΩV)² are -ν_j², each occurring twice. Newton
    // identities then give the monic polynomial with the correct multiplicity.
    for k in 1..=modes {
        let sign = if k % 2 == 0 { 1 } else { -1 };
        powers.push(scale(sign, 2, power.trace()?));
        if k != modes {
            power = power.mul(&omega_v_squared)?;
        }
    }
    let mut coefficients = vec![Expr::integer(1)];
    for k in 1..=modes {
        let sum = Expr::add(
            powers[..k]
                .iter()
                .zip(coefficients.iter().rev())
                .map(|(power, coefficient)| Expr::mul([power.clone(), coefficient.clone()])),
        );
        let factor = Expr::from_normalized_rational(BigRational::new((-1).into(), k.into()));
        coefficients.push(Expr::mul([factor, sum]));
    }
    Ok(coefficients)
}

fn require_uncertainty(coefficients: &[Expr], guards: &mut Vec<DomainCondition>) -> bool {
    // For P(x) = ∏(x − ν²), Horner-evaluate (-1)^n P(1/4 − t).
    // Its roots are real for positive definite V. All coefficients are
    // nonnegative exactly when it has no positive root.
    let negative_quarter = rational(-1, 4);
    let mut shifted = vec![Expr::integer(1)];
    for (index, coefficient) in coefficients.iter().enumerate().skip(1) {
        let mut next = Vec::with_capacity(shifted.len() + 1);
        next.push(shifted[0].clone());
        for pair in shifted.windows(2) {
            next.push(Expr::add([
                pair[1].clone(),
                Expr::mul([negative_quarter.clone(), pair[0].clone()]),
            ]));
        }
        let signed_coefficient = if index % 2 == 0 {
            coefficient.clone()
        } else {
            negate(coefficient.clone())
        };
        next.push(Expr::add([
            signed_coefficient,
            Expr::mul([negative_quarter.clone(), shifted[shifted.len() - 1].clone()]),
        ]));
        shifted = next;
    }
    let zero = Expr::integer(0);
    shifted.into_iter().skip(1).all(|coefficient| {
        match exact_greater_or_equal(&coefficient, &zero) {
            PredicateDecision::False => false,
            PredicateDecision::Unknown => {
                guards.push(DomainCondition::predicate(
                    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                    [coefficient],
                ));
                true
            }
            PredicateDecision::True => true,
        }
    })
}

fn quadratures(modes: usize) -> Result<usize, GaussianError> {
    modes
        .checked_mul(2)
        .filter(|&n| n != 0)
        .ok_or(GaussianError::ModeCount(modes))
}

fn rotation_components(angle: &Expr) -> Result<(Expr, Expr), GaussianError> {
    require_real(angle)?;
    Ok((
        simplify_elementary(&Expr::apply("cos", [angle.clone()]))?,
        simplify_elementary(&Expr::apply("sin", [angle.clone()]))?,
    ))
}

fn gate<const N: usize>(entries: [[Expr; N]; N]) -> Result<SymplecticTransform, GaussianError> {
    let rows = entries.into_iter().map(Vec::from).collect();
    Ok(SymplecticTransform(SymbolicExprMatrix::from_rows(rows)?))
}

fn require_real(value: &Expr) -> Result<(), GaussianError> {
    if is_exact_nonreal_gaussian(value) {
        Err(GaussianError::NonrealInput)
    } else {
        Ok(())
    }
}

fn function_at_real(name: &str, value: &Expr, at_zero: i64) -> Expr {
    if value.is_zero() {
        Expr::integer(at_zero).with_conditions(value.domain_conditions().iter().cloned())
    } else {
        Expr::apply(name, [value.clone()])
    }
}

fn sqrt(value: Expr) -> Result<Expr, ExprError> {
    Expr::pow_rational(value, BigRational::new(1.into(), 2.into()))
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    Expr::from_normalized_rational(BigRational::new(numerator.into(), denominator.into()))
}

fn scale(numerator: i64, denominator: i64, value: Expr) -> Expr {
    Expr::mul([rational(numerator, denominator), value])
}

fn square(value: &Expr) -> Expr {
    Expr::mul([value.clone(), value.clone()])
}

fn negate(value: Expr) -> Expr {
    Expr::mul([Expr::integer(-1), value])
}

fn subtract(left: Expr, right: Expr) -> Expr {
    Expr::add([left, negate(right)])
}

#[cfg(test)]
mod tests;
