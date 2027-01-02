//! Exact Gaussian covariance optics in the order `(q₀, p₀, q₁, p₁, …)`.
//!
//! The commutator is `[R_j, R_k] = i Ω_jk` and vacuum has covariance `I/2`.
//! Scalar inputs are interpreted on their finite real domain.

use std::sync::Arc;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::simplify::{BridgeError, ExprFieldBridge};
use symrs::math::{
    ElementarySimplifyError, PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicExprMatrix, SymbolicMatrixError, exact_equal,
    exact_greater_or_equal, exact_greater_than, is_exact_nonreal_gaussian, simplify_elementary,
    trigsimp,
};
use symrs_algebra::linear::{
    CanonicalRing, charpoly::characteristic_polynomial_with, exact_field::FieldError,
    exact_ldl::leading_principal_minors, normal_forms::DenseMatrix,
};
use symrs_algebra::{RationalFunction, RationalFunctionError, RationalFunctionField};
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
    /// Conversion of the covariance to or from the exact coefficient field failed.
    #[error(transparent)]
    Bridge(#[from] BridgeError),
    /// A leading minor or a characteristic coefficient could not be computed.
    #[error(transparent)]
    Analysis(#[from] FieldError<RationalFunctionError>),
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
        let CovarianceAnalysis {
            coefficients,
            mut guards,
        } = self
            .analyze()?
            .ok_or(GaussianError::NonpositiveCovariance)?;
        guards.extend(self.matrix.domain_conditions().iter().cloned());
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
        let Some(CovarianceAnalysis {
            coefficients,
            mut guards,
        }) = self.analyze()?
        else {
            return Ok(PredicateDecision::False);
        };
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
        let CovarianceAnalysis {
            coefficients,
            mut guards,
        } = self
            .analyze()?
            .ok_or(GaussianError::NonphysicalCovariance)?;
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

    fn analyze(&self) -> Result<Option<CovarianceAnalysis>, GaussianError> {
        if self.modes() > MAX_ANALYSIS_MODES {
            return Err(GaussianError::AnalysisLimit(self.modes()));
        }
        let source = self.invariant_source.as_deref().unwrap_or(&self.matrix);
        let matrix = normalize_trig_entries(source)?;
        let n = matrix.rows();
        let zero = Expr::integer(0);
        if (0..n).any(|i| exact_greater_than(&matrix[(i, i)], &zero) == PredicateDecision::False) {
            return Ok(None);
        }
        // Symmetry was certified at construction, possibly by an identity
        // between entries which would be independent in the opaque alphabet.
        let upper = || matrix.iter_stored().filter(|(i, j, _)| i <= j);
        let mut bridge = ExprFieldBridge::default();
        let entries = bridge.intern_many(upper().map(|(_, _, value)| value))?;
        let mut dense = DenseMatrix::from_fn(n, n, |_, _| RationalFunction::zero())
            .map_err(FieldError::Shape)?;
        for ((i, j, _), value) in upper().zip(entries) {
            dense[(j, i)] = value.clone();
            dense[(i, j)] = value;
        }
        let Some(guards) = positivity_requirements(&dense, &bridge)? else {
            return Ok(None);
        };
        let coefficients = squared_spectrum_polynomial(&dense, &bridge)?;
        Ok(Some(CovarianceAnalysis {
            coefficients,
            guards,
        }))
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

struct CovarianceAnalysis {
    coefficients: Vec<Expr>,
    guards: Vec<DomainCondition>,
}

fn positivity_requirements(
    matrix: &DenseMatrix<RationalFunction>,
    bridge: &ExprFieldBridge,
) -> Result<Option<Vec<DomainCondition>>, GaussianError> {
    let Some(minors) = leading_principal_minors(&RationalFunctionField, matrix)? else {
        return Ok(None);
    };
    let mut guards = Vec::new();
    let zero = Expr::integer(0);
    for minor in minors {
        let value = trigsimp(&bridge.restore(&minor)?);
        match exact_greater_than(&value, &zero) {
            PredicateDecision::False => return Ok(None),
            PredicateDecision::Unknown => guards.push(DomainCondition::predicate(
                REAL_POSITIVE_DOMAIN_PREDICATE,
                [value],
            )),
            PredicateDecision::True => {}
        }
    }
    Ok(Some(guards))
}

fn squared_spectrum_polynomial(
    matrix: &DenseMatrix<RationalFunction>,
    bridge: &ExprFieldBridge,
) -> Result<Vec<Expr>, GaussianError> {
    // In interleaved coordinates Ω sends each row pair (q,p) to (p,-q).
    let omega_v = DenseMatrix::from_fn(matrix.rows(), matrix.cols(), |i, j| {
        if i % 2 == 0 {
            matrix[(i + 1, j)].clone()
        } else {
            matrix[(i - 1, j)].neg()
        }
    })
    .map_err(FieldError::Shape)?;
    // det(tI - ΩV) = ∏ (t² + ν_j²). Substitute t² = -x and restore
    // the monic sign without squaring the matrix or doubling multiplicities.
    let coefficients = characteristic_polynomial_with(&CanonicalRing, &omega_v)?
        .expect("a symplectic product is square");
    coefficients
        .into_iter()
        .step_by(2)
        .enumerate()
        .map(|(index, c)| {
            let signed = if index % 2 == 0 { c } else { c.neg() };
            Ok(trigsimp(&bridge.restore(&signed)?))
        })
        .collect()
}

fn normalize_trig_entries(
    matrix: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, GaussianError> {
    Ok(SymbolicExprMatrix::from_triplets(
        matrix.rows(),
        matrix.columns(),
        matrix
            .iter_stored()
            .map(|(row, col, value)| (row, col, trigsimp(value)))
            .chain(std::iter::once((
                0,
                0,
                Expr::integer(0).with_conditions(matrix.domain_conditions().iter().cloned()),
            ))),
    )?)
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
mod tests {
    use symrs_core::ExactConstant;

    use super::*;

    #[test]
    fn form_and_vacuum_use_interleaved_quadratures() {
        let omega = symplectic_form(2).unwrap();
        assert_eq!(
            omega,
            integer_matrix([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])
        );
        let vacuum = Covariance::vacuum(2).unwrap();
        assert_eq!(
            vacuum.matrix(),
            &diagonal(std::array::from_fn::<_, 4, _>(|_| rational(1, 2)))
        );
        assert_eq!(vacuum.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(vacuum.purity().unwrap(), Expr::integer(1));
        assert_eq!(
            vacuum.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::Explicit(vec![rational(1, 2); 2])
        );
    }

    #[test]
    fn phase_shift_and_beam_splitter_use_declared_rotation_signs() {
        let angle = scale(1, 2, Expr::exact_constant(ExactConstant::Pi));
        let phase = phase_shift(&angle).unwrap();
        assert_eq!(phase.matrix(), &integer_matrix([[0, -1], [1, 0]]));
        let splitter = beam_splitter(&angle).unwrap();
        assert_eq!(
            splitter.matrix(),
            &integer_matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])
        );
        let source = Covariance::new(diagonal([1, 2, 3, 4].map(Expr::integer))).unwrap();
        let rotated = source.transformed(&splitter).unwrap();
        assert_eq!(rotated.matrix(), &diagonal([3, 4, 1, 2].map(Expr::integer)));
    }

    #[test]
    fn all_symbolic_gates_preserve_the_symplectic_form() {
        let x = Expr::symbol("x");
        for gate in [
            phase_shift(&x).unwrap(),
            beam_splitter(&x).unwrap(),
            single_mode_squeezing(&x).unwrap(),
            two_mode_squeezing(&x).unwrap(),
        ] {
            let omega = symplectic_form(gate.modes()).unwrap();
            let s = gate.matrix();
            let congruence = s.mul(&omega).unwrap().mul(&s.transpose().unwrap()).unwrap();
            for row in 0..omega.rows() {
                for col in 0..omega.columns() {
                    let actual = congruence.entry(row, col).unwrap();
                    let expected = omega.entry(row, col).unwrap();
                    if expected == Expr::integer(-1) {
                        let positive = symrs_core::expand(&negate(actual)).unwrap();
                        assert_eq!(simplify_elementary(&positive).unwrap(), Expr::integer(1));
                    } else {
                        assert_eq!(simplify_elementary(&actual).unwrap(), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn single_mode_vacuum_squeezes_q_and_antisqueezes_p() {
        let r = Expr::symbol("r");
        let vacuum = Covariance::vacuum(1).unwrap();
        let squeezed = vacuum
            .transformed(&single_mode_squeezing(&r).unwrap())
            .unwrap();
        let q_scale = Expr::apply("exp", [negate(r.clone())]);
        let p_scale = Expr::apply("exp", [r]);
        assert_eq!(
            squeezed.matrix(),
            &diagonal([scale(1, 2, square(&q_scale)), scale(1, 2, square(&p_scale))])
        );
        assert_eq!(
            squeezed.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::Explicit(vec![rational(1, 2)])
        );
        assert_eq!(squeezed.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(squeezed.purity().unwrap(), Expr::integer(1));
    }

    #[test]
    fn two_mode_squeezed_vacuum_has_opposite_qq_and_pp_correlations() {
        let r = Expr::symbol("r");
        let squeezed = Covariance::vacuum(2)
            .unwrap()
            .transformed(&two_mode_squeezing(&r).unwrap())
            .unwrap();
        let ch = Expr::apply("cosh", [r.clone()]);
        let sh = Expr::apply("sinh", [r.clone()]);
        let cross = Expr::mul([ch.clone(), sh.clone()]);
        let diagonal = Expr::add([scale(1, 2, square(&ch)), scale(1, 2, square(&sh))]);
        assert_eq!(squeezed.matrix().entry(0, 0).unwrap(), diagonal);
        assert_eq!(squeezed.matrix().entry(0, 2).unwrap(), cross);
        assert_eq!(squeezed.matrix().entry(1, 3).unwrap(), negate(cross));
        assert!(squeezed.matrix().entry(0, 3).unwrap().is_zero());
        assert_eq!(squeezed.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(squeezed.purity().unwrap(), Expr::integer(1));
        assert_eq!(
            squeezed.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::Explicit(vec![rational(1, 2); 2])
        );
        assert_eq!(
            tmsv_log_negativity(&r).unwrap(),
            scale(2, 1, Expr::apply("abs", [r]))
        );
        assert_eq!(
            tmsv_log_negativity(&rational(-3, 2)).unwrap(),
            Expr::integer(3)
        );
        assert_eq!(
            tmsv_log_negativity(&Expr::integer(0)).unwrap(),
            Expr::integer(0)
        );
    }

    #[test]
    fn imported_two_mode_covariance_proves_uncertainty_without_gate_provenance() {
        let parameter = Expr::symbol("parameter");
        let guard = DomainCondition::NonZero(parameter);
        let guarded_zero = Expr::integer(0).with_domain_condition(guard.clone());
        let matrix = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, guarded_zero)]).unwrap();
        assert_eq!(
            normalize_trig_entries(&matrix).unwrap().domain_conditions(),
            &[guard]
        );
        let r = Expr::symbol("r");
        let squeezed = Covariance::vacuum(2)
            .unwrap()
            .transformed(&two_mode_squeezing(&r).unwrap())
            .unwrap();
        let imported = Covariance::new(squeezed.matrix().clone()).unwrap();
        assert_eq!(imported.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(
            imported.purity().unwrap().without_conditions(),
            Expr::integer(1)
        );
        let entries = squeezed
            .matrix()
            .iter_stored()
            .map(|(r, c, v)| (r, c, scale(1, 2, v.clone())));
        let underscaled =
            Covariance::new(SymbolicExprMatrix::from_triplets(4, 4, entries).unwrap()).unwrap();
        assert_eq!(underscaled.uncertainty().unwrap(), PredicateDecision::False);
    }

    #[test]
    fn williamson_spectrum_handles_one_mode_with_cross_covariance() {
        let v = Covariance::new(integer_matrix([[1, 1], [1, 3]])).unwrap();
        assert_eq!(
            v.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::Explicit(vec![sqrt(Expr::integer(2)).unwrap()])
        );
        assert_eq!(v.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(
            v.purity().unwrap(),
            Expr::pow_rational(Expr::integer(8), BigRational::new((-1).into(), 2.into())).unwrap()
        );
    }

    #[test]
    fn correlated_two_mode_state_and_its_partial_transpose_have_different_spectra() {
        // At r = log(2), cosh(2r)/2 = 17/16 and sinh(2r)/2 = 15/16.
        let state = |pp_correlation| {
            Covariance::new(
                SymbolicExprMatrix::from_rows(
                    [
                        [17, 0, 15, 0],
                        [0, 17, 0, pp_correlation],
                        [15, 0, 17, 0],
                        [0, pp_correlation, 0, 17],
                    ]
                    .map(|row| row.map(|entry| rational(entry, 16)).to_vec())
                    .to_vec(),
                )
                .unwrap(),
            )
            .unwrap()
        };
        let v = state(-15);
        assert_eq!(
            v.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::Explicit(vec![rational(1, 2); 2])
        );
        assert_eq!(v.purity().unwrap(), Expr::integer(1));

        let partial = state(15);
        assert_eq!(
            partial.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::Explicit(vec![Expr::integer(2), rational(1, 8)])
        );
        assert_eq!(partial.uncertainty().unwrap(), PredicateDecision::False);
        assert_eq!(
            partial.purity().unwrap_err(),
            GaussianError::NonphysicalCovariance
        );
    }

    #[test]
    fn general_polynomial_preserves_multiplicity_and_uncertainty_boundary() {
        let v = Covariance::new(diagonal([
            Expr::integer(1),
            Expr::integer(1),
            rational(1, 2),
            rational(1, 2),
            Expr::integer(1),
            Expr::integer(1),
        ]))
        .unwrap();
        assert_eq!(
            v.williamson_spectrum().unwrap(),
            WilliamsonSpectrum::SquaredPolynomial(vec![
                Expr::integer(1),
                rational(-9, 4),
                rational(3, 2),
                rational(-1, 4),
            ])
        );
        assert_eq!(v.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(v.purity().unwrap(), rational(1, 4));

        // Both the sum and product of the shifted ν² are positive, but the
        // second elementary symmetric polynomial exposes two sub-vacuum modes.
        let v = Covariance::new(diagonal([
            rational(1, 4),
            rational(1, 4),
            rational(1, 3),
            rational(1, 3),
            Expr::integer(1),
            Expr::integer(1),
        ]))
        .unwrap();
        assert_eq!(v.uncertainty().unwrap(), PredicateDecision::False);
    }

    #[test]
    fn uncertainty_rejects_indefinite_or_singular_matrices() {
        for matrix in [
            diagonal([Expr::symbol("unknown"), Expr::integer(-1)]),
            integer_matrix([[-1, 0], [0, -1]]),
            integer_matrix([[1, 2], [2, 1]]),
            integer_matrix([[1, 1], [1, 1]]),
        ] {
            let v = Covariance::new(matrix).unwrap();
            assert_eq!(v.uncertainty().unwrap(), PredicateDecision::False);
            assert_eq!(
                v.williamson_spectrum().unwrap_err(),
                GaussianError::NonpositiveCovariance
            );
            assert_eq!(
                v.purity().unwrap_err(),
                GaussianError::NonphysicalCovariance
            );
        }
    }

    #[test]
    fn undecided_inequalities_are_unknown_and_guard_symbolic_purity() {
        let x = Expr::symbol("x");
        let v = Covariance::new(diagonal([x.clone(), Expr::integer(1)])).unwrap();
        assert_eq!(v.uncertainty().unwrap(), PredicateDecision::Unknown);
        let physical = DomainCondition::predicate(
            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
            [Expr::add([x.clone(), rational(-1, 4)])],
        );
        assert!(v.purity().unwrap().domain_conditions().contains(&physical));
        let WilliamsonSpectrum::Explicit(eigenvalues) = v.williamson_spectrum().unwrap() else {
            panic!("expected one explicit eigenvalue");
        };
        assert!(
            eigenvalues[0]
                .domain_conditions()
                .contains(&DomainCondition::predicate(
                    REAL_POSITIVE_DOMAIN_PREDICATE,
                    [x],
                ))
        );
    }

    #[test]
    fn embedded_gate_and_invariant_results_retain_original_domains() {
        let guard = DomainCondition::NonZero(Expr::symbol("x"));
        let guarded_zero = Expr::integer(0).with_domain_condition(guard.clone());
        let embedded = beam_splitter(&guarded_zero)
            .unwrap()
            .embed(3, &[2, 0])
            .unwrap();
        assert_eq!(
            embedded.matrix().domain_conditions(),
            std::slice::from_ref(&guard)
        );
        let v = Covariance::vacuum(3)
            .unwrap()
            .transformed(&embedded)
            .unwrap();
        assert_eq!(v.uncertainty().unwrap(), PredicateDecision::True);
        assert_eq!(
            v.purity().unwrap(),
            Expr::integer(1).with_domain_condition(guard.clone())
        );
        let WilliamsonSpectrum::SquaredPolynomial(coefficients) = v.williamson_spectrum().unwrap()
        else {
            panic!("expected three-mode spectrum polynomial");
        };
        assert!(
            coefficients
                .iter()
                .all(|coefficient| coefficient.domain_conditions().contains(&guard))
        );

        let quarter_turn = scale(1, 2, Expr::exact_constant(ExactConstant::Pi));
        let embedded = beam_splitter(&quarter_turn)
            .unwrap()
            .embed(3, &[2, 0])
            .unwrap();
        assert_eq!(embedded.matrix().entry(4, 0).unwrap(), Expr::integer(1));
        assert_eq!(embedded.matrix().entry(0, 4).unwrap(), Expr::integer(-1));
        assert_eq!(embedded.matrix().entry(2, 2).unwrap(), Expr::integer(1));
    }

    #[test]
    fn invalid_inputs_report_shape_symmetry_realness_and_mode_errors() {
        assert!(matches!(
            Covariance::new(integer_matrix([[1]])),
            Err(GaussianError::CovarianceShape(1, 1))
        ));
        assert!(matches!(
            Covariance::new(integer_matrix([[1, 1], [0, 1]])),
            Err(GaussianError::CovarianceSymmetry(0, 1))
        ));
        assert!(matches!(
            Covariance::new(diagonal([
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
                Expr::integer(1)
            ])),
            Err(GaussianError::NonrealInput)
        ));
        assert!(matches!(
            single_mode_squeezing(&Expr::exact_constant(ExactConstant::ImaginaryUnit)),
            Err(GaussianError::NonrealInput)
        ));
        assert!(matches!(
            Covariance::vacuum(0),
            Err(GaussianError::ModeCount(0))
        ));
        let gate = beam_splitter(&Expr::integer(0)).unwrap();
        assert_eq!(
            gate.embed(3, &[1, 1]).unwrap_err(),
            GaussianError::InvalidEmbedding(2)
        );
        assert_eq!(
            gate.embed(3, &[0, 3]).unwrap_err(),
            GaussianError::InvalidEmbedding(2)
        );
        assert!(matches!(
            Covariance::vacuum(1).unwrap().transformed(&gate),
            Err(GaussianError::ModeMismatch {
                gate: 2,
                covariance: 1
            })
        ));
    }

    fn integer_matrix<const N: usize>(entries: [[i64; N]; N]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(entries.map(|row| row.map(Expr::integer).to_vec()).to_vec())
            .unwrap()
    }

    fn diagonal<const N: usize>(values: [Expr; N]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_triplets(
            N,
            N,
            values
                .into_iter()
                .enumerate()
                .map(|(i, value)| (i, i, value)),
        )
        .unwrap()
    }
}
