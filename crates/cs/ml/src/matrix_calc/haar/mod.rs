//! Exact Haar frame expectations and Gaussian matrix integration by parts.

mod moments;
mod stein;

use symrs::math::{
    DifferentiationError, PredicateDecision, REAL_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_POSITIVE_DOMAIN_PREDICATE, SymbolicMatrixError, is_exact_integer, is_exact_negative,
    is_exact_positive,
};
use symrs::{DomainCondition, Expr, ExprError};
use symrs_qft::lattice::LatticeError;
use thiserror::Error;

pub use moments::{orthogonal_frame_moment, unitary_frame_moment};
pub use stein::{gaussian_quarter_circle_efficiency, gaussian_stein_integrand};

/// Invalid data for a Haar moment, frame average, or Gaussian Stein identity.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HaarError {
    #[error(transparent)]
    Cancelled(#[from] symrs::Cancelled),
    #[error(transparent)]
    Lattice(#[from] LatticeError),
    #[error("fixed group dimension must fit in usize")]
    DimensionOutOfRange,
    #[error("symbolic Haar moments support at most four factors")]
    SymbolicMomentOrder,
    #[error("{0} must be a positive integer extent")]
    InvalidExtent(&'static str),
    #[error("coupled Haar dimension must be an integer of at least two")]
    InvalidSymmetricDimension,
    #[error("frame rank must be a nonnegative integer no greater than either ambient dimension")]
    InvalidRank,
    #[error("singular value {0} must be real and nonnegative")]
    InvalidSingularValue(usize),
    #[error("singular values {0} and {1} must have a positive sum for the skew equation")]
    SingularSkewPair(usize, usize),
    #[error("singular value {0} must be real and positive")]
    NonPositiveSingularValue(usize),
    #[error("Gaussian variance must be real and nonnegative")]
    InvalidVariance,
    #[error("Gaussian variance must not depend on any of the Gaussian coordinates")]
    DependentVariance,
    #[error("Gaussian field shape {field:?} must match coordinate shape {coordinates:?}")]
    SteinShape {
        coordinates: (usize, usize),
        field: (usize, usize),
    },
    #[error("Gaussian coordinate ({0}, {1}) must be a scalar symbol")]
    InvalidCoordinate(usize, usize),
    #[error("Gaussian coordinate ({0}, {1}) is not a distinct symbol")]
    DuplicateCoordinate(usize, usize),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Scalar(#[from] ExprError),
}

/// Coefficient of `G` in `E[(I − UUᵀ) G (I − VVᵀ) | G]`.
///
/// Given `G`, the two rank-`rank` frames must have independent Haar laws in
/// ambient dimensions `rows` and `cols`. For complex frames use adjoints in
/// place of transposes. Each frame has mean projector `(rank/dimension) I` by
/// invariance and trace, and conditional independence separates the two factors.
/// The exact scalar multiplies any matrix expression for `G` of that shape.
///
/// Symbolic extents and rank are assumed integers; unresolved inequalities are
/// retained on the returned expression. Invalid exact dimensions or rank error.
pub fn haar_projector_sandwich_coefficient(
    rows: &Expr,
    cols: &Expr,
    rank: &Expr,
) -> Result<Expr, HaarError> {
    let rank = frame_rank(rank)?;
    let (rows, cols) = frame_extents(rows, cols, &rank)?;
    let left = (&rows - &rank) * Expr::pow(rows, -1)?;
    let right = (&cols - rank) * Expr::pow(cols, -1)?;
    Ok(left * right)
}

/// Coefficient of `G` in the conditional expectation of `U Ω Vᵀ`.
///
/// Given `G` **and the whole singular spectrum** `λ`, the real rank-`r` frames
/// `U` and `V` must be independent Haar frames, where `r = singular_values.len()`.
/// For `H = Uᵀ G V`, `Ω` is the skew solution with zero diagonal and
/// `Ωᵢⱼ = (Hᵢⱼ − Hⱼᵢ)/(λᵢ + λⱼ)` for `i ≠ j`. This is the skew term of
/// the polar derivative, not all terms of that derivative. The two orientations
/// of each unordered pair each contribute `G/(rows cols)` by Haar second
/// moments; mixed-column contractions vanish. Marginal Haar laws alone do
/// not imply this formula, e.g. for frames selected from `G` itself.
///
/// Symbolic extents are assumed integers. Invalid exact extents, negative
/// singular values, and zero pair sums error; undecided signs remain guarded.
pub fn haar_skew_sylvester_coefficient(
    rows: &Expr,
    cols: &Expr,
    singular_values: &[Expr],
) -> Result<Expr, HaarError> {
    let (rows, cols) = frame_extents(rows, cols, &Expr::integer(singular_values.len()))?;
    Ok(Expr::integer(2) * Expr::pow(rows * cols, -1)? * skew_pair_sum(singular_values)?)
}

/// Eigenvalues `(λ_tr, λ_sym0, λ_skew)` of `G ↦ E[(I − UUᵀ) G (I − UUᵀ) | G]`
/// on `ℝ I_m ⊕ Sym₀(m) ⊕ Skew(m)` for a real Haar frame `U ∈ O(m, r)`.
///
/// Requires integer `dimension ≥ 2` and `0 ≤ rank ≤ dimension`; undecided
/// inequalities remain as domain conditions on all three eigenvalues.
pub fn haar_symmetric_projector_sandwich_eigenvalues(
    dimension: &Expr,
    rank: &Expr,
) -> Result<(Expr, Expr, Expr), HaarError> {
    let rank = frame_rank(rank)?;
    let dim = symmetric_extent(dimension, &rank)?;
    let conditions = collect_conditions([&dim, &rank]);
    let m_minus_r = &dim - &rank;
    let inv_m = Expr::pow(dim.clone(), -1)?;
    let q = &m_minus_r * &inv_m;
    let dim_m1 = &dim - Expr::integer(1);
    let dim_p2 = &dim + Expr::integer(2);
    let dim_m2 = &dim - Expr::integer(2);
    let lam_tr = q.clone().with_conditions(conditions.iter().cloned());
    let lam_sym0 = (Expr::pow(q, 2)?
        + &rank
            * &m_minus_r
            * dim_m2
            * Expr::pow(Expr::pow(dim.clone(), 2)? * &dim_m1 * dim_p2, -1)?)
    .with_conditions(conditions.iter().cloned());
    let lam_skew = (&m_minus_r * (&m_minus_r - Expr::integer(1)) * Expr::pow(&dim * dim_m1, -1)?)
        .with_conditions(conditions);
    Ok((lam_tr, lam_sym0, lam_skew))
}

/// Eigenvalues `(0, λ_sym0, λ_skew)` of `G ↦ E[(I − UUᵀ) G W + W G (I − UUᵀ) | G, λ]`
/// on `ℝ I_m ⊕ Sym₀(m) ⊕ Skew(m)`, where `W = ∑ᵢ uᵢ uᵢᵀ / λᵢ` for a real Haar frame.
/// The sum runs over the supplied singular values; unlisted columns contribute zero
/// to `W` but still contribute to `UUᵀ`.
///
/// Each supplied `λᵢ > 0` contributes `(0, 2(m−r)/((m−1)(m+2)), 2(m−r)/(m(m−1))) / λᵢ`.
/// Requires integer `dimension ≥ 2` and `singular_values.len() ≤ rank ≤ dimension`.
pub fn haar_symmetric_projector_cross_eigenvalues(
    dimension: &Expr,
    rank: &Expr,
    singular_values: &[Expr],
) -> Result<(Expr, Expr, Expr), HaarError> {
    let (dim, rank, inv_sum, conditions) = cross_inputs(dimension, rank, singular_values)?;
    let two_gap = Expr::integer(2) * (&dim - &rank);
    let dim_m1 = &dim - Expr::integer(1);
    let dim_p2 = &dim + Expr::integer(2);
    let lam_tr = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let lam_sym0 = (&two_gap * Expr::pow(&dim_m1 * dim_p2, -1)? * &inv_sum)
        .with_conditions(conditions.iter().cloned());
    let lam_skew = (two_gap * Expr::pow(&dim * dim_m1, -1)? * inv_sum).with_conditions(conditions);
    Ok((lam_tr, lam_sym0, lam_skew))
}

/// Eigenvalues `(0, 0, λ_skew)` of `G ↦ E[U Ω Uᵀ | G, λ]` on
/// `ℝ I_m ⊕ Sym₀(m) ⊕ Skew(m)` for a coupled real Haar frame `U ∈ O(m, r)`.
///
/// Here `H = Uᵀ G U` and `Ωᵢⱼ = (Hᵢⱼ − Hⱼᵢ)/(λᵢ + λⱼ)` for `i ≠ j` (`Ωᵢᵢ = 0`).
/// Each ordered pair contributes `2 / (m(m−1)(λᵢ + λⱼ))` on `Skew(m)`.
/// Requires integer `dimension ≥ 2`, a spectrum of length at most `dimension`,
/// nonnegative singular values, and positive pair sums.
pub fn haar_symmetric_skew_sylvester_eigenvalues(
    dimension: &Expr,
    singular_values: &[Expr],
) -> Result<(Expr, Expr, Expr), HaarError> {
    let dim = symmetric_extent(dimension, &Expr::integer(singular_values.len()))?;
    let pair_sum = skew_pair_sum(singular_values)?;
    let conditions = collect_conditions([&dim, &pair_sum]);
    let zero = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let dim_m1 = &dim - Expr::integer(1);
    let lam_skew =
        (Expr::integer(4) * Expr::pow(&dim * dim_m1, -1)? * pair_sum).with_conditions(conditions);
    Ok((zero.clone(), zero, lam_skew))
}

/// Eigenvalues `(λ_tr, λ_sl)` of `G ↦ E[(I − UU†) G (I − UU†) | G]`
/// on `ℂ I_m ⊕ 𝔰𝔩_m(ℂ)` for a unitary Haar frame `U ∈ U(m, r)`.
///
/// Requires integer `dimension ≥ 2` and `0 ≤ rank ≤ dimension`; undecided
/// inequalities remain as domain conditions on both eigenvalues.
pub fn haar_hermitian_projector_sandwich_eigenvalues(
    dimension: &Expr,
    rank: &Expr,
) -> Result<(Expr, Expr), HaarError> {
    let rank = frame_rank(rank)?;
    let dim = symmetric_extent(dimension, &rank)?;
    let conditions = collect_conditions([&dim, &rank]);
    let m_minus_r = &dim - &rank;
    let q = &m_minus_r * Expr::pow(dim.clone(), -1)?;
    let dim_sq = Expr::pow(dim, 2)?;
    let dim_sq_m1 = &dim_sq - Expr::integer(1);
    let lam_tr = q.clone().with_conditions(conditions.iter().cloned());
    let lam_sl = (Expr::pow(q, 2)? - &rank * &m_minus_r * Expr::pow(dim_sq * dim_sq_m1, -1)?)
        .with_conditions(conditions);
    Ok((lam_tr, lam_sl))
}

/// Eigenvalues `(0, λ_sl)` of `G ↦ E[(I − UU†) G W + W G (I − UU†) | G, λ]`
/// on `ℂ I_m ⊕ 𝔰𝔩_m(ℂ)`, where `W = ∑ᵢ uᵢ uᵢ† / λᵢ` for a unitary Haar frame `U ∈ U(m, r)`.
/// The sum runs over the supplied singular values; unlisted columns contribute zero
/// to `W` but still contribute to `UU†`.
///
/// Each supplied `λᵢ > 0` contributes `(0, 2(m−r)/(m²−1)) / λᵢ`.
/// Requires integer `dimension ≥ 2` and `singular_values.len() ≤ rank ≤ dimension`.
pub fn haar_hermitian_projector_cross_eigenvalues(
    dimension: &Expr,
    rank: &Expr,
    singular_values: &[Expr],
) -> Result<(Expr, Expr), HaarError> {
    let (dim, rank, inv_sum, conditions) = cross_inputs(dimension, rank, singular_values)?;
    let two_gap = Expr::integer(2) * (&dim - &rank);
    let dim_sq_m1 = Expr::pow(dim, 2)? - Expr::integer(1);
    let lam_tr = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let lam_sl = (two_gap * Expr::pow(dim_sq_m1, -1)? * inv_sum).with_conditions(conditions);
    Ok((lam_tr, lam_sl))
}

/// Eigenvalues `(0, λ_sl)` of `G ↦ E[U Ω U† | G, λ]` on skew-Hermitian matrices
/// `i ℝ I_m ⊕ 𝔰𝔲(m)` (`G† = −G` inside `ℂ I_m ⊕ 𝔰𝔩_m(ℂ)`) for a coupled unitary
/// Haar frame `U ∈ U(m, r)`.
///
/// Here `H = U† G U` and `Ωᵢⱼ = (Hᵢⱼ − Hⱼᵢ*)/(λᵢ + λⱼ)` for `i ≠ j` (`Ωᵢᵢ = 0`).
/// Each ordered pair `i ≠ j` contributes `2 / ((m²−1)(λᵢ + λⱼ))` on traceless
/// skew-Hermitian matrices (and zero on `i ℝ I_m` and on all Hermitian matrices).
/// Requires integer `dimension ≥ 2`, a spectrum of length at most `dimension`,
/// nonnegative singular values, and positive pair sums.
pub fn haar_hermitian_skew_sylvester_eigenvalues(
    dimension: &Expr,
    singular_values: &[Expr],
) -> Result<(Expr, Expr), HaarError> {
    let dim = symmetric_extent(dimension, &Expr::integer(singular_values.len()))?;
    let pair_sum = skew_pair_sum(singular_values)?;
    let conditions = collect_conditions([&dim, &pair_sum]);
    let zero = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let dim_sq_m1 = Expr::pow(dim, 2)? - Expr::integer(1);
    let lam_sl =
        (Expr::integer(4) * Expr::pow(dim_sq_m1, -1)? * pair_sum).with_conditions(conditions);
    Ok((zero, lam_sl))
}

fn cross_inputs(
    dimension: &Expr,
    rank: &Expr,
    singular_values: &[Expr],
) -> Result<(Expr, Expr, Expr, Vec<DomainCondition>), HaarError> {
    let rank = frame_rank(rank)?;
    let count = Expr::integer(singular_values.len());
    let rank_ge_count = require_nonnegative(&rank - count, HaarError::InvalidRank)?;
    let dim = symmetric_extent(dimension, &rank)?;
    let reciprocals = singular_values.iter().enumerate().map(|(i, value)| {
        let value = require_positive(value.clone(), HaarError::NonPositiveSingularValue(i))?;
        Expr::pow(value, -1).map_err(HaarError::from)
    });
    let inv_sum = Expr::add(reciprocals.collect::<Result<Vec<_>, _>>()?);
    let conditions = collect_conditions([&dim, &rank, &rank_ge_count, &inv_sum]);
    Ok((dim, rank, inv_sum, conditions))
}

fn skew_pair_sum(singular_values: &[Expr]) -> Result<Expr, HaarError> {
    let spectrum = singular_values
        .iter()
        .enumerate()
        .map(|(i, value)| require_nonnegative(value.clone(), HaarError::InvalidSingularValue(i)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut pair_sum = Vec::new();
    for (i, left) in spectrum.iter().enumerate() {
        for (j, right) in spectrum.iter().enumerate().skip(i + 1) {
            symrs::check_cancelled()?;
            let sum = require_positive(left + right, HaarError::SingularSkewPair(i, j))?;
            pair_sum.push(Expr::pow(sum, -1)?);
        }
    }
    Ok(Expr::add(pair_sum).with_conditions(collect_conditions(&spectrum)))
}

fn frame_rank(rank: &Expr) -> Result<Expr, HaarError> {
    let rank = integer(rank, HaarError::InvalidRank)?;
    require_nonnegative(rank.clone(), HaarError::InvalidRank)
}

fn symmetric_extent(dimension: &Expr, rank: &Expr) -> Result<Expr, HaarError> {
    let value = integer(dimension, HaarError::InvalidSymmetricDimension)?;
    let at_least_two = require_nonnegative(
        value - Expr::integer(2),
        HaarError::InvalidSymmetricDimension,
    )?;
    let contains_frame = require_nonnegative(value - rank, HaarError::InvalidRank)?;
    Ok(value.with_conditions(
        at_least_two
            .domain_conditions()
            .iter()
            .chain(contains_frame.domain_conditions())
            .cloned(),
    ))
}

fn collect_conditions<'a>(exprs: impl IntoIterator<Item = &'a Expr>) -> Vec<DomainCondition> {
    exprs
        .into_iter()
        .flat_map(|expr| expr.domain_conditions().iter().cloned())
        .collect()
}

fn frame_extents(rows: &Expr, cols: &Expr, rank: &Expr) -> Result<(Expr, Expr), HaarError> {
    let extent = |value: &Expr, label| {
        let error = || HaarError::InvalidExtent(label);
        let value = integer(value, error())?;
        let positive = require_nonnegative(value - Expr::integer(1), error())?;
        let contains_frame = require_nonnegative(value - rank, HaarError::InvalidRank)?;
        Ok::<_, HaarError>(
            value.with_conditions(
                positive
                    .domain_conditions()
                    .iter()
                    .chain(contains_frame.domain_conditions())
                    .cloned(),
            ),
        )
    };
    Ok((extent(rows, "rows")?, extent(cols, "cols")?))
}

fn integer(value: &Expr, error: HaarError) -> Result<&Expr, HaarError> {
    match is_exact_integer(value) {
        PredicateDecision::False => Err(error),
        _ => Ok(value),
    }
}

fn require_nonnegative(value: Expr, error: HaarError) -> Result<Expr, HaarError> {
    require_sign(
        is_exact_negative(&value).negate(),
        REAL_NONNEGATIVE_DOMAIN_PREDICATE,
        value,
        error,
    )
}

fn require_positive(value: Expr, error: HaarError) -> Result<Expr, HaarError> {
    require_sign(
        is_exact_positive(&value),
        REAL_POSITIVE_DOMAIN_PREDICATE,
        value,
        error,
    )
}

fn require_sign(
    decision: PredicateDecision,
    predicate: &str,
    value: Expr,
    error: HaarError,
) -> Result<Expr, HaarError> {
    match decision {
        PredicateDecision::True => Ok(value),
        PredicateDecision::False => Err(error),
        PredicateDecision::Unknown => Ok(value.with_domain_condition(DomainCondition::predicate(
            predicate,
            [value.without_conditions()],
        ))),
    }
}

#[cfg(test)]
mod tests;
