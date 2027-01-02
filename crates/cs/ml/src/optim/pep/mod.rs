//! Exact finite-horizon performance estimation for fixed-step smooth methods.

mod affine;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::real_geometry::{CadLimits, GeometryError, sos::SosCertificate};
use symrs::math::{EliminationLimits, SymbolicMatrixError};
use symrs::{Symbol, SymbolicExprMatrix};
use thiserror::Error;

use super::{ParameterError, SmoothClass};
use affine::gram_entry;

pub use affine::PepForm;

/// Maximum horizon for the explicit affine interpolation lift.
pub const MAX_PEP_STEPS: usize = 32;

/// Performance measure at the last gradient oracle point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LastIterateMeasure {
    ObjectiveGap,
    SquaredDistance,
    SquaredGradient,
}

/// Fixed rational update rules. No convergence is assumed for their parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FixedStepMethod {
    GradientDescent {
        step: BigRational,
    },
    /// `x_{k+1}=y_k-h∇f(y_k)`, `y_{k+1}=x_{k+1}+β(x_{k+1}-x_k)`,
    /// with `y₀=x₀`. The oracle points, including the measured point, are the `y_k`.
    Nesterov {
        step: BigRational,
        momentum: BigRational,
    },
    /// `x_{k+1}=x_k-h∇f(x_k)+β(x_k-x_{k-1})` with `x₋₁=x₀`.
    HeavyBall {
        step: BigRational,
        momentum: BigRational,
    },
}

/// Malformed inputs or an exact backend resource limit; not a failed proof.
#[derive(Debug, Error)]
pub enum PepError {
    #[error("fixed-step performance estimation supports at most {MAX_PEP_STEPS} steps")]
    Horizon,
    #[error("step coefficients must be finite and row k must contain k+1 entries")]
    StepCoefficients,
    #[error("sharp smooth-convex objective certificate requires 0 < L * step <= 1")]
    ObjectiveStep,
    #[error("the initial squared radius must be nonnegative and finite")]
    Radius,
    #[error("witness Gram matrix or function value vector has invalid shape or coefficients")]
    Witness,
    #[error("an upper bound needs a finite bound and one finite multiplier per inequality")]
    UpperBound,
    #[error(transparent)]
    Parameters(#[from] ParameterError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
    #[error(transparent)]
    Sos(#[from] GeometryError),
}

/// A candidate conic upper-bound proof with nonnegative inequality multipliers.
/// [`PepSdp::verify_upper_bound`] derives the Gram slack and checks it exactly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PepUpperBound {
    bound: BigRational,
    multipliers: Vec<BigRational>,
}

impl PepUpperBound {
    pub fn new(bound: BigRational, multipliers: Vec<BigRational>) -> Self {
        Self { bound, multipliers }
    }

    pub fn bound(&self) -> &BigRational {
        &self.bound
    }
}

/// SDP maximizing an affine objective over `G ⪰ 0` and interpolation inequalities.
/// The Gram basis is `(x₀−x*, g₀,…,g_N)` and the function values are `f_i−f*`.
/// Smooth-convex interpolation is necessary and sufficient on an unconstrained
/// Euclidean space of dimension at least `rank(G)`; omitting rank may relax
/// a fixed lower-dimensional problem. This type formulates but does not solve the SDP.
#[derive(Clone, Debug)]
pub struct PepSdp {
    dimension: usize,
    inequalities: Vec<PepForm>,
    objective: PepForm,
}

impl PepSdp {
    /// Constructs the SDP for a named fixed-step method.
    pub fn for_method(
        class: &SmoothClass,
        method: &FixedStepMethod,
        steps: usize,
        radius_squared: BigRational,
        measure: LastIterateMeasure,
    ) -> Result<Self, PepError> {
        let rows = method.coefficients(steps)?;
        Self::from_fixed_steps(class, &rows, radius_squared, measure)
    }

    /// For row `k` of `coefficients`, encodes `x_{k+1}=x₀−Σ_{j=0}^k h_{k,j}g_j`.
    /// The initial information is `||x₀−x*||² <= radius_squared` and `∇f(x*)=0`.
    /// For `μ < L`, each ordered sample pair with `d=x_i−x_j` imposes
    /// `f_i−f_j−⟨g_j,d⟩−μ||d||²/2−||g_i−g_j−μd||²/[2(L−μ)] >= 0`.
    /// At `μ=L` the gradients are affine; the model instead enforces that
    /// equality and falls back to the paired quadratic function-value inequalities.
    pub fn from_fixed_steps(
        class: &SmoothClass,
        coefficients: &[Vec<BigRational>],
        radius_squared: BigRational,
        measure: LastIterateMeasure,
    ) -> Result<Self, PepError> {
        check_horizon(coefficients.len())?;
        if !is_finite(&radius_squared) || radius_squared.is_negative() {
            return Err(PepError::Radius);
        }
        if !coefficients
            .iter()
            .enumerate()
            .all(|(k, row)| row.len() == k + 1 && row.iter().all(is_finite))
        {
            return Err(PepError::StepCoefficients);
        }
        let samples = oracle_samples(coefficients);
        let dimension = samples.len();
        let mut radius = PepForm::default();
        radius.add_constant(radius_squared.reduced());
        radius.add_inner_product(&samples[0].point, &samples[0].point, &-BigRational::one());
        let mut inequalities = vec![radius];
        inequalities.extend(
            ordered_pairs(dimension).map(|(i, j)| interpolation(class, &samples[i], &samples[j])),
        );
        if class.strong_convexity() == class.smoothness() {
            inequalities.extend(samples[..dimension - 1].iter().map(|sample| {
                let residual = difference(&sample.gradient, &sample.point, class.smoothness());
                let mut constraint = PepForm::default();
                constraint.add_inner_product(&residual, &residual, &-BigRational::one());
                constraint
            }));
        }
        let objective = measure_at(measure, &samples[dimension - 2]);
        Ok(Self {
            dimension,
            inequalities,
            objective,
        })
    }

    /// Constructs the squared-distance PEP and an exact upper certificate for
    /// GD with the minimax constant step `h=2/(L+μ)` for this distance criterion.
    /// The bound is `(L−μ)^{2N}/(L+μ)^{2N} ⋅ R²`;
    /// an endpoint-curvature quadratic at initial distance `R` attains it.
    /// For `μ=0`, use a flat direction and a chosen minimizer. For `N=0`
    /// the bound is just `R²`.
    pub fn optimal_gradient_distance(
        class: &SmoothClass,
        steps: usize,
        radius_squared: BigRational,
    ) -> Result<(Self, PepUpperBound), PepError> {
        let (step, factor) = class.optimal_gradient_distance_step();
        let method = FixedStepMethod::GradientDescent { step: step.clone() };
        let sdp = Self::for_method(
            class,
            &method,
            steps,
            radius_squared.clone(),
            LastIterateMeasure::SquaredDistance,
        )?;
        let factor_squared = factor.pow(2);
        let mut powers = vec![BigRational::one(); steps + 1];
        for i in 1..=steps {
            powers[i] = &powers[i - 1] * &factor_squared;
        }
        let mut multipliers = vec![BigRational::zero(); sdp.inequalities.len()];
        multipliers[0] = powers[steps].clone();
        let optimum = sdp.dimension - 1;
        let gap = class.smoothness() - class.strong_convexity();
        let step_squared = step.pow(2);
        if gap.is_zero() {
            let start = 1 + sdp.dimension * (sdp.dimension - 1);
            for i in 0..steps {
                multipliers[start + i] = &powers[steps - 1 - i] * &step_squared;
            }
        } else {
            let scale = step_squared * gap;
            for (index, (i, j)) in ordered_pairs(sdp.dimension).enumerate() {
                let sample = if i == optimum {
                    j
                } else if j == optimum {
                    i
                } else {
                    continue;
                };
                if sample < steps {
                    multipliers[index + 1] = &powers[steps - 1 - sample] * &scale;
                }
            }
        }
        let bound = &powers[steps] * radius_squared.reduced();
        Ok((sdp, PepUpperBound::new(bound, multipliers)))
    }

    /// Sharp `f(x_N)−f*` bound for GD with `h=1/L` on convex `L`-smooth objectives.
    /// The exact bound `L⋅R²/(2(2N+1))` is attained by a one-dimensional Huber
    /// function with curvature `L` in `[-R/(2N+1), R/(2N+1)]` and affine tails.
    /// The claim fixes the step at `1/L`; it does not minimize the objective gap
    /// over all possible fixed steps.
    pub fn smooth_convex_gradient_objective(
        smoothness: BigRational,
        steps: usize,
        radius_squared: BigRational,
    ) -> Result<(Self, PepUpperBound), PepError> {
        let class = SmoothClass::new(BigRational::zero(), smoothness)?;
        let step = class.smoothness().recip();
        Self::gradient_objective_certificate(&class, steps, radius_squared, step)
    }

    /// Sharp `f(x_N)−f*` bound for GD with a constant step `0 < h ≤ 1/L`.
    /// An exact certificate proves `L⋅R²/(2(2NhL+1))`, attained by the Huber
    /// function with curvature `L` and transition radius `R/(2NhL+1)`.
    pub fn smooth_convex_gradient_objective_with_step(
        smoothness: BigRational,
        steps: usize,
        radius_squared: BigRational,
        step: BigRational,
    ) -> Result<(Self, PepUpperBound), PepError> {
        let class = SmoothClass::new(BigRational::zero(), smoothness)?;
        if !is_finite(&step) {
            return Err(PepError::ObjectiveStep);
        }
        let step = step.reduced();
        if !step.is_positive() || class.smoothness() * &step > BigRational::one() {
            return Err(PepError::ObjectiveStep);
        }
        Self::gradient_objective_certificate(&class, steps, radius_squared, step)
    }

    fn gradient_objective_certificate(
        class: &SmoothClass,
        steps: usize,
        radius_squared: BigRational,
        step: BigRational,
    ) -> Result<(Self, PepUpperBound), PepError> {
        let normalized_step = class.smoothness() * &step;
        let method = FixedStepMethod::GradientDescent { step };
        let sdp = Self::for_method(
            class,
            &method,
            steps,
            radius_squared.clone(),
            LastIterateMeasure::ObjectiveGap,
        )?;
        let denominator =
            (BigRational::one() + normalized_step * BigInt::from(2 * steps)) * BigInt::from(2);
        let radius_weight = class.smoothness() / denominator;
        // The gradient Gram Schur complement interpolates affinely between the
        // zero-step weighted-variance slack and the unit-step certificate.
        let adjacent: Vec<_> = (0..steps)
            .map(|i| BigRational::new(BigInt::from(i + 1), BigInt::from(2 * steps - i)))
            .chain(std::iter::once(BigRational::one()))
            .collect();
        let mut multipliers = vec![radius_weight.clone()];
        multipliers.extend(ordered_pairs(sdp.dimension).map(|(i, j)| {
            if i == sdp.dimension - 1 {
                if j == 0 {
                    adjacent[j].clone()
                } else {
                    &adjacent[j] - &adjacent[j - 1]
                }
            } else if i < steps && j == i + 1 {
                adjacent[i].clone()
            } else {
                BigRational::zero()
            }
        }));
        let bound = radius_squared.reduced() * radius_weight;
        Ok((sdp, PepUpperBound::new(bound, multipliers)))
    }

    /// Minimax one-step GD for the objective gap on convex `L`-smooth objectives.
    /// Returns the step `3/(2L)`, its PEP, and the sharp upper bound `LR²/8`.
    /// For smaller nonnegative steps, a Huber objective gives
    /// `LR²/[2(1+2hL)]`; for larger steps, the curvature-`L` quadratic gives
    /// `LR²(1-hL)²/2`. Both witnesses attain the bound at the returned step.
    pub fn optimal_one_step_gradient_objective(
        smoothness: BigRational,
        radius_squared: BigRational,
    ) -> Result<(BigRational, Self, PepUpperBound), PepError> {
        let class = SmoothClass::new(BigRational::zero(), smoothness)?;
        let step = BigRational::new(3.into(), 2.into()) / class.smoothness();
        let method = FixedStepMethod::GradientDescent { step: step.clone() };
        let sdp = Self::for_method(
            &class,
            &method,
            1,
            radius_squared.clone(),
            LastIterateMeasure::ObjectiveGap,
        )?;
        let radius_weight = class.smoothness() / BigInt::from(8);
        let mut multipliers = vec![radius_weight.clone()];
        multipliers.extend(ordered_pairs(sdp.dimension).map(|pair| {
            if matches!(pair, (0, 1) | (2, 0) | (2, 1)) {
                BigRational::new(1.into(), 2.into())
            } else {
                BigRational::zero()
            }
        }));
        let proof = PepUpperBound::new(radius_squared.reduced() * radius_weight, multipliers);
        Ok((step, sdp, proof))
    }

    /// Symbolic Gram matrix; lower and upper triangles share the same symbols.
    pub fn symbolic_gram(&self) -> Result<SymbolicExprMatrix, PepError> {
        let triplets = (0..self.dimension)
            .flat_map(|i| (0..self.dimension).map(move |j| (i, j, gram_entry(i, j))));
        Ok(SymbolicExprMatrix::from_triplets(
            self.dimension,
            self.dimension,
            triplets,
        )?)
    }

    /// Each form must be nonnegative: radius first; then distinct ordered
    /// pairs `(i,j)` in lexicographic order with the optimum last; finally, for
    /// `μ=L`, one gradient compatibility form per oracle point in step order.
    pub fn inequalities(&self) -> &[PepForm] {
        &self.inequalities
    }

    pub fn objective(&self) -> &PepForm {
        &self.objective
    }

    /// Checks the coefficient identity `bound − objective = Σ λ_i I_i + ⟨S,G⟩ + r`,
    /// where `λ_i,r >= 0` and `S` must admit an exact rational weighted SOS.
    pub fn verify_upper_bound(&self, candidate: &PepUpperBound) -> Result<bool, PepError> {
        if !is_finite(&candidate.bound)
            || candidate.multipliers.len() != self.inequalities.len()
            || !candidate.multipliers.iter().all(is_finite)
        {
            return Err(PepError::UpperBound);
        }
        if candidate.multipliers.iter().any(Signed::is_negative) {
            return Ok(false);
        }
        let mut residual = PepForm::default();
        residual.add_constant(candidate.bound.reduced());
        residual.add_scaled(&self.objective, &-BigRational::one());
        for (form, weight) in self.inequalities.iter().zip(&candidate.multipliers) {
            residual.add_scaled(form, &-weight.reduced());
        }
        match residual.nonnegative_slack(self.dimension) {
            Some(matrix) => is_positive_semidefinite(matrix),
            None => Ok(false),
        }
    }

    /// Returns the exact objective on a rational feasible witness, or `None`
    /// for a nonsymmetric, indefinite, or interpolation-infeasible witness.
    pub fn evaluate_feasible(
        &self,
        gram: &[Vec<BigRational>],
        values: &[BigRational],
    ) -> Result<Option<BigRational>, PepError> {
        if gram.len() != self.dimension
            || values.len() + 1 != self.dimension
            || gram
                .iter()
                .any(|row| row.len() != self.dimension || !row.iter().all(is_finite))
            || !values.iter().all(is_finite)
        {
            return Err(PepError::Witness);
        }
        if self
            .inequalities
            .iter()
            .any(|form| form.evaluate(gram, values).is_negative())
            || !is_positive_semidefinite(gram.to_vec())?
        {
            return Ok(None);
        }
        Ok(Some(self.objective.evaluate(gram, values)))
    }
}

impl FixedStepMethod {
    fn coefficients(&self, steps: usize) -> Result<Vec<Vec<BigRational>>, PepError> {
        check_horizon(steps)?;
        let (step, momentum) = match self {
            Self::GradientDescent { step } => (step, BigRational::zero()),
            Self::HeavyBall { step, momentum } | Self::Nesterov { step, momentum } => {
                if !is_finite(momentum) {
                    return Err(PepError::StepCoefficients);
                }
                (step, momentum.reduced())
            }
        };
        if !is_finite(step) {
            return Err(PepError::StepCoefficients);
        }
        let step = step.reduced();
        let mut rows: Vec<Vec<BigRational>> = Vec::with_capacity(steps);
        let mut previous_descent = Vec::new();
        for k in 0..steps {
            let previous = rows.last().map(Vec::as_slice).unwrap_or_default();
            let mut descent = previous.to_vec();
            descent.push(step.clone());
            let next = match self {
                Self::GradientDescent { .. } => descent,
                Self::HeavyBall { .. } => {
                    let earlier = if k < 2 { &[] } else { rows[k - 2].as_slice() };
                    add_momentum(&mut descent, previous, earlier, &momentum);
                    descent
                }
                Self::Nesterov { .. } => {
                    let mut query = descent.clone();
                    add_momentum(&mut query, &descent, &previous_descent, &momentum);
                    previous_descent = descent;
                    query
                }
            };
            rows.push(next);
        }
        Ok(rows)
    }
}

struct OracleSample {
    point: Vec<BigRational>,
    gradient: Vec<BigRational>,
    value: Option<usize>,
}

fn oracle_samples(coefficients: &[Vec<BigRational>]) -> Vec<OracleSample> {
    let dimension = coefficients.len() + 2;
    let zero = vec![BigRational::zero(); dimension];
    let mut samples = Vec::with_capacity(dimension);
    for (i, row) in std::iter::once(&[][..])
        .chain(coefficients.iter().map(Vec::as_slice))
        .enumerate()
    {
        let mut point = zero.clone();
        point[0] = BigRational::one();
        for (target, step) in point[1..].iter_mut().zip(row) {
            *target = -step.reduced();
        }
        let mut gradient = zero.clone();
        gradient[i + 1] = BigRational::one();
        samples.push(OracleSample {
            point,
            gradient,
            value: Some(i),
        });
    }
    samples.push(OracleSample {
        point: zero.clone(),
        gradient: zero,
        value: None,
    });
    samples
}

fn interpolation(class: &SmoothClass, i: &OracleSample, j: &OracleSample) -> PepForm {
    let mu = class.strong_convexity();
    let delta = difference(&i.point, &j.point, &BigRational::one());
    let mut form = PepForm::default();
    if let Some(value) = i.value {
        form.add_value(value, BigRational::one());
    }
    if let Some(value) = j.value {
        form.add_value(value, -BigRational::one());
    }
    form.add_inner_product(&j.gradient, &delta, &-BigRational::one());
    form.add_inner_product(&delta, &delta, &(-mu / BigInt::from(2)));
    let gap = class.smoothness() - mu;
    if !gap.is_zero() {
        let gradient_delta = difference(&i.gradient, &j.gradient, &BigRational::one());
        let residual = difference(&gradient_delta, &delta, mu);
        let weight = -(gap * BigInt::from(2)).recip();
        form.add_inner_product(&residual, &residual, &weight);
    }
    form
}

fn measure_at(measure: LastIterateMeasure, sample: &OracleSample) -> PepForm {
    let mut form = PepForm::default();
    match measure {
        LastIterateMeasure::ObjectiveGap => {
            form.add_value(
                sample.value.expect("measured oracle point has a value"),
                BigRational::one(),
            );
        }
        LastIterateMeasure::SquaredDistance => {
            form.add_inner_product(&sample.point, &sample.point, &BigRational::one());
        }
        LastIterateMeasure::SquaredGradient => {
            form.add_inner_product(&sample.gradient, &sample.gradient, &BigRational::one());
        }
    }
    form
}

fn ordered_pairs(count: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..count).flat_map(move |i| (0..count).filter(move |&j| i != j).map(move |j| (i, j)))
}

fn difference(
    left: &[BigRational],
    right: &[BigRational],
    scale: &BigRational,
) -> Vec<BigRational> {
    left.iter()
        .zip(right)
        .map(|(left, right)| left - scale * right)
        .collect()
}

fn add_momentum(
    output: &mut [BigRational],
    now: &[BigRational],
    earlier: &[BigRational],
    momentum: &BigRational,
) {
    for (out, current) in output.iter_mut().zip(now) {
        *out += momentum * current;
    }
    for (out, earlier) in output.iter_mut().zip(earlier) {
        *out -= momentum * earlier;
    }
}

fn is_positive_semidefinite(matrix: Vec<Vec<BigRational>>) -> Result<bool, PepError> {
    let n = matrix.len();
    let variables = (0..n)
        .map(|i| Symbol::new(format!("pep_basis_{i}")))
        .collect();
    let monomials = (0..n)
        .map(|i| (0..n).map(|j| u32::from(i == j)).collect())
        .collect();
    let limits = CadLimits::default()
        .with_max_variables(n)
        .with_elimination_limits(EliminationLimits {
            max_sylvester_dimension: n,
            ..EliminationLimits::default()
        });
    let certificate = SosCertificate::from_gram(variables, monomials, matrix, limits)?;
    Ok(certificate.weighted_squares(limits)?.is_some())
}

fn is_finite(value: &BigRational) -> bool {
    !value.denom().is_zero()
}

fn check_horizon(steps: usize) -> Result<(), PepError> {
    if steps > MAX_PEP_STEPS {
        Err(PepError::Horizon)
    } else {
        Ok(())
    }
}
