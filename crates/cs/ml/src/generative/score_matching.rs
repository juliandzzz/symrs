//! Local integrands for DSM, implicit/sliced score matching, and path ELBOs.

use std::collections::BTreeSet;

use symrs::{Expr, Symbol, differentiate, ln};

use super::gaussian::positive;
use super::{DiffusionPath, GaussianKernel, GenerativeError, check_dimension};

/// The single-sample DSM loss `||sθ(x) − ∇ₓ log p(x|x₀)||²`, with no factor `½`.
/// Taking expectations gives the marginal score MSE plus a model-independent
/// conditional-variance term, provided the scores are square-integrable and
/// differentiation under the marginalization integral is valid.
pub fn denoising_score_loss(
    kernel: &GaussianKernel,
    observed: &[Expr],
    initial: &[Expr],
    model_score: &[Expr],
) -> Result<Expr, GenerativeError> {
    check_dimension(observed.len(), model_score.len())?;
    let target = kernel.conditional_score(observed, initial)?;
    Ok(Expr::add(model_score.iter().zip(target).map(|(s, y)| {
        let error = s - y;
        &error * &error
    })))
}

/// The Hyvärinen integrand `½||sθ(x)||² + divₓ sθ(x)`.
/// Its expectation is half the marginal score MSE up to `−½ E||∇log p||²`
/// if the density and model are differentiable, relevant integrals are finite,
/// and boundary flux vanishes in integration by parts.
pub fn implicit_score_loss(
    states: &[Symbol],
    model_score: &[Expr],
) -> Result<Expr, GenerativeError> {
    check_coordinates(states, model_score)?;
    let trace = states
        .iter()
        .zip(model_score)
        .map(|(x, s)| differentiate(s, x))
        .collect::<Result<Vec<_>, _>>()?;
    let norm = Expr::add(model_score.iter().map(|s| s * s));
    Ok(Expr::rational(1, 2)? * norm + Expr::add(trace))
}

/// `½(vᵀsθ)² + vᵀ Jₓ(sθ) v` for one state-independent probe `v`.
/// With `E[vvᵀ] = I` and integrable terms, its probe expectation is exactly
/// the implicit loss; under the same boundary assumptions it is equivalent
/// to half the marginal score MSE up to a model-independent term.
pub fn sliced_score_loss(
    states: &[Symbol],
    model_score: &[Expr],
    probe: &[Expr],
) -> Result<Expr, GenerativeError> {
    check_coordinates(states, model_score)?;
    check_dimension(states.len(), probe.len())?;
    if probe
        .iter()
        .flat_map(Expr::free_symbols_iter)
        .any(|symbol| states.contains(symbol))
    {
        return Err(GenerativeError::InvalidCoordinates);
    }
    let projection = Expr::add(probe.iter().zip(model_score).map(|(v, s)| v * s));
    let directional = states
        .iter()
        .zip(probe)
        .map(|(x, v)| Ok(v * differentiate(&projection, x)?))
        .collect::<Result<Vec<_>, GenerativeError>>()?;
    Ok(Expr::rational(1, 2)? * &projection * &projection + Expr::add(directional))
}

/// Interior path-KL integrand `½ g(t)² ||sθ(x) − ∇ₓlog p(x | x₀)||²`.
/// For a nondegenerate additive diffusion on `[δ,T]`, `δ > 0`, the reverse
/// diffusion with score `sθ` must have the same noise coefficient. Under the
/// absolute-continuity/integrability hypotheses of Girsanov, the **negative**
/// path ELBO is the expectation of the integrated term, plus the conditional
/// terminal-to-prior KL and the decoder reconstruction loss at `δ`. Dropping
/// those boundary terms need not preserve a likelihood bound; this function
/// does not claim endpoint limits, or that unweighted DSM equals the ELBO.
pub fn likelihood_weighted_dsm(
    path: &DiffusionPath,
    observed: &[Expr],
    initial: &[Expr],
    model_score: &[Expr],
) -> Result<Expr, GenerativeError> {
    Ok(Expr::rational(1, 2)?
        * path.diffusion_variance()?
        * denoising_score_loss(&path.kernel(), observed, initial, model_score)?)
}

/// Conditional terminal KL to `N(0,I)` for a nonsingular Gaussian transition.
/// For terminal law `N(α x₀, v I)` the expression is
/// `½[α²||x₀||² + d(v−1−log v)]`. Evaluate the kernel at the actual terminal time.
pub fn standard_normal_terminal_kl(
    kernel: &GaussianKernel,
    initial: &[Expr],
) -> Result<Expr, GenerativeError> {
    check_dimension(initial.len(), initial.len())?;
    let (signal, variance) = kernel.coefficients();
    let variance = positive(variance, "terminal variance")?;
    let mean_squared = signal * signal * Expr::add(initial.iter().map(|x| x * x));
    let covariance = Expr::integer(initial.len()) * (&variance - 1 - ln(&variance));
    Ok(Expr::rational(1, 2)? * (mean_squared + covariance))
}

fn check_coordinates(states: &[Symbol], model_score: &[Expr]) -> Result<(), GenerativeError> {
    check_dimension(states.len(), model_score.len())?;
    if states.iter().collect::<BTreeSet<_>>().len() != states.len() {
        return Err(GenerativeError::InvalidCoordinates);
    }
    Ok(())
}
