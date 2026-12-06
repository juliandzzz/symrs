//! Canonical generalized linear models, exact unit deviance, and IRLS.

use std::num::NonZeroU64;

use symrs::SymbolicExprMatrix;
use symrs_core::Expr;

use super::{InferenceError, column_matrix, design_matrix, exact_count, require_sample};
use crate::ProbabilityError;
use crate::expressions::{
    add, div, exp, int, is_one, is_zero, log, mul, neg, one, positive, pow, real, sub,
};

/// Canonical GLM families, with means on the response (not probability) scale.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GlmFamily {
    /// Normal response, identity link and constant variance function.
    Gaussian,
    /// Poisson count, log link, unit dispersion.
    Poisson,
    /// Binomial count with the same positive trial count in each row, logit
    /// link on `mean/trials`, unit dispersion. One trial is Bernoulli.
    Binomial(NonZeroU64),
    /// Gamma response, natural-parameter link `−1/mean`.
    Gamma,
}

/// One exact Fisher-scoring linearization at supplied fitted means.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FisherScoring {
    score: SymbolicExprMatrix,
    information: SymbolicExprMatrix,
    weights: Vec<Expr>,
    working_response: Vec<Expr>,
}

impl GlmFamily {
    /// The canonical link `η = g(μ)`, for interior response means.
    pub fn canonical_link(self, mean: &Expr) -> Result<Expr, InferenceError> {
        Ok(self.link(self.interior_mean(mean.clone())?))
    }

    /// The inverse canonical link, returning the mean on the response scale.
    pub fn inverse_link(self, predictor: &Expr) -> Result<Expr, InferenceError> {
        let eta = real(predictor.clone())?;
        Ok(match self {
            Self::Gaussian => eta,
            Self::Poisson => exp(eta),
            Self::Binomial(trials) => div(int(trials.get()), add([one(), exp(neg(eta))])),
            Self::Gamma => div(one(), positive(neg(eta), "negative Gamma predictor")?),
        })
    }

    /// Sum of unit deviances (not divided by dispersion) at interior means.
    /// The saturated reference includes observed discrete endpoints, with
    /// `0 log(0/μ) = 0`. Count responses must be exact nonnegative integers.
    pub fn deviance(self, response: &[Expr], means: &[Expr]) -> Result<Expr, InferenceError> {
        require_sample(response.len())?;
        if response.len() != means.len() {
            return Err(InferenceError::InvalidDimension(
                "one fitted mean is required per response",
            ));
        }
        let terms = response
            .iter()
            .zip(means)
            .map(|(y, mean)| {
                let y = self.observation(y.clone())?;
                let mean = self.interior_mean(mean.clone())?;
                Ok(self.unit_deviance(y, mean))
            })
            .collect::<Result<Vec<_>, InferenceError>>()?;
        Ok(add(terms))
    }

    /// Constructs the symbolic score, expected information, and IRLS working
    /// weights and response for a fixed design. Supply one interior response
    /// mean per observation. Gaussian and Gamma require positive dispersion;
    /// Poisson and Binomial require exact unit dispersion.
    pub fn fisher_scoring(
        self,
        design: &[Vec<Expr>],
        response: &[Expr],
        means: &[Expr],
        dispersion: &Expr,
    ) -> Result<FisherScoring, InferenceError> {
        let x = design_matrix(design, response.len())?;
        if means.len() != response.len() {
            return Err(InferenceError::InvalidDimension(
                "one fitted mean is required per response",
            ));
        }
        if matches!(self, Self::Poisson | Self::Binomial(_)) && !is_one(dispersion) {
            return Err(ProbabilityError::InvalidParameter(
                "Poisson and Binomial dispersion must equal one",
            )
            .into());
        }
        let phi = positive(dispersion.clone(), "GLM dispersion")?;
        let n = response.len();
        let mut scaled_residuals = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let mut working_response = Vec::with_capacity(n);
        for (y, mean) in response.iter().zip(means) {
            let y = self.observation(y.clone())?;
            let mean = self.interior_mean(mean.clone())?;
            let residual = sub(y, mean.clone());
            let variance = self.variance_function(mean.clone());
            scaled_residuals.push(div(residual.clone(), phi.clone()));
            weights.push(div(variance.clone(), phi.clone()));
            working_response.push(add([self.link(mean), div(residual, variance)]));
        }
        let diagonal = SymbolicExprMatrix::from_triplets(
            n,
            n,
            weights
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, weight)| (i, i, weight)),
        )?;
        let xt = x.transpose()?;
        let score = xt.mul(&column_matrix(scaled_residuals)?)?;
        let information = xt.mul(&diagonal)?.mul(&x)?;
        Ok(FisherScoring {
            score,
            information,
            weights,
            working_response,
        })
    }

    fn observation(self, value: Expr) -> Result<Expr, InferenceError> {
        match self {
            Self::Gaussian => Ok(real(value)?),
            Self::Gamma => Ok(positive(value, "Gamma response")?),
            Self::Poisson => {
                exact_count(&value, None)?;
                Ok(value)
            }
            Self::Binomial(trials) => {
                exact_count(&value, Some(trials.get()))?;
                Ok(value)
            }
        }
    }

    fn interior_mean(self, mean: Expr) -> Result<Expr, InferenceError> {
        match self {
            Self::Gaussian => Ok(real(mean)?),
            Self::Poisson | Self::Gamma => Ok(positive(mean, "GLM mean")?),
            Self::Binomial(trials) => {
                let mean = positive(mean, "Binomial mean must exceed zero")?;
                let remaining = positive(
                    sub(int(trials.get()), mean.clone()),
                    "Binomial mean must be less than the trial count",
                )?;
                Ok(mean.with_conditions(remaining.domain_conditions().iter().cloned()))
            }
        }
    }

    fn link(self, mean: Expr) -> Expr {
        match self {
            Self::Gaussian => mean,
            Self::Poisson => log(mean),
            Self::Binomial(trials) => log(div(mean.clone(), sub(int(trials.get()), mean))),
            Self::Gamma => div(int(-1), mean),
        }
    }

    fn variance_function(self, mean: Expr) -> Expr {
        match self {
            Self::Gaussian => one().with_conditions(mean.domain_conditions().iter().cloned()),
            Self::Poisson => mean,
            Self::Binomial(trials) => {
                let n = int(trials.get());
                div(mul([mean.clone(), sub(n.clone(), mean)]), n)
            }
            Self::Gamma => pow(mean, 2),
        }
    }

    fn unit_deviance(self, response: Expr, mean: Expr) -> Expr {
        let half = match self {
            Self::Gaussian => return pow(sub(response, mean), 2),
            Self::Poisson => add([
                sub(mean.clone(), response.clone()),
                x_log_ratio(response, mean),
            ]),
            Self::Binomial(trials) => {
                let n = int(trials.get());
                add([
                    x_log_ratio(response.clone(), mean.clone()),
                    x_log_ratio(sub(n.clone(), response), sub(n, mean)),
                ])
            }
            Self::Gamma => {
                let ratio = div(response, mean);
                sub(sub(ratio.clone(), one()), log(ratio))
            }
        };
        mul([int(2), half])
    }
}

impl FisherScoring {
    /// Score column `Xᵀ(y−μ)/φ`.
    #[must_use]
    pub fn score(&self) -> &SymbolicExprMatrix {
        &self.score
    }

    /// Expected information `Xᵀ W X`.
    #[must_use]
    pub fn information(&self) -> &SymbolicExprMatrix {
        &self.information
    }

    /// IRLS diagonal weights `V(μ)/φ`, in observation order.
    #[must_use]
    pub fn weights(&self) -> &[Expr] {
        &self.weights
    }

    /// IRLS working response `η + (y−μ)/V(μ)`, in observation order.
    #[must_use]
    pub fn working_response(&self) -> &[Expr] {
        &self.working_response
    }

    /// Coefficient increment from solving `I Δβ = U` over the supported
    /// rational-function matrix field. This does not certify convergence.
    pub fn coefficient_step(&self) -> Result<SymbolicExprMatrix, InferenceError> {
        Ok(self.information.solve(&self.score)?)
    }
}

fn x_log_ratio(value: Expr, reference: Expr) -> Expr {
    if is_zero(&value) {
        value.with_conditions(reference.domain_conditions().iter().cloned())
    } else {
        mul([value.clone(), log(div(value, reference))])
    }
}
