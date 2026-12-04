//! Exact scalar cumulant generating functions and large-deviation rates.

use std::collections::HashMap;

use symrs::math::transcendental_solver::{
    SymbolicSet, TranscendentalSolveError, solve_transcendental,
};
use symrs::math::{
    PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, SolveSetResource, SolveSetUnsupported,
    exact_equal, is_exact_positive,
};
use symrs::{Assumptions, DifferentiationError, Piecewise, differentiate};
use symrs_core::{
    DomainCondition, Expr, ExprError, ExprView, RewriteRule, Symbol, rewrite_bottom_up, substitute,
};
use thiserror::Error;

use super::expressions::{
    bounded_count, is_one, is_zero, mul, one, positive, probability, real, sub, zero,
};
use super::{Distribution, ProbabilityError, piecewise};

mod distributions;
mod markov;

pub use markov::{ctmc_occupation_cgf, dtmc_occupation_cgf};

/// An exact scalar CGF with explicit convergence conditions on its expression.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CumulantGeneratingFunction {
    tilt: Symbol,
    expression: Expr,
    distribution: Option<Distribution>,
}

/// Failure to construct a CGF or certify a symbolic rate value.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum LargeDeviationError {
    #[error("no supported Cramér CGF for {0}")]
    UnsupportedDistribution(&'static str),
    #[error("the tilt variable occurs in a parameter, interval endpoint, or rate argument")]
    TiltCollision,
    #[error("the cumulant generating function must be zero at zero tilt")]
    NotNormalized,
    #[error("expression is undefined at this tilt")]
    OutsideTiltDomain,
    #[error("no interior saddle; the supplied CGF does not specify the boundary rate")]
    NoInteriorSaddle,
    #[error("the CAS did not determine a unique interior saddle")]
    UnresolvedSaddle,
    #[error("empirical and reference probability vectors must have the same nonzero length")]
    AlphabetSize,
    #[error(transparent)]
    Probability(#[from] ProbabilityError),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    SaddleUnsupported(#[from] SolveSetUnsupported),
    #[error(transparent)]
    SaddleResource(#[from] SolveSetResource),
    #[error(transparent)]
    TranscendentalSolve(#[from] TranscendentalSolveError),
    #[error(transparent)]
    AlgebraicSolve(#[from] symrs::math::SolveSetError),
    #[error(transparent)]
    RationalFunction(#[from] symrs::RationalFunctionError),
}

impl CumulantGeneratingFunction {
    /// Constructs the CGF of a supported distribution, including its parameter
    /// and convergence conditions. The tilt must be distinct from all parameters.
    pub fn from_distribution(
        distribution: &Distribution,
        tilt: Symbol,
    ) -> Result<Self, LargeDeviationError> {
        let expression = distributions::cgf(distribution, &tilt)?;
        Ok(Self {
            tilt,
            expression,
            distribution: Some(distribution.clone()),
        })
    }

    /// Supplies a real CGF on the interior of its effective domain. A missing
    /// endpoint is unbounded. The open interval must contain zero. Additional
    /// expression guards must hold throughout the interval, not punch holes in it.
    /// The caller certifies normalization, convexity, differentiability, and the
    /// effective domain; this constructor rejects contradictions it can prove,
    /// but does not establish those analytic properties.
    pub fn from_expr(
        expression: Expr,
        tilt: Symbol,
        lower: Option<Expr>,
        upper: Option<Expr>,
    ) -> Result<Self, LargeDeviationError> {
        let t = Expr::symbol(tilt.name());
        for bound in lower.iter().chain(upper.iter()) {
            reject_tilt(bound, &tilt)?;
        }
        let lower = lower
            .map(|bound| positive(sub(t.clone(), real(bound)?), "tilt above lower endpoint"))
            .transpose()?;
        let upper = upper
            .map(|bound| positive(sub(real(bound)?, t), "tilt below upper endpoint"))
            .transpose()?;
        let expression = real(expression)?.with_conditions(
            lower
                .iter()
                .chain(upper.iter())
                .flat_map(|bound| bound.domain_conditions().iter().cloned()),
        );
        let cgf = Self::certified(tilt, expression);
        if exact_equal(&cgf.at(&zero())?, &zero()) == PredicateDecision::False {
            return Err(LargeDeviationError::NotNormalized);
        }
        Ok(cgf)
    }

    /// Tilt variable of the function.
    #[must_use]
    pub fn tilt(&self) -> &Symbol {
        &self.tilt
    }

    /// CGF expression, carrying its real-domain and convergence guards.
    #[must_use]
    pub fn expression(&self) -> &Expr {
        &self.expression
    }

    /// Evaluates a tilt symbolically and rejects a provably invalid value.
    pub fn at(&self, tilt: &Expr) -> Result<Expr, LargeDeviationError> {
        let value = real(tilt.clone())?;
        let result = substitute(
            &self.expression,
            &HashMap::from([(Expr::symbol(self.tilt.name()), value.clone())]),
        )?;
        check_tilt_domain(
            rewrite_bottom_up(&result, &TiltIdentities)?
                .with_conditions(value.domain_conditions().iter().cloned()),
        )
    }

    /// Computes the Legendre–Fenchel rate at `x` using a CAS saddle equation.
    /// For distribution-backed CGFs, support boundaries and point masses have
    /// explicit rates. For a supplied CGF only a resolved interior saddle is
    /// supported; an absent or ambiguous saddle does not imply infinite rate.
    pub fn cramer_rate(&self, x: &Expr) -> Result<Piecewise, LargeDeviationError> {
        reject_tilt(x, &self.tilt)?;
        let x = real(x.clone())?;
        if let Some(distribution) = &self.distribution {
            return distributions::rate(&self.expression, &self.tilt, distribution, &x);
        }
        let residual = sub(differentiate(&self.expression, &self.tilt)?, x.clone());
        let saddle = match solve_transcendental(&residual, &self.tilt)? {
            SymbolicSet::Finite(mut roots) if roots.len() == 1 => roots.pop().expect("unique root"),
            SymbolicSet::Empty => return Err(LargeDeviationError::NoInteriorSaddle),
            _ => return Err(LargeDeviationError::UnresolvedSaddle),
        };
        let rate = sub(mul([x, saddle.clone()]), self.at(&saddle)?);
        Ok(piecewise([], rate))
    }

    fn certified(tilt: Symbol, expression: Expr) -> Self {
        Self {
            tilt,
            expression,
            distribution: None,
        }
    }
}

/// Conjugate of a caller-supplied limiting scaled CGF
/// `Λ(t) = lim_n a_n^{-1} log E[exp(a_n t X_n)]`, with `a_n → ∞`.
///
/// This does not take a limit or certify an LDP. The standard full scalar
/// Gärtner–Ellis theorem requires the limit to exist as an extended-real
/// function for every tilt, zero in the interior of its effective domain,
/// and lower semicontinuity and essential smoothness (differentiability on
/// the interior and steepness at finite domain boundaries). This routine
/// computes only the conjugate cases supported by [`CumulantGeneratingFunction::cramer_rate`].
pub fn gartner_ellis_rate(
    limit: &CumulantGeneratingFunction,
    x: &Expr,
) -> Result<Piecewise, LargeDeviationError> {
    limit.cramer_rate(x)
}

/// Sanov rate `D(empirical || reference)` on a common finite alphabet (nats).
/// Terms with zero empirical mass are zero; positive empirical mass at a
/// zero reference mass gives positive `Infinity`. If symbolic, `RelativeEntropy`
/// terms retain those conventions and each input vector keeps its simplex guards.
pub fn sanov_rate(empirical: &[Expr], reference: &[Expr]) -> Result<Expr, LargeDeviationError> {
    if empirical.is_empty() || empirical.len() != reference.len() {
        return Err(LargeDeviationError::AlphabetSize);
    }
    bounded_count(empirical.len() as u64)?;
    let p = simplex(empirical)?;
    let q = simplex(reference)?;
    let conditions = p
        .iter()
        .chain(&q)
        .flat_map(|v| v.domain_conditions().iter().cloned());
    let terms = p
        .iter()
        .zip(&q)
        .map(|(p, q)| super::info::relative_entropy(p.clone(), q.clone()));
    let mut finite = Vec::with_capacity(p.len());
    for term in terms {
        if term.without_conditions() == infinity() {
            return Ok(infinity().with_conditions(conditions));
        }
        finite.push(term);
    }
    Ok(Expr::add(finite).with_conditions(conditions))
}

fn simplex(values: &[Expr]) -> Result<Vec<Expr>, ProbabilityError> {
    let mut values = values
        .iter()
        .cloned()
        .map(probability)
        .collect::<Result<Vec<_>, _>>()?;
    let sum = Expr::add(values.iter().cloned());
    if !is_one(&sum) {
        if sum.as_rational().is_some() {
            return Err(ProbabilityError::InvalidParameter(
                "probabilities must sum to one",
            ));
        }
        values[0] = values[0].with_domain_condition(DomainCondition::predicate(
            "algebra.equal",
            [sum, super::expressions::one()],
        ));
    }
    Ok(values)
}

fn infinity() -> Expr {
    Expr::symbol("Infinity")
}

fn reject_tilt(value: &Expr, tilt: &Symbol) -> Result<(), LargeDeviationError> {
    if value.contains_symbol(tilt) {
        return Err(LargeDeviationError::TiltCollision);
    }
    Ok(())
}

fn check_tilt_domain(value: Expr) -> Result<Expr, LargeDeviationError> {
    let assumptions = Assumptions::new();
    for condition in value.domain_conditions() {
        let decision = match condition {
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE =>
            {
                let [operand] = args.as_ref() else {
                    return Err(LargeDeviationError::OutsideTiltDomain);
                };
                is_exact_positive(&rewrite_bottom_up(
                    &operand.without_conditions(),
                    &TiltIdentities,
                )?)
            }
            _ => assumptions.decide_domain_condition(condition),
        };
        if decision == PredicateDecision::False {
            return Err(LargeDeviationError::OutsideTiltDomain);
        }
    }
    Ok(value)
}

// The general elementary simplifier can split log(a/b) on a smaller sign
// domain. These evaluation identities leave all original log branches intact.
struct TiltIdentities;

impl RewriteRule for TiltIdentities {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Function {
            function,
            args: [argument],
        } = expression.view()
        else {
            return None;
        };
        match function.name() {
            "exp" | "Exp" if is_zero(argument) => Some(one()),
            "log" | "Log" | "ln" | "Ln" if is_one(argument) => Some(zero()),
            "exp" | "Exp" => {
                let ExprView::Function {
                    function,
                    args: [positive_argument],
                } = argument.view()
                else {
                    return None;
                };
                (matches!(function.name(), "log" | "Log" | "ln" | "Ln")
                    && is_exact_positive(positive_argument) == PredicateDecision::True)
                    .then(|| positive_argument.clone())
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
