//! Exact scalar cumulant generating functions and large-deviation rates.

use std::collections::HashMap;

use symrs::math::transcendental_solver::{
    SymbolicSet, TranscendentalSolveError, solve_transcendental,
};
use symrs::math::{
    DifferentiationError, PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, SolveSetResource,
    SolveSetUnsupported, exact_equal, is_exact_positive,
};
use symrs::{Assumptions, Piecewise, differentiate};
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
    RationalFunction(#[from] symrs::math::RationalFunctionError),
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
mod tests {
    use std::collections::BTreeMap;

    use num_traits::ToPrimitive;
    use symrs::Predicate;
    use symrs::math::{BinaryPrecision, PiecewiseEvaluation, evaluate_real};

    use super::*;
    use crate::expressions::{add, int, is_zero, log, one, pow, rat};

    #[test]
    fn normal_rate_is_the_exact_quadratic_conjugate() {
        let law = Distribution::normal(int(2), int(3)).unwrap();
        let cgf = cgf(&law);
        assert_eq!(cgf.at(&zero()).unwrap().as_rational(), zero().as_rational());
        assert_eq!(rate(&cgf, int(5)).as_rational(), rat(3, 2).as_rational());
        assert!(is_zero(&rate(&cgf, int(2))));
    }

    #[test]
    fn bernoulli_rate_is_binary_kl_and_preserves_support() {
        let law = Distribution::bernoulli(rat(1, 2)).unwrap();
        let cgf = cgf(&law);
        let x = 0.25_f64;
        let expected = x * (2.0 * x).ln() + (1.0 - x) * (2.0 * (1.0 - x)).ln();
        assert_close(&rate(&cgf, rat(1, 4)), expected);
        assert_close(&rate(&cgf, zero()), 2.0_f64.ln());
        assert_close(&rate(&cgf, one()), 2.0_f64.ln());
        assert_eq!(rate(&cgf, int(-1)), infinity());
        assert_eq!(rate(&cgf, int(2)), infinity());
        assert_eq!(
            cgf.cramer_rate(&Expr::symbol("x"))
                .unwrap()
                .branches()
                .len(),
            4
        );
    }

    #[test]
    fn poisson_rate_has_finite_left_endpoint_and_infinite_negative_branch() {
        let law = Distribution::poisson(int(2)).unwrap();
        let cgf = cgf(&law);
        assert_close(&rate(&cgf, int(3)), 3.0 * 1.5_f64.ln() - 1.0);
        assert_eq!(rate(&cgf, zero()), int(2));
        assert_eq!(rate(&cgf, int(-1)), infinity());
    }

    #[test]
    fn exponential_rate_checks_convergence_and_nonattainable_support_boundary() {
        let cgf = cgf(&Distribution::exponential(int(2)).unwrap());
        assert_close(&rate(&cgf, one()), 1.0 - 2.0_f64.ln());
        assert_eq!(rate(&cgf, zero()), infinity());
        assert_eq!(rate(&cgf, int(-1)), infinity());
        assert!(matches!(
            cgf.at(&int(2)),
            Err(LargeDeviationError::OutsideTiltDomain)
        ));
        assert!(matches!(
            cgf.at(&int(3)),
            Err(LargeDeviationError::OutsideTiltDomain)
        ));
    }

    #[test]
    fn additional_families_use_their_own_parameterizations() {
        let binomial = cgf(&Distribution::binomial(4, rat(1, 2)).unwrap());
        assert_close(&rate(&binomial, one()), 0.5_f64.ln() + 3.0 * 1.5_f64.ln());
        let gamma = cgf(&Distribution::gamma(int(2), int(3)).unwrap());
        let chi_squared = cgf(&Distribution::chi_squared(int(4)).unwrap());
        assert!(is_zero(&rate(&gamma, rat(2, 3))));
        assert!(is_zero(&rate(&chi_squared, int(4))));
        let geometric = cgf(&Distribution::geometric(rat(1, 2)).unwrap());
        assert_close(
            &rate(&geometric, int(3)),
            (2.0_f64 / 3.0).ln() + 2.0 * (4.0_f64 / 3.0).ln(),
        );
        assert_close(&rate(&geometric, one()), 2.0_f64.ln());
        assert_eq!(rate(&geometric, zero()), infinity());
        assert!(matches!(
            geometric.at(&log(int(2))),
            Err(LargeDeviationError::OutsideTiltDomain)
        ));
    }

    #[test]
    fn point_masses_have_finite_rate_only_at_the_atom() {
        for (law, point) in [
            (Distribution::bernoulli(one()).unwrap(), 1),
            (Distribution::poisson(zero()).unwrap(), 0),
            (Distribution::binomial(4, one()).unwrap(), 4),
            (Distribution::geometric(one()).unwrap(), 1),
        ] {
            let cgf = cgf(&law);
            assert!(is_zero(&rate(&cgf, int(point))));
            assert_eq!(rate(&cgf, int(point + 1)), infinity());
        }
    }

    #[test]
    fn distribution_guards_and_symbolic_rate_branches_do_not_assume_nondegeneracy() {
        let p = Expr::symbol("p");
        let law = Distribution::bernoulli(p.clone()).unwrap();
        let cgf = cgf(&law);
        assert!(cgf.expression().domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::Predicate { name, .. } if name.as_ref() == "symrs::systems::unit_probability")));
        let rate = cgf.cramer_rate(&rat(1, 2)).unwrap();
        assert_eq!(rate.branches().len(), 2);
        let mut assumptions = Assumptions::new();
        assumptions
            .assume(Predicate::equal(p, one()), true)
            .unwrap();
        assert!(
            matches!(rate.evaluate(&assumptions), PiecewiseEvaluation::Selected { value, .. } if value.without_conditions() == infinity())
        );
        assert!(matches!(
            CumulantGeneratingFunction::from_distribution(&law, Symbol::new("p")),
            Err(LargeDeviationError::TiltCollision)
        ));
        assert!(matches!(
            CumulantGeneratingFunction::from_distribution(
                &Distribution::cauchy(zero(), one()).unwrap(),
                Symbol::new("t")
            ),
            Err(LargeDeviationError::UnsupportedDistribution("Cauchy"))
        ));
    }

    #[test]
    fn supplied_scaled_cgf_uses_cas_and_does_not_invent_boundary_values() {
        let t = Expr::symbol("t");
        let symbol = Symbol::new("t");
        let cgf =
            CumulantGeneratingFunction::from_expr(pow(t.clone(), 2), symbol.clone(), None, None)
                .unwrap();
        assert_eq!(
            gartner_ellis_rate(&cgf, &int(4))
                .unwrap()
                .default()
                .unwrap()
                .as_rational(),
            int(4).as_rational()
        );
        assert!(matches!(
            CumulantGeneratingFunction::from_expr(
                add([one(), pow(t.clone(), 2)]),
                symbol.clone(),
                None,
                None
            ),
            Err(LargeDeviationError::NotNormalized)
        ));
        let restricted =
            CumulantGeneratingFunction::from_expr(pow(t, 2), symbol, Some(int(-1)), Some(one()))
                .unwrap();
        assert!(matches!(
            restricted.at(&one()),
            Err(LargeDeviationError::OutsideTiltDomain)
        ));
        assert!(matches!(
            restricted.cramer_rate(&int(4)),
            Err(LargeDeviationError::NoInteriorSaddle)
        ));
    }

    #[test]
    fn supplied_exponential_cgf_uses_a_transcendental_saddle() {
        let t = Expr::symbol("t");
        let expression = sub(crate::expressions::exp(t), one());
        let cgf = CumulantGeneratingFunction::from_expr(expression, Symbol::new("t"), None, None)
            .unwrap();
        assert_close(&rate(&cgf, int(2)), 2.0 * 2.0_f64.ln() - 1.0);
    }

    #[test]
    fn markov_occupation_tilts_give_the_dominant_eigenvalue() {
        let tilt = Symbol::new("t");
        let ct = ctmc_occupation_cgf(tilt.clone(), [int(2), int(3)], [zero(), one()]).unwrap();
        assert!(is_zero(&ct.at(&zero()).unwrap()));
        assert_eq!(ct.at(&int(2)).unwrap().as_rational(), one().as_rational());
        let dt = dtmc_occupation_cgf(tilt.clone(), [one(), one()], [zero(), one()]).unwrap();
        assert_close(&dt.at(&log(int(4))).unwrap(), 2.0_f64.ln());
        assert!(ctmc_occupation_cgf(tilt.clone(), [zero(), one()], [zero(), one()]).is_err());
        assert!(dtmc_occupation_cgf(tilt, [int(2), one()], [zero(), one()]).is_err());
    }

    #[test]
    fn sanov_rate_validates_simplexes_and_respects_boundary_conventions() {
        assert_eq!(
            sanov_rate(&[one(), zero()], &[one(), zero()]).unwrap(),
            zero()
        );
        assert_eq!(
            sanov_rate(&[zero(), one()], &[one(), zero()]).unwrap(),
            infinity()
        );
        assert_eq!(
            sanov_rate(&[one(), zero()], &[rat(1, 2), rat(1, 2)]).unwrap(),
            log(int(2))
        );
        assert!(matches!(
            sanov_rate(&[], &[]),
            Err(LargeDeviationError::AlphabetSize)
        ));
        assert!(sanov_rate(&[one(), one()], &[one(), zero()]).is_err());
        let p = Expr::symbol("p");
        let q = Expr::symbol("q");
        let result = sanov_rate(&[one(), zero()], &[p, q]).unwrap();
        assert!(result.domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::Predicate { name, .. } if name.as_ref() == "algebra.equal")));
    }

    fn cgf(law: &Distribution) -> CumulantGeneratingFunction {
        CumulantGeneratingFunction::from_distribution(law, Symbol::new("t")).unwrap()
    }

    fn rate(cgf: &CumulantGeneratingFunction, x: Expr) -> Expr {
        let rate = cgf.cramer_rate(&x).unwrap();
        assert!(rate.branches().is_empty());
        rate.default().unwrap().clone()
    }

    fn assert_close(value: &Expr, expected: f64) {
        let approximation = evaluate_real(
            &value.without_conditions(),
            &BTreeMap::new(),
            BinaryPrecision::new(64).unwrap(),
        )
        .unwrap();
        let actual = approximation.to_rational().to_f64().unwrap();
        assert!(
            (actual - expected).abs() < 1e-12,
            "{value}: {actual} != {expected}"
        );
    }
}
