//! Per-context function capabilities. Built-ins are immutable and shared across threads.

mod annihilator;
mod builtin;

use std::collections::HashMap;
use std::ops::RangeInclusive;
use std::sync::{Arc, LazyLock};

use symrs_algebra::ball::{self, ComplexBall};
use thiserror::Error;

use crate::math::calculus::canonicalize_active_function_name;
use crate::math::multivariate_ore::{self, OreAlgebra, OrePolynomial};
use crate::math::{DifferentialOreOperator, DifferentiationError, OreError};
use crate::{Cancelled, DomainCondition, Expr, ExprError, ExprView, check_cancelled};

/// The action is part of the type: a shift recurrence is not a D-finite certificate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OreOperator {
    Differential(DifferentialOreOperator),
    Shift {
        algebra: OreAlgebra,
        operator: OrePolynomial,
    },
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FunctionError {
    #[error("function already registered: {0}")]
    Duplicate(String),
    #[error("invalid function signature: {0}")]
    InvalidSignature(String),
    #[error("{head} expects {expected:?} arguments, received {actual}")]
    Arity {
        head: String,
        expected: RangeInclusive<usize>,
        actual: usize,
    },
    #[error("argument index {index} out of range for arity {arity}")]
    ArgumentIndex { index: usize, arity: usize },
    #[error("{0}")]
    InvalidArgument(&'static str),
    #[error("operator order or coefficient storage exceeds addressable size")]
    SizeOverflow,
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Ore(#[from] OreError),
    #[error(transparent)]
    Shift(#[from] multivariate_ore::Error),
    #[error(transparent)]
    Ball(#[from] ball::Error),
    #[error(transparent)]
    Hypergeometric(#[from] super::special::bessel_hypergeometric::HypergeometricError),
    #[error(transparent)]
    Elliptic(#[from] super::special::elliptic::SpecialEllipticError),
    #[error(transparent)]
    Polylog(#[from] super::special::polylog::PolylogError),
}

pub type Result<T> = std::result::Result<T, FunctionError>;

/// An open extension point. The registry checks arity and derivative indices,
/// and carries the source conditions and branch guards into symbolic results.
/// `Ok(None)` means no rule, not zero or a failed evaluation.
pub trait CustomFunctionSpec: Send + Sync {
    fn head(&self) -> &str;
    fn arity(&self) -> RangeInclusive<usize>;

    fn branch_guards(&self, _args: &[Expr]) -> Result<Vec<DomainCondition>> {
        Ok(Vec::new())
    }

    /// Partial with respect to the zero-based slot, holding all other slots fixed.
    fn partial_derivative(&self, _args: &[Expr], _index: usize) -> Result<Option<Expr>> {
        Ok(None)
    }

    /// The ball evaluator must certify its own complex domain, independently of real guards.
    fn evaluate(&self, _args: &[ComplexBall]) -> Result<Option<ComplexBall>> {
        Ok(None)
    }

    /// Polynomial identity in the final argument; parameters stay fixed.
    fn annihilator(&self, _args: &[Expr]) -> Result<Option<OreOperator>> {
        Ok(None)
    }

    /// Leading equivalent as the final argument tends to zero from the right.
    fn leading_term(&self, _args: &[Expr]) -> Result<Option<Expr>> {
        Ok(None)
    }
}

/// Clone the built-ins to add private functions without mutating global state.
#[derive(Clone, Default)]
pub struct FunctionRegistry {
    functions: HashMap<String, Arc<dyn CustomFunctionSpec>>,
}

impl FunctionRegistry {
    pub fn builtins() -> &'static Self {
        static BUILTINS: LazyLock<FunctionRegistry> = LazyLock::new(|| {
            let mut registry = FunctionRegistry::default();
            for spec in builtin::specs() {
                registry
                    .register(spec)
                    .expect("distinct built-in signatures");
            }
            registry
        });
        &BUILTINS
    }

    pub fn register(&mut self, spec: impl CustomFunctionSpec + 'static) -> Result<()> {
        let head = spec.head();
        if head.is_empty() || spec.arity().is_empty() {
            return Err(FunctionError::InvalidSignature(head.to_owned()));
        }
        let key = canonicalize_active_function_name(head);
        if self.functions.contains_key(key) {
            return Err(FunctionError::Duplicate(head.to_owned()));
        }
        self.functions.insert(key.to_owned(), Arc::new(spec));
        Ok(())
    }

    /// Resolve a raw application and attach its real-branch requirements without evaluating it.
    pub fn with_guards(&self, call: &Expr) -> Result<Option<Expr>> {
        self.symbolic(call, |_, _| Ok(Some(call.clone())))
    }

    pub fn partial_derivative(&self, call: &Expr, index: usize) -> Result<Option<Expr>> {
        self.symbolic(call, |spec, args| {
            if index >= args.len() {
                return Err(FunctionError::ArgumentIndex {
                    index,
                    arity: args.len(),
                });
            }
            spec.partial_derivative(args, index)
        })
    }

    pub fn leading_term(&self, call: &Expr) -> Result<Option<Expr>> {
        self.symbolic(call, |spec, args| spec.leading_term(args))
    }

    pub fn evaluate(&self, head: &str, args: &[ComplexBall]) -> Result<Option<ComplexBall>> {
        let Some(spec) = self.resolve(head, args.len())? else {
            return Ok(None);
        };
        spec.evaluate(args)
    }

    /// Returns an identity on the source domain, not a proof of branch membership.
    /// A differential operator can be passed directly to `HolonomicFunction::new`
    /// with the initial Taylor coefficients of the intended solution.
    pub fn annihilator(&self, call: &Expr) -> Result<Option<OreOperator>> {
        let ExprView::Function { function, args } = call.view() else {
            return Ok(None);
        };
        let Some(spec) = self.resolve(function.name(), args.len())? else {
            return Ok(None);
        };
        spec.annihilator(args)
    }

    fn symbolic(
        &self,
        call: &Expr,
        rule: impl FnOnce(&dyn CustomFunctionSpec, &[Expr]) -> Result<Option<Expr>>,
    ) -> Result<Option<Expr>> {
        let ExprView::Function { function, args } = call.view() else {
            return Ok(None);
        };
        let Some(spec) = self.resolve(function.name(), args.len())? else {
            return Ok(None);
        };
        let guards = spec.branch_guards(args)?;
        Ok(rule(spec, args)?.map(|value| {
            value.with_conditions(call.domain_conditions().iter().cloned().chain(guards))
        }))
    }

    fn resolve(&self, head: &str, count: usize) -> Result<Option<&dyn CustomFunctionSpec>> {
        check_cancelled()?;
        let Some(spec) = self.functions.get(canonicalize_active_function_name(head)) else {
            return Ok(None);
        };
        let expected = spec.arity();
        if !expected.contains(&count) {
            return Err(FunctionError::Arity {
                head: head.to_owned(),
                expected,
                actual: count,
            });
        }
        Ok(Some(spec.as_ref()))
    }
}

type Parameters<'a, T> = (&'a [T], &'a [T], &'a T);

fn hypergeometric_parameters<'a>(
    head: &str,
    args: &'a [Expr],
) -> Result<Option<Parameters<'a, Expr>>> {
    let layout = hypergeometric_layout(head, args, |x| x.as_rational().and_then(exact_count))?;
    if let Some((upper, lower, x)) = layout {
        super::special::bessel_hypergeometric::validate_hypergeometric(upper, lower, x)?;
    }
    Ok(layout)
}

fn exact_count(x: &num_rational::BigRational) -> Option<usize> {
    use num_traits::ToPrimitive;
    x.is_integer().then(|| x.numer().to_usize()).flatten()
}

fn hypergeometric_layout<'a, T>(
    head: &str,
    args: &'a [T],
    count: impl Fn(&T) -> Option<usize>,
) -> Result<Option<Parameters<'a, T>>> {
    let Some((x, params)) = args.split_last() else {
        return Ok(None);
    };
    let (upper, lower) = match (head, params) {
        ("Hypergeometric0F1", _) => params.split_at(0),
        ("Hypergeometric1F1", _) => params.split_at(1),
        ("Hypergeometric2F1", _) => params.split_at(2),
        ("HypergeometricPFQ", [p, q, values @ ..]) => {
            let invalid =
                FunctionError::InvalidArgument("pFq requires exact counts p, q and p+q parameters");
            let (Some(p), Some(q)) = (count(p), count(q)) else {
                return Err(invalid);
            };
            if p.checked_add(q) != Some(values.len()) {
                return Err(invalid);
            }
            values.split_at(p)
        }
        _ => return Ok(None),
    };
    Ok(Some((upper, lower, x)))
}

#[cfg(test)]
mod tests;
