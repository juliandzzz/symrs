//! Guarded elimination of dependent generators before differential-field lowering.
//! Relations are sufficient, not necessary: a missed dependence never certifies
//! regularity. That check remains with the differential tower.

mod constants;
mod relations;

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::{One, Signed};
use symrs_core::{TryFold, check_cancelled};

use crate::math::primitives::domain_predicates::LOG_RANGE;
use crate::math::simplify::{BridgeError, BridgeOptions, together_expr};
use crate::math::{
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, TrigIdentityError,
    TrigIdentityGoal, trig_identity,
};
use crate::{DomainCondition, Expr, ExprError, ExprView, Symbol, cos, sin, tan};

/// Remove certified dependencies among real logarithms, exponentials and circular
/// functions. Returned conditions are part of the identity, even for a zero value.
/// In particular, logarithmic divisor relations require positive *original*
/// arguments, not positive irreducible factors. No branch is chosen for opaque heads.
pub fn normalize(expression: &Expr, variable: &Symbol) -> Result<Expr, ExprError> {
    check_cancelled().map_err(ExprError::Cancelled)?;
    if expression.is_unguarded_polynomial() {
        return Ok(expression.clone());
    }
    // Guard operands are requirements, not additional generators of the value field.
    let value = expression.without_conditions();
    let Some(generators) = Generators::collect(&value)? else {
        return Ok(expression.clone());
    };
    let circle = generators.has_circle_relation();
    let mut projection = generators.replacements(variable)?;
    let mut normalized = projection.try_fold(&value).map_err(|error| error.0)?;
    normalized = crate::simplification::combine_fractional_powers(&normalized, None);
    if circle {
        match trig_identity(&normalized, TrigIdentityGoal::PythagoreanReduction) {
            Ok(reduced) => normalized = reduced.expression,
            Err(TrigIdentityError::Expression(error)) => return Err(error),
            Err(_) => {}
        }
    }
    if normalized == value {
        return Ok(expression.clone());
    }
    Ok(projection.guarded(normalized, expression))
}

// f dx = (f / Du) du. The quotient is formal: a cancelled Jacobian
// does not introduce a hole. Both callers verify the pulled-back primitive
// on the original domain. Substitute before expansion to keep powers of u
// intact, and again if cancelling the Jacobian exposes u (e.g. x³/x).
pub(super) fn project_differential(
    scaled: &Expr,
    variable: &Symbol,
    coordinate: &Expr,
    symbol: &Symbol,
) -> Result<Option<Expr>, BridgeError> {
    let replacements = HashMap::from([(coordinate.without_conditions(), Expr::from(symbol))]);
    let mut value = crate::substitute(&scaled.without_conditions(), &replacements)?;
    if value.contains_symbol(variable) {
        value = together_expr(
            &value,
            BridgeOptions {
                preserve_conditions: false,
                ..BridgeOptions::default()
            },
        )?;
        value = crate::substitute(&value, &replacements)?;
    }
    Ok((!value.contains_symbol(variable)).then_some(value))
}

#[derive(Default)]
struct Generators {
    logs: BTreeSet<Expr>,
    exps: BTreeSet<Expr>,
    sines: BTreeSet<Expr>,
    cosines: BTreeSet<Expr>,
    tangents: BTreeSet<Expr>,
    guards: Vec<DomainCondition>,
    squares: bool,
}

impl Generators {
    fn has_circle_relation(&self) -> bool {
        self.squares && !self.sines.is_disjoint(&self.cosines)
    }

    fn collect(value: &Expr) -> Result<Option<Self>, ExprError> {
        let mut set = Self::default();
        for node in value.subexprs() {
            check_cancelled().map_err(ExprError::Cancelled)?;
            match node.view() {
                ExprView::Function {
                    function,
                    args: [arg],
                } => match function.name() {
                    "log" => {
                        if arg.as_rational().is_some_and(|q| !q.is_positive()) {
                            return Ok(None);
                        }
                        if arg.as_rational().is_none() {
                            set.guards.push(DomainCondition::predicate(
                                REAL_POSITIVE_DOMAIN_PREDICATE,
                                [arg.clone()],
                            ));
                        }
                        set.logs.insert(arg.clone());
                    }
                    "exp" => {
                        set.exps.insert(arg.clone());
                    }
                    "sin" => {
                        set.sines.insert(arg.clone());
                    }
                    "cos" => {
                        set.cosines.insert(arg.clone());
                    }
                    "tan" => {
                        set.guards.push(DomainCondition::NonZero(cos(arg)));
                        set.tangents.insert(arg.clone());
                    }
                    "sqrt" => {
                        if arg.as_rational().is_some_and(Signed::is_negative) {
                            return Ok(None);
                        }
                        if arg.as_rational().is_none() {
                            set.guards.push(DomainCondition::predicate(
                                RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                                [arg.clone()],
                            ));
                        }
                    }
                    _ => return Ok(None),
                },
                ExprView::Function { .. } => return Ok(None),
                ExprView::Pow { exponent, .. } => set.squares |= *exponent == 2.into(),
                _ => {}
            }
        }
        Ok(Some(set))
    }

    fn replacements(self, variable: &Symbol) -> Result<Projection, ExprError> {
        let mut rules = HashMap::new();
        for arg in self.tangents.intersection(&self.sines) {
            if self.cosines.contains(arg) {
                rules.insert(tan(arg), Expr::mul([sin(arg), Expr::pow(cos(arg), -1)?]));
            }
        }
        relations::logarithms(&self.logs, variable, &mut rules)?;
        relations::exponentials(&self.exps, &mut rules)?;
        Ok(Projection {
            rules,
            guards: self.guards,
        })
    }
}

struct Projection {
    rules: HashMap<Expr, Expr>,
    guards: Vec<DomainCondition>,
}

struct ProjectionError(ExprError);

impl From<symrs_core::Cancelled> for ProjectionError {
    fn from(reason: symrs_core::Cancelled) -> Self {
        Self(ExprError::Cancelled(reason))
    }
}

impl TryFold for Projection {
    type Output = Expr;
    type Error = ProjectionError;

    fn fold(&mut self, node: &Expr, children: Vec<Expr>) -> Result<Expr, ProjectionError> {
        let value = self.project(node, children).map_err(ProjectionError)?;
        // A reconstructed inverse carries a fresh pole guard. Keep all guards
        // outside the algebraic keys so opposite terms have identical factors.
        self.guards
            .extend(value.domain_conditions().iter().cloned());
        Ok(value.without_conditions())
    }
}

impl Projection {
    fn guarded(self, value: Expr, source: &Expr) -> Expr {
        let original = source.subexprs().flat_map(Expr::domain_conditions).cloned();
        value.with_conditions(original.chain(self.guards))
    }

    fn project(&self, node: &Expr, children: Vec<Expr>) -> Result<Expr, ExprError> {
        if let Some(replacement) = self.rules.get(node) {
            return Ok(replacement.clone());
        }
        match node.view() {
            ExprView::Add(terms) if children == terms => constants::reduce(node.clone()),
            ExprView::Add(_) => constants::reduce(Expr::add(children)),
            ExprView::Function {
                function,
                args: [_],
            } => {
                let arg = &children[0];
                match function.name() {
                    "exp" if arg.is_zero() => Ok(Expr::integer(1)),
                    "log" if arg.as_rational().is_some_and(One::is_one) => Ok(Expr::integer(0)),
                    "exp" if let Some(base) = argument(arg, "log") => Ok(base.clone()),
                    "log" if let Some(power) = argument(arg, "exp") => Ok(power
                        .with_domain_condition(DomainCondition::predicate(
                            LOG_RANGE,
                            [power.clone()],
                        ))),
                    _ if children == node.children() => Ok(node.clone()),
                    _ => Ok(Expr::apply(function, children)),
                }
            }
            _ if children == node.children() => Ok(node.clone()),
            ExprView::Mul(_) => match children.as_slice() {
                [scalar, sum] if let Some(q) = scalar.as_rational() => Ok(scale(sum, q)),
                _ => Ok(Expr::mul(children)),
            },
            ExprView::Pow { exponent, .. } => Expr::pow(children[0].clone(), exponent.clone()),
            ExprView::RationalPow { exponent, .. } => {
                Expr::pow_rational(children[0].clone(), exponent.clone())
            }
            _ => Ok(node.clone()),
        }
    }
}

fn argument<'a>(value: &'a Expr, name: &str) -> Option<&'a Expr> {
    match value.view() {
        ExprView::Function {
            function,
            args: [arg],
        } if function.name() == name => Some(arg),
        _ => None,
    }
}

fn scale(value: &Expr, coefficient: &BigRational) -> Expr {
    let scalar = Expr::from_normalized_rational(coefficient.clone());
    match value.view() {
        ExprView::Add(terms) => Expr::add(terms.iter().map(|term| &scalar * term))
            .with_conditions(value.domain_conditions().iter().cloned()),
        _ => scalar * value,
    }
}

#[cfg(test)]
mod tests;
