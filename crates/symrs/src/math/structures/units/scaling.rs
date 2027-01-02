//! Constant changes of variables for scalar expressions and differential residuals.

use std::collections::{BTreeMap, BTreeSet};

use symrs_core::{DomainCondition, Expr, ExprView, TryFold, check_cancelled};

use super::inference::{Calculus, Inference, Linear, is_transcendental};
use super::quantity::scale_power;
use super::{AnalysisError, Dimension, DimensionEnv};

/// The substitution `variable = scale * scaled`, for a symbol or a field head.
/// Scales are constant with respect to the transformed coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CharacteristicScale {
    pub variable: String,
    pub scaled: String,
    pub scale: Expr,
}

impl CharacteristicScale {
    pub fn new(variable: impl Into<String>, scaled: impl Into<String>, scale: Expr) -> Self {
        Self {
            variable: variable.into(),
            scaled: scaled.into(),
            scale,
        }
    }
}

/// Replace variables by characteristic scales times fresh dimensionless names
/// and divide by `residual_scale`. Supply an equation as its residual `lhs-rhs`.
/// Derivatives and integrals transform by the chain rule, including bounds.
/// Symbolic scales acquire nonzero restrictions.
pub fn nondimensionalize(
    expr: &Expr,
    env: &DimensionEnv,
    scales: &[CharacteristicScale],
    residual_scale: &Expr,
) -> Result<Expr, AnalysisError> {
    let mut system = transform(std::iter::once((expr, residual_scale)), env, scales)?;
    Ok(system.pop().expect("one residual"))
}

/// Jointly check and rescale a system of `(residual, residual_scale)` pairs.
/// Unknown dimensions are unified across all rows; no output is returned
/// unless every transformed expression is dimensionless.
pub fn nondimensionalize_system(
    residuals: &[(Expr, Expr)],
    env: &DimensionEnv,
    scales: &[CharacteristicScale],
) -> Result<Vec<Expr>, AnalysisError> {
    transform(
        residuals.iter().map(|(expr, scale)| (expr, scale)),
        env,
        scales,
    )
}

fn transform<'a>(
    rows: impl Iterator<Item = (&'a Expr, &'a Expr)>,
    env: &DimensionEnv,
    scales: &[CharacteristicScale],
) -> Result<Vec<Expr>, AnalysisError> {
    check_cancelled()?;
    let mut rescale = ChangeOfVariables::new(scales, env)?;
    let mut local = env.clone();
    for item in scales {
        local.insert(&item.scaled, Dimension::dimensionless());
    }
    let mut inference = Inference::new(&local);
    for item in scales {
        let variable = inference.try_fold(&Expr::symbol(&item.variable))?;
        let dimension = inference.try_fold(&item.scale)?;
        inference.unify(&item.scale, &variable, &dimension)?;
    }
    let mut output = Vec::new();
    for (expr, normalizer) in rows {
        check_cancelled()?;
        rescale.validate_names(expr, false)?;
        rescale.validate_names(normalizer, true)?;
        let original = inference.try_fold(expr)?;
        let expected = inference.try_fold(normalizer)?;
        if !expr.is_zero() {
            inference.unify(normalizer, &original, &expected)?;
        }
        let value = rescale.rewrite(expr)?;
        let inverse = scale_power(normalizer, &(-1).into())?;
        let result = match value.view() {
            ExprView::Add(terms) => Expr::add(
                terms
                    .iter()
                    .map(|term| Expr::mul([inverse.clone(), term.clone()])),
            )
            .with_conditions(value.domain_conditions().iter().cloned()),
            _ => Expr::mul([inverse, value]),
        };
        let actual = inference.try_fold(&result)?;
        inference.unify(&result, &Linear::default(), &actual)?;
        output.push(result);
    }
    Ok(output)
}

struct ChangeOfVariables<'a> {
    scales: BTreeMap<&'a str, &'a CharacteristicScale>,
    fresh: BTreeSet<&'a str>,
}

impl<'a> ChangeOfVariables<'a> {
    fn new(scales: &'a [CharacteristicScale], env: &DimensionEnv) -> Result<Self, AnalysisError> {
        let mut change = Self {
            scales: BTreeMap::new(),
            fresh: BTreeSet::new(),
        };
        for item in scales {
            check_cancelled()?;
            if item.scale.is_zero()
                || env.contains(&item.scaled)
                || is_transcendental(&item.scaled)
                || !change.fresh.insert(&item.scaled)
                || change.scales.insert(&item.variable, item).is_some()
            {
                return Err(AnalysisError::InvalidScale(item.variable.clone()));
            }
        }
        for item in scales {
            if change.fresh.contains(item.variable.as_str()) {
                return Err(AnalysisError::InvalidScale(item.variable.clone()));
            }
            change.validate_names(&item.scale, true)?;
        }
        Ok(change)
    }

    fn validate_names(&self, expr: &Expr, constant: bool) -> Result<(), AnalysisError> {
        for node in expr.subexprs() {
            check_cancelled()?;
            let name = match node.view() {
                ExprView::Symbol(symbol) => symbol.name(),
                ExprView::Function { function, .. } => function.name(),
                _ => continue,
            };
            if self.fresh.contains(name) || constant && self.scales.contains_key(name) {
                return Err(AnalysisError::InvalidScale(name.into()));
            }
        }
        Ok(())
    }

    fn rewrite(&mut self, expr: &Expr) -> Result<Expr, AnalysisError> {
        let value = self.try_fold(expr)?.product();
        // Guards propagate to the root, but are not arithmetic children of TryFold.
        let mut guards = Vec::new();
        for guard in expr.domain_conditions() {
            guards.push(match guard {
                DomainCondition::NonZero(x) => {
                    DomainCondition::NonZero(self.try_fold(x)?.product())
                }
                DomainCondition::Predicate { name, args } => {
                    let values = args
                        .iter()
                        .map(|x| self.try_fold(x).map(Scaled::product))
                        .collect::<Result<Vec<_>, _>>()?;
                    DomainCondition::predicate(name, values)
                }
            });
        }
        for item in self.scales.values() {
            if item.scale.as_rational().is_none() {
                guards.push(DomainCondition::NonZero(item.scale.clone()));
            }
        }
        Ok(value.with_conditions(guards))
    }
}

// Keeping the constant separate lets a derivative pull it outside the operator
// without distributing fractional powers or expanding nonlinear terms.
#[derive(Clone)]
struct Scaled {
    factor: Expr,
    body: Expr,
}

impl Scaled {
    fn plain(body: Expr) -> Self {
        Self {
            factor: Expr::integer(1),
            body,
        }
    }
    fn product(self) -> Expr {
        Expr::mul([self.factor, self.body])
    }
}

impl TryFold for ChangeOfVariables<'_> {
    type Output = Scaled;
    type Error = AnalysisError;

    fn fold(&mut self, node: &Expr, mut children: Vec<Scaled>) -> Result<Scaled, AnalysisError> {
        let body = match node.view() {
            ExprView::Rational(n) => Expr::from_normalized_rational(n.clone()),
            ExprView::Symbol(symbol) => {
                if let Some(item) = self.scales.get(symbol.name()) {
                    return Ok(Scaled {
                        factor: item.scale.clone(),
                        body: Expr::symbol(&item.scaled),
                    });
                }
                Expr::symbol(symbol.name())
            }
            ExprView::Add(_) => Expr::add(children.into_iter().map(Scaled::product)),
            ExprView::Mul(_) => {
                let (factors, bodies): (Vec<_>, Vec<_>) = children
                    .into_iter()
                    .map(|child| (child.factor, child.body))
                    .unzip();
                return Ok(Scaled {
                    factor: Expr::mul(factors),
                    body: Expr::mul(bodies),
                });
            }
            ExprView::Pow { exponent, .. } => {
                let child = children.swap_remove(0);
                return Ok(Scaled {
                    factor: scale_power(&child.factor, exponent)?,
                    body: Expr::pow(child.body, exponent.clone())?,
                });
            }
            ExprView::RationalPow { exponent, .. } => {
                Expr::pow_rational(children.swap_remove(0).product(), exponent.clone())?
            }
            ExprView::Function { function, args } => {
                let name = function.name();
                if matches!(name, "Derivative" | "Integral") {
                    return calculus(node, name, args, children);
                }
                if let Some(item) = self.scales.get(name) {
                    if args.iter().any(|arg| arg.as_symbol().is_none()) {
                        return Err(AnalysisError::InvalidOperator(node.clone()));
                    }
                    let body = Expr::apply(&item.scaled, children.into_iter().map(|x| x.body));
                    return Ok(Scaled {
                        factor: item.scale.clone(),
                        body,
                    });
                }
                Expr::apply(name, children.into_iter().map(Scaled::product))
            }
        };
        Ok(Scaled::plain(body))
    }
}

fn calculus(
    node: &Expr,
    name: &str,
    args: &[Expr],
    children: Vec<Scaled>,
) -> Result<Scaled, AnalysisError> {
    let op = Calculus::parse(node, name, args)?;
    if args[op.variable].as_symbol().is_none() {
        return Err(AnalysisError::InvalidOperator(node.clone()));
    }
    let coordinate = &children[op.variable].factor;
    let factor = Expr::mul([
        children[op.body].factor.clone(),
        op.chain_factor(coordinate)?,
    ]);
    let mut arguments: Vec<_> = children.iter().map(|x| x.body.clone()).collect();
    for index in op.bounds() {
        arguments[index] = Expr::mul([
            children[index].clone().product(),
            scale_power(coordinate, &(-1).into())?,
        ]);
    }
    Ok(Scaled {
        factor,
        body: Expr::apply(name, arguments),
    })
}

#[cfg(test)]
#[path = "scaling_tests.rs"]
mod tests;
