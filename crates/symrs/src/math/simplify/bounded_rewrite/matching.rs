//! Pattern compilation and guard-aware matching behind the public facade.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::expr::{DomainCondition, Expr, ExprView, Symbol};
use crate::pattern::{
    AttributeMap, ExprHead, HeadAttributes, MatchError as CoreMatchError,
    MatchLimits as CoreMatchLimits, Pattern as CorePattern, match_pattern,
};

use super::{
    ExprBindings, ExprMatchError, ExprMatchLimits, ExprMatchResult, ExprPattern, Meter,
    RewriteError, RewriteResource, measure_expression,
};

/// Matches an Expr pattern, returning None for an ordinary mismatch.
///
/// Add and Mul are matched as flattened commutative operand multisets. Each
/// pattern operand consumes exactly one subject operand, so this is not
/// sequence matching or associative operand grouping. Repeated symbol variables
/// must bind equal Expr values. Pattern guards are required conditions; extra
/// subject guards are permitted and are retained by rewriting.
///
/// # Errors
/// Returns an error when a configured node/work/depth bound is exhausted or a
/// pattern guard cannot be substituted.
pub fn match_expr(
    pattern: &ExprPattern,
    subject: &Expr,
    limits: ExprMatchLimits,
) -> Result<Option<ExprMatchResult>, ExprMatchError> {
    let mut meter = Meter::new(limits.max_nodes, limits.max_work, limits.max_depth);
    measure_expression(&pattern.expression, &mut meter).map_err(ExprMatchError::from)?;
    let compiled = compile_pattern(&pattern.expression, &pattern.variables, &mut meter, 1)
        .map_err(ExprMatchError::from)?;
    match_compiled(pattern, &compiled, subject, &mut meter)
}

pub(super) fn compile_pattern(
    expression: &Expr,
    variables: &BTreeSet<Symbol>,
    meter: &mut Meter,
    depth: usize,
) -> Result<CorePattern, RewriteError> {
    if depth > meter.max_depth {
        return Err(RewriteError::ResourceLimit {
            resource: RewriteResource::Depth,
            limit: meter.max_depth,
        });
    }
    meter.add_work(1)?;
    let node = match expression.view() {
        ExprView::Rational(_) => CorePattern::Literal(expression.clone()),
        ExprView::RationalPow { .. } => CorePattern::Literal(expression.clone()),
        ExprView::Symbol(symbol) if variables.contains(symbol) => CorePattern::Capture {
            name: symbol.name().to_owned(),
            pattern: Box::new(CorePattern::Blank { head: None }),
        },
        ExprView::Symbol(_) => CorePattern::Literal(expression.clone()),
        ExprView::Add(children) => CorePattern::Node {
            head: ExprHead::Add,
            args: compile_children(children, variables, meter, depth + 1)?,
        },
        ExprView::Mul(children) => CorePattern::Node {
            head: ExprHead::Mul,
            args: compile_children(children, variables, meter, depth + 1)?,
        },
        ExprView::Pow { base, exponent } => CorePattern::Node {
            head: ExprHead::Power,
            args: vec![
                compile_pattern(base, variables, meter, depth + 1)?,
                CorePattern::Literal(Expr::integer(exponent.clone())),
            ],
        },
        ExprView::Function { function, args } => CorePattern::Node {
            head: ExprHead::Function(function.name().to_owned()),
            args: compile_children(args, variables, meter, depth + 1)?,
        },
    };
    Ok(node)
}

fn compile_children(
    children: &[Expr],
    variables: &BTreeSet<Symbol>,
    meter: &mut Meter,
    depth: usize,
) -> Result<Vec<CorePattern>, RewriteError> {
    children
        .iter()
        .map(|child| compile_pattern(child, variables, meter, depth))
        .collect()
}

fn ac_attributes() -> AttributeMap {
    BTreeMap::from([
        (
            ExprHead::Add,
            HeadAttributes {
                associative: true,
                commutative: true,
                implicit_suffix: Vec::new(),
            },
        ),
        (
            ExprHead::Mul,
            HeadAttributes {
                associative: true,
                commutative: true,
                implicit_suffix: Vec::new(),
            },
        ),
    ])
}

pub(super) fn match_compiled(
    pattern: &ExprPattern,
    compiled: &CorePattern,
    subject: &Expr,
    meter: &mut Meter,
) -> Result<Option<ExprMatchResult>, ExprMatchError> {
    measure_expression(subject, meter).map_err(ExprMatchError::from)?;
    let core = match_pattern(
        compiled,
        subject,
        &ac_attributes(),
        CoreMatchLimits {
            max_states: meter.remaining_work(),
            max_depth: meter.max_depth,
        },
    )
    .map_err(map_core_match_error)?;
    meter.add_work(core.states).map_err(ExprMatchError::from)?;
    if !core.matched {
        return Ok(None);
    }

    let bindings = ExprBindings(
        core.bindings
            .into_iter()
            .map(|(name, value)| (Symbol::new(name), value))
            .collect(),
    );
    if !guards_match(pattern, subject, &bindings, meter)? {
        return Ok(None);
    }
    Ok(Some(ExprMatchResult {
        bindings,
        work: meter.work,
        nodes: meter.nodes,
    }))
}

fn map_core_match_error(error: CoreMatchError) -> ExprMatchError {
    match error {
        CoreMatchError::UnsupportedPattern(name) => ExprMatchError::UnsupportedPattern(name),
        CoreMatchError::ResourceLimit { resource, limit } => ExprMatchError::ResourceLimit {
            resource: match resource {
                "depth" => RewriteResource::Depth,
                _ => RewriteResource::Work,
            },
            limit,
        },
    }
}

fn guards_match(
    pattern: &ExprPattern,
    subject: &Expr,
    bindings: &ExprBindings,
    meter: &mut Meter,
) -> Result<bool, ExprMatchError> {
    let replacements = substitution_map(&pattern.expression, &pattern.variables, bindings);
    for required in pattern.expression.domain_conditions() {
        meter.add_work(1).map_err(ExprMatchError::from)?;
        let instantiated = instantiate_condition(required, &replacements)?;
        if !condition_is_present(subject.domain_conditions(), &instantiated) {
            return Ok(false);
        }
        match &instantiated {
            DomainCondition::NonZero(value) => {
                measure_expression(value, meter).map_err(ExprMatchError::from)?;
            }
            DomainCondition::Predicate { args, .. } => {
                for argument in args.iter() {
                    measure_expression(argument, meter).map_err(ExprMatchError::from)?;
                }
            }
        }
    }
    Ok(true)
}

fn condition_is_present(conditions: &[DomainCondition], expected: &DomainCondition) -> bool {
    conditions.iter().any(|condition| condition == expected)
}

fn instantiate_condition(
    condition: &DomainCondition,
    replacements: &HashMap<Expr, Expr>,
) -> Result<DomainCondition, ExprMatchError> {
    match condition {
        DomainCondition::NonZero(value) => Ok(DomainCondition::NonZero(crate::substitute(
            value,
            replacements,
        )?)),
        DomainCondition::Predicate { name, args } => Ok(DomainCondition::predicate(
            name.as_ref(),
            args.iter()
                .map(|argument| crate::substitute(argument, replacements))
                .collect::<Result<Vec<_>, _>>()?,
        )),
    }
}

pub(super) fn substitution_map(
    template: &Expr,
    variables: &BTreeSet<Symbol>,
    bindings: &ExprBindings,
) -> HashMap<Expr, Expr> {
    let mut replacements = HashMap::new();
    template.visit_unique(|node| {
        if let Some(symbol) = node.as_symbol()
            && variables.contains(symbol)
            && let Some(value) = bindings.get(symbol)
        {
            replacements.insert(node.clone(), value.clone());
        }
    });
    replacements
}
