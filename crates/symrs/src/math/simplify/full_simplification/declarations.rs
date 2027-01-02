//! Symbol declarations attached to expressions and scoped three-valued reasoning.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::Zero;
use thiserror::Error;

use crate::math::numeric::eval::{
    NumericEvaluationError, binary64_work_precision, evaluate_real_binary64,
};
use crate::math::simplify::simplify_expression;
use crate::math::{
    AssumptionError, HighPrecisionError, PredicateDecision, RealAlgebraicError,
    SYMBOL_ASSUMPTION_DOMAIN_PREDICATE as DECLARATION, SymbolAssumptionKind,
    decode_symbol_assumption_code,
};
use crate::rewrite::rewrite_bottom_up;
use crate::{
    Assumptions, Cancelled, DomainCondition, Expr, ExprError, ExprView, Predicate, RealAlgebraic,
    RewriteRule, Symbol, check_cancelled, free_symbols,
};

/// Explicit flags keyed by symbol name, before logical deduction.
pub type SymbolDeclarations = BTreeMap<String, BTreeMap<String, bool>>;
type Result<T> = std::result::Result<T, DeclarationError>;

/// Invalid declarations or failures while applying them to a calculation.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
#[non_exhaustive]
pub enum DeclarationError {
    #[error("unary predicate needs one operand")]
    UnaryArity,
    #[error("equality predicates need two operands")]
    EqualityArity,
    #[error("expected a sign predicate, got {0:?}")]
    ExpectedSign(String),
    #[error("contradictory {0} assumption")]
    Contradiction(String),
    #[error("unknown predicate {0:?}")]
    UnknownPredicate(String),
    #[error("conflicting {flag} assumptions for symbol {symbol}")]
    Conflict { flag: &'static str, symbol: String },
    #[error("inconsistent real assumptions for {0}")]
    InconsistentReal(String),
    #[error("source domain condition is false: {0}")]
    FalseCondition(String),
    #[error(transparent)]
    Assumption(#[from] AssumptionError),
    #[error(transparent)]
    Expr(#[from] ExprError),
    #[error(transparent)]
    HighPrecision(#[from] HighPrecisionError),
    #[error(transparent)]
    NumericEvaluation(#[from] NumericEvaluationError),
    #[error(transparent)]
    RealAlgebraic(#[from] RealAlgebraicError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

/// Builds a symbol with validated, portable declaration guards.
pub fn declared_symbol(
    name: &str,
    flags: impl IntoIterator<Item = (SymbolAssumptionKind, bool)>,
) -> Result<Expr> {
    let symbol = Expr::symbol(name);
    let mut declarations = Vec::new();
    for (kind, truth) in flags {
        check_cancelled()?;
        declarations.push(DomainCondition::predicate(
            DECLARATION,
            [symbol.clone(), Expr::integer(kind.encode(truth))],
        ));
    }
    let symbol = symbol.with_conditions(declarations);
    Environment::new(None, [&symbol])?;
    Ok(symbol)
}

/// Assert a relation only after checking it against both operands’ declarations.
pub fn assume(
    assumptions: &mut Assumptions,
    predicate: &str,
    left: &Expr,
    right: Option<&Expr>,
) -> Result<()> {
    let mut scoped = Environment::new(Some(assumptions), std::iter::once(left).chain(right))?;
    let left = strip_symbol_declarations(left);
    let fact = if let Some(right) = right {
        relation(predicate, left, strip_symbol_declarations(right))?
    } else {
        let fact = unary_predicate(predicate, left.clone())
            .ok_or_else(|| DeclarationError::ExpectedSign(predicate.to_owned()))?;
        if scoped.decide_unary(predicate, &left)? == PredicateDecision::False {
            return Err(DeclarationError::Contradiction(predicate.to_owned()));
        }
        fact
    };
    scoped.inner.assume(fact.clone(), true)?;
    assumptions.assume(fact, true)?;
    Ok(())
}

/// Decide a unary property or binary relation without persisting operand declarations.
pub fn decide(
    assumptions: &Assumptions,
    predicate: &str,
    left: &Expr,
    right: Option<&Expr>,
) -> Result<Option<bool>> {
    let environment = Environment::new(Some(assumptions), std::iter::once(left).chain(right))?;
    let left = strip_symbol_declarations(left);
    let decision = match right {
        Some(right) => environment.inner.decide(&relation(
            predicate,
            left,
            strip_symbol_declarations(right),
        )?),
        None if matches!(predicate, "equal" | "not_equal") => {
            return Err(DeclarationError::EqualityArity);
        }
        None => environment.decide_unary(predicate, &left)?,
    };
    Ok(decision_value(decision))
}

/// Decide a property from the declarations on the expression alone.
pub fn decide_property(expression: &Expr, name: &str) -> Result<Option<bool>> {
    let environment = Environment::new(None, [expression])?;
    Ok(decision_value(environment.decide_unary(
        name,
        &strip_symbol_declarations(expression),
    )?))
}

fn decision_value(decision: PredicateDecision) -> Option<bool> {
    match decision {
        PredicateDecision::True => Some(true),
        PredicateDecision::False => Some(false),
        PredicateDecision::Unknown => None,
    }
}

fn relation(name: &str, left: Expr, right: Expr) -> Result<Predicate> {
    match name {
        "equal" => Ok(Predicate::equal(left, right)),
        "not_equal" => Ok(Predicate::not_equal(left, right)),
        _ => Err(DeclarationError::UnaryArity),
    }
}

/// Derive a reusable integrality proof from declarations on the source.
pub fn integer_proof(source: &Expr) -> Result<impl Fn(&Expr) -> bool> {
    let environment = Environment::new(None, [source])?;
    Ok(move |value: &Expr| environment.provably_integral(value))
}

/// Merge explicit flags, rejecting contradictory declarations for a symbol.
pub fn symbol_declarations<'a>(
    expressions: impl IntoIterator<Item = &'a [DomainCondition]>,
) -> Result<SymbolDeclarations> {
    let mut declarations = SymbolDeclarations::new();
    for conditions in expressions {
        check_cancelled()?;
        for condition in conditions {
            check_cancelled()?;
            let Some((value, flag, truth)) = declaration_parts(condition) else {
                continue;
            };
            // Core substitution can replace a declared symbol with a nonsymbol.
            let Some(symbol) = value.as_symbol() else {
                continue;
            };
            let flags = declarations.entry(symbol.name().to_owned()).or_default();
            if flags
                .insert(flag.to_owned(), truth)
                .is_some_and(|known| known != truth)
            {
                return Err(DeclarationError::Conflict {
                    flag,
                    symbol: symbol.name().to_owned(),
                });
            }
        }
    }
    Ok(declarations)
}

fn is_declaration(condition: &DomainCondition) -> bool {
    matches!(condition, DomainCondition::Predicate { name, .. } if name.as_ref() == DECLARATION)
}

fn declaration_parts(condition: &DomainCondition) -> Option<(&Expr, &'static str, bool)> {
    let DomainCondition::Predicate { name, args } = condition else {
        return None;
    };
    let [value, flag] = args.as_ref() else {
        return None;
    };
    if name.as_ref() != DECLARATION {
        return None;
    }
    let code = usize::try_from(flag.as_rational()?.to_integer()).ok()?;
    let (kind, truth) = decode_symbol_assumption_code(code)?;
    Some((value, kind.as_str(), truth))
}

/// Formats a single domain condition for display, decoding symbol assumption tags.
pub fn format_condition(condition: &DomainCondition) -> String {
    if let Some((target, flag, truth)) = declaration_parts(condition) {
        let target = target.without_conditions();
        return if truth {
            format!("{flag}({target})")
        } else {
            format!("not {flag}({target})")
        };
    }
    let (name, args) = match condition {
        DomainCondition::NonZero(value) => ("nonzero", std::slice::from_ref(value)),
        DomainCondition::Predicate { name, args } => (name.as_ref(), args.as_ref()),
    };
    let args = args
        .iter()
        .map(|arg| arg.without_conditions().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("{name}({args})")
}

/// Formats an expression with deduplicated, human-readable domain conditions.
pub fn format_expr_with_conditions(expr: &Expr) -> String {
    let value = expr.without_conditions().to_string();
    let conditions = expr.domain_conditions();
    if conditions.is_empty() {
        return value;
    }
    let mut rendered = Vec::with_capacity(conditions.len());
    for condition in conditions {
        let text = format_condition(condition);
        if !rendered.contains(&text) {
            rendered.push(text);
        }
    }
    format!("{value} where {}", rendered.join(" and "))
}

/// Removes every symbol declaration recursively, retaining all other guards.
///
/// Kernel polynomial utilities reject a domain condition that mentions the
/// selected variable, including the caller-visible declaration metadata. Use
/// [`strip_symbol_declarations_for`] when only the coefficient variable's
/// metadata must disappear and other symbols must keep theirs.
pub fn strip_symbol_declarations(expression: &Expr) -> Expr {
    strip_declarations(expression, None)
}

/// Removes declarations for `symbol` only, retaining every other guard.
pub fn strip_symbol_declarations_for(expression: &Expr, symbol: &Symbol) -> Expr {
    strip_declarations(expression, Some(symbol))
}

fn strip_declarations(expression: &Expr, symbol: Option<&Symbol>) -> Expr {
    strip_declarations_inner(expression, symbol, &mut HashMap::new())
}

fn strip_declarations_inner<'a>(
    expression: &'a Expr,
    symbol: Option<&Symbol>,
    stripped: &mut HashMap<&'a Expr, Expr>,
) -> Expr {
    if let Some(result) = stripped.get(expression) {
        return result.clone();
    }
    let mut strip = |node: &'a Expr| strip_declarations_inner(node, symbol, stripped);
    let rebuilt = match expression.view() {
        ExprView::Rational(value) => Expr::from_normalized_rational(value.clone()),
        ExprView::Symbol(symbol) => Expr::symbol(symbol.name()),
        ExprView::Add(terms) => Expr::add(terms.iter().map(&mut strip)),
        ExprView::Mul(factors) => Expr::mul(factors.iter().map(&mut strip)),
        ExprView::Pow { base, exponent } => Expr::pow(strip(base), exponent.clone())
            .expect("stripping declaration guards preserves a defined power"),
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(strip(base), exponent.clone())
                .expect("stripping declaration guards preserves a defined real power")
        }
        ExprView::Function { function, args } => {
            Expr::apply(function.name(), args.iter().map(&mut strip))
        }
    };
    let result = rebuilt.with_conditions(
        expression
            .domain_conditions()
            .iter()
            .filter(|condition| !is_declaration_of(condition, symbol))
            .map(|condition| match condition {
                DomainCondition::NonZero(argument) => DomainCondition::NonZero(strip(argument)),
                DomainCondition::Predicate { name, args } => {
                    DomainCondition::predicate(name.clone(), args.iter().map(&mut strip))
                }
            }),
    );
    stripped.insert(expression, result.clone());
    result
}

fn is_declaration_of(condition: &DomainCondition, symbol: Option<&Symbol>) -> bool {
    if !is_declaration(condition) {
        return false;
    }
    let Some(symbol) = symbol else {
        return true;
    };
    matches!(condition, DomainCondition::Predicate { args, .. }
        if args
            .first()
            .and_then(Expr::as_symbol)
            .is_some_and(|declared| declared.name() == symbol.name()))
}

fn unary_predicate(name: &str, expr: Expr) -> Option<Predicate> {
    match name {
        "integer" => Some(Predicate::Integer(expr)),
        "real" => Some(Predicate::Real(expr)),
        "positive" => Some(Predicate::positive(expr)),
        "negative" => Some(Predicate::negative(expr)),
        "nonnegative" => Some(Predicate::nonnegative(expr)),
        "nonpositive" => Some(Predicate::nonpositive(expr)),
        "nonzero" => Some(Predicate::not_equal(expr, Expr::integer(0))),
        _ => None,
    }
}

fn declared_real(flags: &BTreeMap<String, bool>) -> Option<bool> {
    let implied = flags.iter().any(|(name, &truth)| name != "real" && truth);
    if implied {
        Some(true)
    } else {
        flags.get("real").copied()
    }
}

fn provably_real_symbol(value: &Expr, assumptions: &Assumptions) -> bool {
    assumptions.decide(&Predicate::Real(value.clone())) == PredicateDecision::True
}

fn assume_declared_facts(
    facts: &mut Assumptions,
    value: &Expr,
    flags: &BTreeMap<String, bool>,
) -> Result<()> {
    for (name, &truth) in flags {
        if let Some(predicate) = unary_predicate(name, value.clone()) {
            facts.assume(predicate, truth)?;
        }
    }
    Ok(())
}

/// Local facts combined with declarations from a set of input expressions.
#[derive(Clone, Debug)]
pub struct Environment {
    inner: Assumptions,
    declarations: SymbolDeclarations,
}

impl Environment {
    /// Merge caller facts with the declared types and signs of all inputs.
    pub fn new<'a>(
        supplied: Option<&Assumptions>,
        expressions: impl IntoIterator<Item = &'a Expr>,
    ) -> Result<Self> {
        let declarations =
            symbol_declarations(expressions.into_iter().map(Expr::domain_conditions))?;
        let mut inner = supplied.cloned().unwrap_or_default();
        // Establish declared real symbols first. Their signs can prove other symbols
        // real through equalities in the supplied facts.
        for (symbol, flags) in &declarations {
            check_cancelled()?;
            if declared_real(flags) == Some(true) {
                assume_declared_facts(&mut inner, &Expr::symbol(symbol), flags)?;
            }
        }
        for (symbol, flags) in &declarations {
            check_cancelled()?;
            let value = Expr::symbol(symbol);
            let declared = declared_real(flags) == Some(true);
            if !declared && !provably_real_symbol(&value, &inner) {
                continue;
            }
            if flags.get("real") == Some(&false) {
                return Err(DeclarationError::InconsistentReal(symbol.clone()));
            }
            if !declared {
                assume_declared_facts(&mut inner, &value, flags)?;
            }
        }
        Ok(Self {
            inner,
            declarations,
        })
    }

    /// Borrow the sign and equality facts established in this scope.
    #[must_use]
    pub fn facts(&self) -> &Assumptions {
        &self.inner
    }

    /// Decide a unary property of a value stripped of declaration guards.
    pub fn decide_unary(&self, name: &str, value: &Expr) -> Result<PredicateDecision> {
        use PredicateDecision::{False, True, Unknown};
        check_cancelled()?;
        if SymbolAssumptionKind::parse(name).is_none() {
            return Err(DeclarationError::UnknownPredicate(name.to_owned()));
        }
        if let Some(flags) = value
            .as_symbol()
            .and_then(|symbol| self.declarations.get(symbol.name()))
        {
            if let Some(&truth) = flags.get(name) {
                return Ok(if truth { True } else { False });
            }
            if declared_real(flags) == Some(false) {
                return Ok(False);
            }
        }
        Ok(match name {
            "real" => self.inner.decide(&Predicate::Real(value.clone())),
            "integer" => self.inner.decide(&Predicate::Integer(value.clone())),
            _ if !self.is_real(value) && self.has_nonreal_symbol(value) => Unknown,
            _ => self
                .inner
                .decide(&unary_predicate(name, value.clone()).expect("known sign predicate")),
        })
    }

    fn provably_integral(&self, value: &Expr) -> bool {
        self.inner
            .decide(&Predicate::Integer(strip_symbol_declarations(value)))
            == PredicateDecision::True
    }

    fn has_nonreal_symbol(&self, expr: &Expr) -> bool {
        if self
            .declarations
            .values()
            .all(|flags| flags.get("real") != Some(&false))
        {
            return false;
        }
        expr.free_symbols_iter().any(|symbol| {
            self.declarations
                .get(symbol.name())
                .is_some_and(|flags| flags.get("real") == Some(&false))
        })
    }

    fn is_real(&self, value: &Expr) -> bool {
        self.inner.decide(&Predicate::Real(value.clone())) == PredicateDecision::True
    }
}

impl RewriteRule for Environment {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        if !matches!(
            expression.view(),
            ExprView::RationalPow { .. } | ExprView::Function { .. }
        ) {
            return None;
        }
        let value = self.inner.apply(&strip_symbol_declarations(expression))?;
        match value.view() {
            ExprView::Function {
                function,
                args: [x],
            } if function.name() == "abs" => Some(Expr::apply("Abs", [x.clone()])),
            _ => Some(value),
        }
    }
}

/// Complex projection heads accepted from the SymPy bridge.
const BRIDGE_COMPLEX_HEADS: &[(&str, &str)] =
    &[("re", "Re"), ("im", "Im"), ("conjugate", "Conjugate")];

/// Kernel complex-projection heads rendered back for the SymPy bridge.
const KERNEL_COMPLEX_HEADS: &[(&str, &str)] =
    &[("Re", "re"), ("Im", "im"), ("Conjugate", "conjugate")];

struct RenameComplexHeads(&'static [(&'static str, &'static str)]);

impl RewriteRule for RenameComplexHeads {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let ExprView::Function { function, args } = expression.view() else {
            return None;
        };
        let target = self
            .0
            .iter()
            .find_map(|(source, target)| (function.name() == *source).then_some(*target))?;
        Some(Expr::apply(target, args.iter().cloned()))
    }
}

/// Projects bridge-form complex heads onto the kernel spellings.
pub fn canonical_complex_heads(expression: &Expr) -> Result<Expr> {
    Ok(rewrite_bottom_up(
        expression,
        &RenameComplexHeads(BRIDGE_COMPLEX_HEADS),
    )?)
}

/// Renders kernel complex heads in the SymPy bridge's names.
pub fn bridge_complex_heads(expression: &Expr) -> Result<Expr> {
    Ok(rewrite_bottom_up(
        expression,
        &RenameComplexHeads(KERNEL_COMPLEX_HEADS),
    )?)
}

/// Canonicalize projection heads on facts supplied directly or via declarations.
pub fn kernel_assumptions<'a>(
    supplied: Option<&Assumptions>,
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> Result<Assumptions> {
    let environment = Environment::new(supplied, expressions)?;
    let mut facts = Assumptions::new();
    for (predicate, truth) in environment.inner.facts() {
        check_cancelled()?;
        facts.assume(normalized_predicate(predicate)?, truth)?;
    }
    Ok(facts)
}

fn normalized_predicate(predicate: &Predicate) -> Result<Predicate> {
    predicate.try_map(&canonical_complex_heads)
}

/// Reattaches source guards and declarations that still apply to the result.
pub fn preserve_source_conditions(source: &Expr, result: Expr) -> Expr {
    let stripped = strip_symbol_declarations(&result);
    let conditions = result_conditions(source, &stripped);
    stripped.with_conditions(conditions)
}

/// Conditions a transformed result must carry at its root.
///
/// Source guards and every non-declaration result guard are preserved. A
/// symbol declaration is retained only while the declared symbol
/// still occurs in the result, so a projection that returns a constant
/// does not carry unrelated metadata.
fn result_conditions(source: &Expr, result: &Expr) -> Vec<DomainCondition> {
    let symbols = free_symbols(result);
    let mut conditions = BTreeSet::new();
    source.visit_unique(|node| {
        for condition in node.domain_conditions() {
            if is_declaration(condition) {
                let declared = match condition {
                    DomainCondition::Predicate { args, .. } => {
                        args.first().and_then(Expr::as_symbol)
                    }
                    _ => None,
                };
                if declared.is_none_or(|symbol| !symbols.contains(symbol)) {
                    continue;
                }
            }
            conditions.insert(condition.clone());
        }
    });
    result.visit_unique(|node| {
        conditions.extend(
            node.domain_conditions()
                .iter()
                .filter(|condition| !is_declaration(condition))
                .cloned(),
        );
    });
    conditions.into_iter().collect()
}

/// Apply a kernel transform with normalized projections, restoring source guards.
pub fn transform_with_assumptions(
    source: &Expr,
    assumptions: Option<&Assumptions>,
    transform: fn(&Expr, Option<&Assumptions>) -> Expr,
) -> Result<Expr> {
    let facts = kernel_assumptions(assumptions, [source])?;
    let normalized = canonical_complex_heads(source)?;
    let result = transform(&normalized, Some(&facts));
    let result = bridge_complex_heads(&result)?;
    Ok(simplify_conditions_with_assumptions(
        preserve_source_conditions(source, result),
        Some(&facts),
    ))
}

/// Simplify in the combined scope of explicit facts and declarations.
pub fn simplify_with_assumptions(expr: &Expr, assumptions: Option<&Assumptions>) -> Result<Expr> {
    let environment = Environment::new(assumptions, [expr])?;
    let rewritten = if environment.declarations.is_empty() && environment.inner.is_empty() {
        expr.clone()
    } else {
        rewrite_bottom_up(expr, &environment)?
    };
    Ok(simplify_conditions(simplify_expression(
        &rewritten,
        &environment.inner,
    )))
}

pub use super::super::radical_simplification::discharge_constant_conditions;

/// Discharge guards implied by the declarations on the expression.
pub fn simplify_conditions(expression: Expr) -> Expr {
    simplify_conditions_with_assumptions(expression, None)
}

/// Discharge guards in the presence of additional local facts.
pub fn simplify_conditions_with_assumptions(
    expression: Expr,
    extra_facts: Option<&Assumptions>,
) -> Expr {
    let conditions = expression.domain_conditions();
    if conditions.is_empty() {
        return expression;
    }
    let facts = assumptions_from_conditions(conditions, extra_facts);
    let retained = conditions
        .iter()
        .filter(|condition| {
            !constant_declaration_holds(condition)
                && !condition_subsumed_by_facts(condition, &facts)
        })
        .cloned()
        .collect::<Vec<_>>();
    let reduced = crate::math::remove_redundant_conditions(&retained);
    if reduced == conditions {
        expression
    } else {
        tracing::debug!(target: "symrs::conditions", before = conditions.len(), after = reduced.len(), "pruned_conditions");
        expression.without_conditions().with_conditions(reduced)
    }
}

fn assumptions_from_conditions(
    conditions: &[DomainCondition],
    extra_facts: Option<&Assumptions>,
) -> Assumptions {
    let mut facts = extra_facts.cloned().unwrap_or_default();
    if let Ok(declarations) = symbol_declarations([conditions]) {
        for (symbol, flags) in declarations {
            let value = Expr::symbol(&symbol);
            if declared_real(&flags) == Some(true) {
                let _ = facts.assume(
                    Predicate::equal(value.clone(), Expr::apply("Re", [value.clone()])),
                    true,
                );
            }
            for (name, truth) in flags {
                if let Some(predicate) = unary_predicate(&name, value.clone()) {
                    let _ = facts.assume(predicate, truth);
                }
            }
        }
    }
    facts
}

fn constant_declaration_holds(condition: &DomainCondition) -> bool {
    let Some((value, flag, truth)) = declaration_parts(condition) else {
        return false;
    };
    if !value.domain_conditions().is_empty() {
        return false;
    }
    let Some(value) = value.as_rational() else {
        return false;
    };
    rational_declaration_holds(value, flag, truth)
}

/// Check declarations on exact samples before converting them to binary64.
pub fn eval_real_sample(
    expression: &Expr,
    exact_bindings: BTreeMap<Symbol, BigRational>,
) -> Result<f64> {
    let checked = discharge_real_sample_declarations(expression, &exact_bindings)?;
    let precision = binary64_work_precision();
    let mut bindings = BTreeMap::new();
    for (symbol, rational) in exact_bindings {
        check_cancelled()?;
        bindings.insert(
            symbol,
            crate::math::HighPrecisionReal::from_rational(&rational, precision)?,
        );
    }
    Ok(evaluate_real_binary64(&checked, &bindings)?)
}

/// Remove only satisfied declarations with exact, known values.
pub fn discharge_real_sample_declarations(
    expression: &Expr,
    bindings: &BTreeMap<Symbol, BigRational>,
) -> Result<Expr> {
    let mut retained = Vec::new();
    for condition in expression.domain_conditions() {
        check_cancelled()?;
        if let Some((argument, flag, truth)) = declaration_parts(condition)
            && let Some(value) = argument
                .as_rational()
                .or_else(|| argument.as_symbol().and_then(|symbol| bindings.get(symbol)))
        {
            if !rational_declaration_holds(value, flag, truth) {
                return Err(DeclarationError::FalseCondition(format_condition(
                    condition,
                )));
            }
        } else {
            retained.push(condition.clone());
        }
    }
    Ok(expression.without_conditions().with_conditions(retained))
}

fn rational_declaration_holds(value: &BigRational, flag: &str, truth: bool) -> bool {
    let actual = match flag {
        "real" => true,
        "integer" => value.is_integer(),
        sign => {
            let predicate = unary_predicate(sign, Expr::from_normalized_rational(value.clone()))
                .expect("known sign predicate");
            Assumptions::new().decide(&predicate) == PredicateDecision::True
        }
    };
    actual == truth
}

fn decides_with_fallback(
    facts: &Assumptions,
    operand: &Expr,
    build: impl Fn(Expr) -> Predicate,
) -> bool {
    let clean = strip_symbol_declarations(operand).without_conditions();
    if facts.decide(&build(clean.clone())) == PredicateDecision::True {
        return true;
    }
    if clean.node_count() <= 160 {
        let simplified = crate::simplify_full(&clean, Some(facts)).without_conditions();
        if simplified != clean
            && facts.decide(&build(simplified.clone())) == PredicateDecision::True
        {
            return true;
        }
        let expanded = crate::Transformer::expand()
            .apply(&simplified, &crate::SymbolRegistry::default())
            .unwrap_or_else(|_| simplified.clone());
        let collapsed = crate::simplification::combine_fractional_powers(&expanded, Some(facts))
            .without_conditions();
        let rationalized = crate::RationalFunction::from_expr_algebraic(&collapsed)
            .ok()
            .and_then(|rf| rf.to_expr().ok())
            .map(|expr| expr.without_conditions());
        if let Some(combined) = rationalized
            && combined != simplified
            && facts.decide(&build(combined)) == PredicateDecision::True
        {
            return true;
        }
    }
    false
}

fn condition_subsumed_by_facts(condition: &DomainCondition, facts: &Assumptions) -> bool {
    if is_declaration(condition) {
        return false;
    }
    if super::super::radical_simplification::condition_unconditionally_holds(condition, facts) {
        return true;
    }
    match condition {
        DomainCondition::NonZero(operand) => decides_with_fallback(facts, operand, |value| {
            Predicate::not_equal(value, Expr::integer(0))
        }),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            ("real.positive" | crate::math::REAL_POSITIVE_DOMAIN_PREDICATE, [operand]) => {
                decides_with_fallback(facts, operand, Predicate::positive)
            }
            (
                crate::math::REAL_NONNEGATIVE_DOMAIN_PREDICATE
                | crate::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [operand],
            ) => decides_with_fallback(facts, operand, Predicate::nonnegative),
            (crate::math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                if decides_with_fallback(facts, base, Predicate::positive) {
                    return true;
                }
                exponent
                    .as_rational()
                    .is_some_and(num_traits::Signed::is_positive)
                    && decides_with_fallback(facts, base, Predicate::nonnegative)
            }
            (crate::math::REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let real_exp = exponent.as_rational().is_some()
                    || crate::simplification::complex_im(
                        &exponent.without_conditions(),
                        Some(facts),
                    )
                    .as_rational()
                    .is_some_and(num_traits::Zero::is_zero);
                if !real_exp {
                    return false;
                }
                if decides_with_fallback(facts, base, Predicate::positive) {
                    return true;
                }
                exponent
                    .as_rational()
                    .is_some_and(num_traits::Signed::is_positive)
                    && decides_with_fallback(facts, base, Predicate::nonnegative)
            }
            _ => false,
        },
    }
}

/// Restrict candidates to the declarations carried by the original equations.
#[derive(Clone, Debug)]
pub struct SolveAssumptions {
    environment: Environment,
    declarations: BTreeSet<DomainCondition>,
}

impl SolveAssumptions {
    /// Build a shared environment for all variables and equations.
    pub fn new<'a>(expressions: impl IntoIterator<Item = &'a Expr>) -> Result<Self> {
        let mut declarations = BTreeSet::new();
        let inputs = expressions.into_iter().inspect(|expression| {
            declarations.extend(
                expression
                    .domain_conditions()
                    .iter()
                    .filter(|guard| is_declaration(guard))
                    .cloned(),
            );
        });
        let environment = Environment::new(None, inputs)?;
        Ok(Self {
            environment,
            declarations,
        })
    }

    /// Reject contradictions and retain declarations on surviving parameters.
    pub fn simplify_candidate(&self, variable: &Symbol, value: Expr) -> Result<Option<Expr>> {
        if self.declarations.is_empty() {
            return Ok(Some(value));
        }
        let simplified = crate::simplify_full(&value, Some(&self.environment.inner));
        let bare = simplified.without_conditions();
        if !self.admits(variable, |property| {
            self.candidate_property(property, &bare)
        })? {
            return Ok(None);
        }
        let symbols = free_symbols(&bare);
        let declarations = self.declarations.iter().filter(|condition| {
            matches!(condition, DomainCondition::Predicate { args, .. }
                if args.first().and_then(Expr::as_symbol).is_some_and(|symbol| symbols.contains(symbol)))
        });
        let with_decls = simplified.with_conditions(declarations.cloned());
        Ok(Some(simplify_conditions_with_assumptions(
            with_decls,
            Some(&self.environment.inner),
        )))
    }

    fn candidate_property(&self, property: &str, value: &Expr) -> Result<PredicateDecision> {
        let decision = self.environment.decide_unary(property, value)?;
        if property != "real" || decision != PredicateDecision::Unknown {
            return Ok(decision);
        }
        let imaginary = crate::simplification::complex_im(value, Some(&self.environment.inner));
        Ok(crate::math::exact_equal(&imaginary, &Expr::integer(0)))
    }

    /// Check sign restrictions on a real root without approximating its value.
    pub fn accepts_real_root(&self, variable: &Symbol, root: &RealAlgebraic) -> Result<bool> {
        let Some(flags) = self.environment.declarations.get(variable.name()) else {
            return Ok(true);
        };
        let sign = if flags
            .keys()
            .any(|name| !matches!(name.as_str(), "real" | "integer"))
        {
            use std::cmp::Ordering::{Equal, Greater, Less};
            Some(Expr::integer(
                match root.compare(&RealAlgebraic::from_rational(BigRational::zero())?)? {
                    Less => -1,
                    Equal => 0,
                    Greater => 1,
                },
            ))
        } else {
            None
        };
        self.admits(variable, |property| match property {
            "real" => Ok(PredicateDecision::True),
            "integer" => Ok(PredicateDecision::Unknown),
            _ => self
                .environment
                .decide_unary(property, sign.as_ref().expect("sign was computed")),
        })
    }

    fn admits(
        &self,
        variable: &Symbol,
        decide: impl Fn(&str) -> Result<PredicateDecision>,
    ) -> Result<bool> {
        if let Some(flags) = self.environment.declarations.get(variable.name()) {
            if declared_real(flags) == Some(true) && decide("real")? == PredicateDecision::False {
                return Ok(false);
            }
            for (property, truth) in flags {
                check_cancelled()?;
                if matches!(
                    (decide(property)?, truth),
                    (PredicateDecision::True, false) | (PredicateDecision::False, true)
                ) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

/// Extracts symbol assumptions for parameters (excluding `excluded`) as a native `Assumptions` set.
pub fn parameter_assumptions(expr: &Expr, excluded: &Symbol) -> Result<Assumptions> {
    let stripped = strip_symbol_declarations_for(expr, excluded);
    Ok(Environment::new(None, [&stripped])?.inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::real_power;

    #[test]
    fn sample_declarations_are_checked_exactly_and_only_on_bound_values() {
        let p = Expr::symbol("p");
        let positive = DomainCondition::predicate(DECLARATION, [p.clone(), Expr::integer(3)]);
        let source = (p.clone() + Expr::integer(1)).with_domain_condition(positive);
        let bindings =
            |n: i32| BTreeMap::from([(Symbol::new("p"), BigRational::from_integer(n.into()))]);
        assert_eq!(
            discharge_real_sample_declarations(&source, &bindings(2)).unwrap(),
            source.without_conditions()
        );
        assert_eq!(
            discharge_real_sample_declarations(&source, &BTreeMap::new()).unwrap(),
            source
        );
        assert!(discharge_real_sample_declarations(&source, &bindings(0)).is_err());
    }

    #[test]
    fn positive_real_reciprocal_uses_bare_declaration_facts() {
        let p = Expr::symbol("p");
        let positive = DomainCondition::predicate(DECLARATION, [p.clone(), Expr::integer(3)]);
        let reciprocal = Expr::pow(p.with_domain_condition(positive), -1).unwrap();
        assert_eq!(
            decide_property(&reciprocal, "positive").unwrap(),
            Some(true)
        );
    }

    #[test]
    fn stripping_declarations_rewrites_operands_of_retained_conditions() {
        let t = Expr::symbol("t");
        let a = Expr::symbol("a");
        let positive = |value: &Expr| {
            DomainCondition::predicate(DECLARATION, [value.clone(), Expr::integer(3)])
        };
        let guarded_t = t.with_domain_condition(positive(&t));
        let guarded_a = a.with_domain_condition(positive(&a));
        let expression = |base: &Expr, parameter: &Expr| {
            real_power(base.clone(), -parameter)
                .with_domain_condition(DomainCondition::NonZero(base * parameter))
        };
        let source = expression(&guarded_t, &guarded_a);

        let selected = strip_symbol_declarations_for(&source, t.as_symbol().unwrap());
        assert_eq!(selected, expression(&t, &guarded_a));
        assert_eq!(strip_symbol_declarations(&source), expression(&t, &a));
    }

    #[test]
    fn a_rejected_fact_does_not_change_the_callers_scope() {
        let x = declared_symbol("x", [(SymbolAssumptionKind::Positive, true)]).unwrap();
        let mut facts = Assumptions::new();
        let error = assume(&mut facts, "negative", &x, None).unwrap_err();
        assert_eq!(error.to_string(), "contradictory negative assumption");
        assert!(facts.is_empty());
        assert_eq!(decide(&facts, "positive", &x, None).unwrap(), Some(true));
    }

    #[test]
    fn a_conflicting_explicit_declaration_is_an_error() {
        let x = declared_symbol("x", [(SymbolAssumptionKind::Integer, true)]).unwrap();
        let other = declared_symbol("x", [(SymbolAssumptionKind::Integer, false)]).unwrap();
        let error = Environment::new(None, [&x, &other]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "conflicting integer assumptions for symbol x"
        );
    }

    #[test]
    fn candidates_and_real_roots_respect_declared_signs() {
        let x = declared_symbol("x", [(SymbolAssumptionKind::Positive, true)]).unwrap();
        let assumptions = SolveAssumptions::new([&x]).unwrap();
        let variable = x.as_symbol().unwrap();
        for n in [-1, 0, 1] {
            let root = RealAlgebraic::from_rational(BigRational::from_integer(n.into())).unwrap();
            assert_eq!(
                assumptions.accepts_real_root(variable, &root).unwrap(),
                n > 0
            );
            assert_eq!(
                assumptions
                    .simplify_candidate(variable, Expr::integer(n))
                    .unwrap()
                    .is_some(),
                n > 0
            );
        }
    }
}
