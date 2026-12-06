//! Python symbol declarations and scoped, three-valued assumptions.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::One;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::numeric::eval::{binary64_work_precision, evaluate_real_binary64};
use symrs::math::{
    SYMBOL_ASSUMPTION_DOMAIN_PREDICATE as DECLARATION, SymbolAssumptionKind,
    decode_symbol_assumption_code,
};
use symrs::{
    Assumptions, DomainCondition, Expr, ExprView, Predicate, PredicateDecision, RewriteRule,
    Symbol, free_symbols, is_exact_integer, rewrite_bottom_up, simplify_nonnegative_square_root,
};

use crate::core::expr::PyExpr;
use crate::support::{simplify_expression, symrs_error};

pub(crate) type SymbolDeclarations = BTreeMap<String, BTreeMap<String, bool>>;

/// Native backing store for local sign and equality facts.
#[pyclass(subclass, name = "_Assumptions", module = "symrs")]
#[derive(Default)]
pub(crate) struct PyAssumptions {
    inner: Assumptions,
}

#[pymethods]
impl PyAssumptions {
    #[new]
    fn new() -> Self {
        Self::default()
    }
}

fn relation(name: &str, left: Expr, right: Expr) -> PyResult<Predicate> {
    match name {
        "equal" => Ok(Predicate::equal(left, right)),
        "not_equal" => Ok(Predicate::not_equal(left, right)),
        _ => Err(PyTypeError::new_err("unary predicate needs one operand")),
    }
}

#[pyfunction]
#[pyo3(signature = (assumptions, predicate, left, right = None))]
fn _assume(
    assumptions: &mut PyAssumptions,
    predicate: &str,
    left: &Bound<'_, PyAny>,
    right: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let left = PyExpr::coerce_expr(left)?;
    let right = right.map(PyExpr::coerce_expr).transpose()?;
    let mut scoped = Environment::new(
        Some(&assumptions.inner),
        std::iter::once(&left).chain(right.iter()),
    )?;
    let left = predicate_value(&left);
    let fact = if let Some(right) = right {
        relation(predicate, left, predicate_value(&right))?
    } else {
        let fact = sign_predicate(predicate, left.clone()).ok_or_else(|| {
            PyValueError::new_err(format!("expected a sign predicate, got {predicate:?}"))
        })?;
        if scoped.decide_unary(predicate, &left)? == PredicateDecision::False {
            return Err(PyValueError::new_err(format!(
                "contradictory {predicate} assumption"
            )));
        }
        fact
    };
    scoped
        .inner
        .assume(fact.clone(), true)
        .map_err(symrs_error)?;
    assumptions.inner.assume(fact, true).map_err(symrs_error)
}

#[pyfunction]
#[pyo3(signature = (assumptions, predicate, left, right = None))]
fn _assumption_decide(
    assumptions: &PyAssumptions,
    predicate: &str,
    left: &Bound<'_, PyAny>,
    right: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<bool>> {
    let left = PyExpr::coerce_expr(left)?;
    let right = right.map(PyExpr::coerce_expr).transpose()?;
    let environment = Environment::new(
        Some(&assumptions.inner),
        std::iter::once(&left).chain(right.iter()),
    )?;
    let left = predicate_value(&left);
    let decision = match right {
        Some(right) => {
            environment
                .inner
                .decide(&relation(predicate, left, predicate_value(&right))?)
        }
        None if matches!(predicate, "equal" | "not_equal") => {
            return Err(PyTypeError::new_err(
                "equality predicates need two operands",
            ));
        }
        None => environment.decide_unary(predicate, &left)?,
    };
    Ok(match decision {
        PredicateDecision::True => Some(true),
        PredicateDecision::False => Some(false),
        PredicateDecision::Unknown => None,
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAssumptions>()?;
    module.add_function(wrap_pyfunction!(_assume, module)?)?;
    module.add_function(wrap_pyfunction!(_assumption_decide, module)?)?;
    module.add_function(wrap_pyfunction!(symbol, module)?)
}

#[pyfunction]
#[pyo3(signature = (name, **assumptions))]
fn symbol(name: &str, assumptions: Option<&Bound<'_, PyDict>>) -> PyResult<PyExpr> {
    let symbol = Expr::symbol(name);
    let Some(assumptions) = assumptions else {
        return Ok(PyExpr::from_expr(symbol));
    };
    let mut declarations = Vec::new();
    for (flag, truth) in assumptions.iter() {
        let flag: String = flag.extract()?;
        let kind = SymbolAssumptionKind::parse(&flag)
            .ok_or_else(|| PyTypeError::new_err(format!("unknown symbol assumption {flag:?}")))?;
        let truth: bool = truth.extract()?;
        declarations.push(DomainCondition::predicate(
            DECLARATION,
            [symbol.clone(), Expr::integer(kind.encode(truth))],
        ));
    }
    let symbol = symbol.with_conditions(declarations);
    Environment::new(None, [&symbol])?;
    Ok(PyExpr::from_expr(symbol))
}

pub(crate) fn decide_property(expression: &Expr, name: &str) -> PyResult<Option<bool>> {
    let environment = Environment::new(None, [expression])?;
    Ok(
        match environment.decide_unary(name, &predicate_value(expression))? {
            PredicateDecision::True => Some(true),
            PredicateDecision::False => Some(false),
            PredicateDecision::Unknown => None,
        },
    )
}

pub(crate) fn integer_proof(source: &Expr) -> PyResult<impl Fn(&Expr) -> bool> {
    let environment = Environment::new(None, [source])?;
    Ok(move |value: &Expr| environment.provably_integral(value))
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

pub(crate) fn symbol_declarations<'a>(
    expressions: impl IntoIterator<Item = &'a [DomainCondition]>,
) -> PyResult<SymbolDeclarations> {
    let mut declarations = SymbolDeclarations::new();
    for conditions in expressions {
        for (value, flag, truth) in conditions.iter().filter_map(declaration_parts) {
            // Core substitution can replace a declared symbol with a nonsymbol.
            let Some(symbol) = value.as_symbol() else {
                continue;
            };
            let flags = declarations.entry(symbol.name().to_owned()).or_default();
            if flags
                .insert(flag.to_owned(), truth)
                .is_some_and(|known| known != truth)
            {
                return Err(PyValueError::new_err(format!(
                    "conflicting {flag} assumptions for symbol {}",
                    symbol.name()
                )));
            }
        }
    }
    Ok(declarations)
}

/// Formats a single domain condition for Python display, decoding symbol assumption tags.
pub(crate) fn format_condition(condition: &DomainCondition) -> String {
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
pub(crate) fn format_expr_with_conditions(expr: &Expr) -> String {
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

/// The value used for predicate matching may ignore declaration guards only.
fn predicate_value(expression: &Expr) -> Expr {
    strip_symbol_declarations(expression)
}

/// Removes every Python symbol declaration recursively, retaining all other guards.
///
/// Kernel polynomial utilities reject a domain condition that mentions the
/// selected variable, including the caller-visible declaration metadata. Use
/// [`strip_symbol_declarations_for`] when only the coefficient variable's
/// metadata must disappear and other symbols must keep theirs.
pub(crate) fn strip_symbol_declarations(expression: &Expr) -> Expr {
    strip_declarations(expression, None)
}

/// Removes declarations for `symbol` only, retaining every other guard.
pub(crate) fn strip_symbol_declarations_for(expression: &Expr, symbol: &Symbol) -> Expr {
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
fn sign_predicate(name: &str, expr: Expr) -> Option<Predicate> {
    match name {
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
    [
        Predicate::nonnegative(value.clone()),
        Predicate::nonpositive(value.clone()),
    ]
    .iter()
    .any(|predicate| assumptions.decide(predicate) == PredicateDecision::True)
}

struct Environment {
    inner: Assumptions,
    declarations: SymbolDeclarations,
}

impl Environment {
    fn new<'a>(
        supplied: Option<&Assumptions>,
        expressions: impl IntoIterator<Item = &'a Expr>,
    ) -> PyResult<Self> {
        let declarations =
            symbol_declarations(expressions.into_iter().map(Expr::domain_conditions))?;
        let mut inner = supplied.cloned().unwrap_or_default();
        for (symbol, flags) in &declarations {
            if declared_real(flags) == Some(true) {
                for (name, &truth) in flags {
                    if let Some(predicate) = sign_predicate(name, Expr::symbol(symbol)) {
                        inner.assume(predicate, truth).map_err(symrs_error)?;
                    }
                }
            }
        }
        for (symbol, flags) in &declarations {
            let value = Expr::symbol(symbol);
            let real = declared_real(flags) == Some(true) || provably_real_symbol(&value, &inner);
            if real && flags.get("real") == Some(&false) {
                return Err(PyValueError::new_err(format!(
                    "inconsistent real assumptions for {symbol}"
                )));
            }
            if declared_real(flags) == Some(true) || !real {
                continue;
            }
            for (name, &truth) in flags {
                if let Some(predicate) = sign_predicate(name, value.clone()) {
                    inner.assume(predicate, truth).map_err(symrs_error)?;
                }
            }
        }
        Ok(Self {
            inner,
            declarations,
        })
    }

    fn decide_unary(&self, name: &str, value: &Expr) -> PyResult<PredicateDecision> {
        use PredicateDecision::{False, True, Unknown};
        if SymbolAssumptionKind::parse(name).is_none() {
            return Err(PyValueError::new_err(format!("unknown predicate {name:?}")));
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
            "real"
                if matches!(value.view(), ExprView::Function { function, args }
                if function.name() == "I" && args.is_empty()) =>
            {
                False
            }
            "real" if self.is_real(value) => True,
            "real" => Unknown,
            "integer" if self.provably_integral(value) => True,
            "integer" => is_exact_integer(value),
            _ if !self.is_real(value) && self.has_nonreal_symbol(value) => Unknown,
            _ => self
                .inner
                .decide(&sign_predicate(name, value.clone()).expect("known sign predicate")),
        })
    }

    fn provably_integral(&self, value: &Expr) -> bool {
        match value.view() {
            ExprView::Rational(rational) => rational.is_integer(),
            ExprView::Symbol(symbol) => self
                .declarations
                .get(symbol.name())
                .is_some_and(|flags| flags.get("integer") == Some(&true)),
            ExprView::Add(terms) | ExprView::Mul(terms) => {
                terms.iter().all(|term| self.provably_integral(term))
            }
            ExprView::Pow { base, exponent } => {
                exponent.sign() != num_bigint::Sign::Minus && self.provably_integral(base)
            }
            _ => false,
        }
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

    fn is_real(&self, expr: &Expr) -> bool {
        match expr.view() {
            ExprView::Rational(_) => return true,
            ExprView::Symbol(symbol) => {
                return self
                    .declarations
                    .get(symbol.name())
                    .and_then(declared_real)
                    .unwrap_or_else(|| provably_real_symbol(expr, &self.inner));
            }
            ExprView::Add(terms) | ExprView::Mul(terms)
                if terms.iter().all(|term| self.is_real(term)) =>
            {
                return true;
            }
            ExprView::Pow { base, .. } if self.is_real(base) => return true,
            ExprView::Function { function, args }
                if matches!(function.name(), "Pi" | "E") && args.is_empty() =>
            {
                return true;
            }
            _ => {}
        }
        // Exact sign procedures treat undeclared symbols as real by default. For branch
        // selection over a compound value, require a declaration, real operands, or a fact.
        self.inner
            .facts()
            .any(|(predicate, truth)| match predicate {
                Predicate::Positive(value)
                | Predicate::NonNegative(value)
                | Predicate::Negative(value)
                | Predicate::NonPositive(value) => truth && value == expr,
                _ => false,
            })
    }
}

impl RewriteRule for Environment {
    fn apply(&self, expression: &Expr) -> Option<Expr> {
        let radicand = match expression.view() {
            ExprView::RationalPow { base, exponent }
                if exponent.numer().is_one() && exponent.denom() == &2.into() =>
            {
                base
            }
            ExprView::Function { function, args } => match (function.name(), args) {
                ("sqrt", [radicand]) => radicand,
                ("Abs", [value]) => return self.simplify_abs(value),
                _ => return None,
            },
            _ => return None,
        };
        let ExprView::Pow { base, exponent } = radicand.view() else {
            return None;
        };
        if exponent != &2.into() {
            return None;
        }
        let value = predicate_value(base);
        if !self.is_real(&value) {
            return None;
        }
        self.simplify_abs(base)
            .or_else(|| Some(Expr::apply("Abs", [base.clone()])))
    }
}

impl Environment {
    fn simplify_abs(&self, argument: &Expr) -> Option<Expr> {
        let value = predicate_value(argument);
        if !self.is_real(&value) {
            return None;
        }
        let negative = Expr::mul([Expr::integer(-1), value.clone()]);
        for candidate in [value, negative] {
            let square = Expr::pow(candidate, 2).expect("squaring is defined");
            let certificate =
                simplify_nonnegative_square_root(&Expr::apply("sqrt", [square]), &self.inner);
            if let Ok(certificate) = certificate {
                return Some(certificate.result().clone());
            }
        }
        None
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
pub(crate) fn canonical_complex_heads(expression: &Expr) -> PyResult<Expr> {
    rewrite_bottom_up(expression, &RenameComplexHeads(BRIDGE_COMPLEX_HEADS)).map_err(symrs_error)
}

/// Renders kernel complex heads in the Python bridge's sympy-compatible names.
pub(crate) fn bridge_complex_heads(expression: &Expr) -> PyResult<Expr> {
    rewrite_bottom_up(expression, &RenameComplexHeads(KERNEL_COMPLEX_HEADS)).map_err(symrs_error)
}

/// Kernel facts from caller-supplied assumptions and symbol declarations.
///
/// Caller facts are normalized to the kernel's complex-projection spelling,
/// so an equality such as `x == re(x)` supplies the `x == Re(x)` realness
/// evidence used by the Cartesian decomposer. Declared real symbols are
/// encoded the same way; sign declarations already carry their own realness
/// evidence through their stored predicates.
pub(crate) fn kernel_assumptions<'a>(
    supplied: Option<&PyAssumptions>,
    expressions: impl IntoIterator<Item = &'a Expr>,
) -> PyResult<Assumptions> {
    let environment = Environment::new(supplied.map(|facts| &facts.inner), expressions)?;
    let mut facts = Assumptions::new();
    for (predicate, truth) in environment.inner.facts() {
        facts
            .assume(normalized_predicate(predicate)?, truth)
            .map_err(symrs_error)?;
    }
    for (symbol, flags) in &environment.declarations {
        if declared_real(flags) != Some(true) {
            continue;
        }
        let value = Expr::symbol(symbol);
        if has_sign_fact(&facts, &value) {
            continue;
        }
        facts
            .assume(
                Predicate::equal(value.clone(), Expr::apply("Re", [value])),
                true,
            )
            .map_err(symrs_error)?;
    }
    Ok(facts)
}

fn normalized_predicate(predicate: &Predicate) -> PyResult<Predicate> {
    Ok(match predicate {
        Predicate::Equal { left, right } => Predicate::equal(
            canonical_complex_heads(left)?,
            canonical_complex_heads(right)?,
        ),
        Predicate::NotEqual { left, right } => Predicate::not_equal(
            canonical_complex_heads(left)?,
            canonical_complex_heads(right)?,
        ),
        Predicate::Positive(value) => Predicate::positive(canonical_complex_heads(value)?),
        Predicate::NonNegative(value) => Predicate::nonnegative(canonical_complex_heads(value)?),
        Predicate::Negative(value) => Predicate::negative(canonical_complex_heads(value)?),
        Predicate::NonPositive(value) => Predicate::nonpositive(canonical_complex_heads(value)?),
        _ => predicate.clone(),
    })
}

fn has_sign_fact(facts: &Assumptions, value: &Expr) -> bool {
    [
        Predicate::positive(value.clone()),
        Predicate::nonnegative(value.clone()),
        Predicate::negative(value.clone()),
        Predicate::nonpositive(value.clone()),
    ]
    .into_iter()
    .any(|predicate| facts.decide(&predicate) == PredicateDecision::True)
}

/// Reattaches source guards and declarations that still apply to the result.
pub(crate) fn preserve_source_conditions(source: &Expr, result: Expr) -> Expr {
    let stripped = strip_symbol_declarations(&result);
    let conditions = result_conditions(source, &stripped);
    stripped.with_conditions(conditions)
}

/// Conditions a transformed result must carry at its root.
///
/// Source guards and every non-declaration result guard are preserved. A
/// Python symbol declaration is retained only while the declared symbol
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
pub(crate) fn simplify_with_assumptions(
    expr: &Expr,
    assumptions: Option<&PyAssumptions>,
) -> PyResult<Expr> {
    let environment = Environment::new(assumptions.map(|facts| &facts.inner), [expr])?;
    let rewritten = if environment.declarations.is_empty() && environment.inner.is_empty() {
        expr.clone()
    } else {
        rewrite_bottom_up(expr, &environment).map_err(symrs_error)?
    };
    Ok(simplify_conditions(simplify_expression(
        &rewritten,
        &environment.inner,
    )))
}

pub(crate) fn simplify_conditions(expression: Expr) -> Expr {
    simplify_conditions_with_assumptions(expression, None)
}

pub(crate) fn simplify_conditions_with_assumptions(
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
    let reduced = symrs::remove_redundant_conditions(&retained);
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
                if let Some(predicate) = sign_predicate(&name, value.clone()) {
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

pub(crate) fn eval_real_sample(
    expression: &Expr,
    exact_bindings: BTreeMap<Symbol, BigRational>,
) -> PyResult<f64> {
    let checked = discharge_real_sample_declarations(expression, &exact_bindings)?;
    let precision = binary64_work_precision();
    let bindings = exact_bindings
        .into_iter()
        .map(|(symbol, rational)| {
            symrs::HighPrecisionReal::from_rational(&rational, precision)
                .map(|value| (symbol, value))
        })
        .collect::<Result<_, _>>()
        .map_err(symrs_error)?;
    evaluate_real_binary64(&checked, &bindings).map_err(symrs_error)
}

pub(crate) fn discharge_real_sample_declarations(
    expression: &Expr,
    bindings: &BTreeMap<Symbol, BigRational>,
) -> PyResult<Expr> {
    let mut retained = Vec::new();
    for condition in expression.domain_conditions() {
        if let Some((argument, flag, truth)) = declaration_parts(condition)
            && let Some(value) = argument
                .as_rational()
                .or_else(|| argument.as_symbol().and_then(|symbol| bindings.get(symbol)))
        {
            if !rational_declaration_holds(value, flag, truth) {
                return Err(PyValueError::new_err(format!(
                    "source domain condition is false: {}",
                    format_condition(condition)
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
            let predicate = sign_predicate(sign, Expr::from_normalized_rational(value.clone()))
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
        let simplified = symrs::simplify_full(&clean, Some(facts)).without_conditions();
        if simplified != clean
            && facts.decide(&build(simplified.clone())) == PredicateDecision::True
        {
            return true;
        }
        let expanded = symrs::Transformer::expand()
            .apply(&simplified, &symrs::SymbolRegistry::default())
            .unwrap_or_else(|_| simplified.clone());
        let collapsed =
            symrs::combine_fractional_powers(&expanded, Some(facts)).without_conditions();
        let rationalized = symrs::RationalFunction::from_expr_algebraic(&collapsed)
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
    match condition {
        DomainCondition::NonZero(operand) => decides_with_fallback(facts, operand, |value| {
            Predicate::not_equal(value, Expr::integer(0))
        }),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            ("real.positive" | symrs::REAL_POSITIVE_DOMAIN_PREDICATE, [operand]) => {
                decides_with_fallback(facts, operand, Predicate::positive)
            }
            (
                symrs::REAL_NONNEGATIVE_DOMAIN_PREDICATE
                | symrs::math::RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [operand],
            ) => decides_with_fallback(facts, operand, Predicate::nonnegative),
            (symrs::REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                if decides_with_fallback(facts, base, Predicate::positive) {
                    return true;
                }
                exponent
                    .as_rational()
                    .is_some_and(num_traits::Signed::is_positive)
                    && decides_with_fallback(facts, base, Predicate::nonnegative)
            }
            (symrs::math::REAL_POWER_DOMAIN_PREDICATE, [base, exponent]) => {
                let real_exp = exponent.as_rational().is_some()
                    || symrs::complex_im(&exponent.without_conditions(), Some(facts))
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

pub(crate) struct SolveAssumptions {
    environment: Environment,
    declarations: BTreeSet<DomainCondition>,
}

impl SolveAssumptions {
    pub(crate) fn new<'a>(
        expressions: impl IntoIterator<Item = &'a Expr> + Clone,
    ) -> PyResult<Self> {
        Ok(Self {
            environment: Environment::new(None, expressions.clone())?,
            declarations: expressions
                .into_iter()
                .flat_map(Expr::domain_conditions)
                .filter(|condition| is_declaration(condition))
                .cloned()
                .collect(),
        })
    }

    pub(crate) fn simplify_candidate(
        &self,
        variable: &Symbol,
        value: Expr,
    ) -> PyResult<Option<Expr>> {
        if self.declarations.is_empty() {
            return Ok(Some(value));
        }
        let simplified = symrs::simplify_full(&value, Some(&self.environment.inner));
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

    fn candidate_property(&self, property: &str, value: &Expr) -> PyResult<PredicateDecision> {
        let decision = self.environment.decide_unary(property, value)?;
        if property != "real" || decision != PredicateDecision::Unknown {
            return Ok(decision);
        }
        let imaginary = symrs::complex_im(value, Some(&self.environment.inner));
        Ok(symrs::exact_equal(&imaginary, &Expr::integer(0)))
    }

    pub(crate) fn accepts_real_root(
        &self,
        variable: &Symbol,
        sign: impl FnOnce() -> PyResult<std::cmp::Ordering>,
    ) -> PyResult<bool> {
        let Some(flags) = self.environment.declarations.get(variable.name()) else {
            return Ok(true);
        };
        let sign = if flags
            .keys()
            .any(|name| !matches!(name.as_str(), "real" | "integer"))
        {
            use std::cmp::Ordering::{Equal, Greater, Less};
            Some(Expr::integer(match sign()? {
                Less => -1,
                Equal => 0,
                Greater => 1,
            }))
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
        decide: impl Fn(&str) -> PyResult<PredicateDecision>,
    ) -> PyResult<bool> {
        if let Some(flags) = self.environment.declarations.get(variable.name()) {
            if declared_real(flags) == Some(true) && decide("real")? == PredicateDecision::False {
                return Ok(false);
            }
            for (property, truth) in flags {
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
pub(crate) fn parameter_assumptions(expr: &Expr, excluded: &Symbol) -> PyResult<Assumptions> {
    let stripped = strip_symbol_declarations_for(expr, excluded);
    Ok(Environment::new(None, [&stripped])?.inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::math::real_power;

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
        Python::initialize();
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
}
