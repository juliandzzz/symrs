//! Opt-in acyclic equality search for local transcendental identities.

use std::collections::HashMap;

use num_traits::{One, Signed};
use symrs_core::{Cancelled, TryFold, WorkGuard, check_cancelled};
use thiserror::Error;

use super::full_simplification::combine_exponential_node;
use super::log_simplification::{cancel_exp_log, combine_log_sum};
use super::rebuild_with_children;
use super::trig_identity::{
    canonical_trig_head, exact_wave, harmonic_alternative, is_trig_atom, unary_function,
};
use crate::math::PredicateDecision;
use crate::simplification::{SimplificationError, expand_polynomial_preserving_domain};
use crate::transform::TransformLimits;
use crate::{Assumptions, Expr, ExprView, Predicate};

/// Inclusive limits on search beyond the input value DAG.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AegraphLimits {
    /// Number of distinct alternatives joined to their local classes.
    pub max_unions: usize,
    /// Number of distinct new value nodes, including unselected alternatives.
    pub max_node_growth: usize,
}

impl AegraphLimits {
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_unions: usize::MAX,
            max_node_growth: usize::MAX,
        }
    }

    #[must_use]
    pub const fn with_max_unions(mut self, value: usize) -> Self {
        self.max_unions = value;
        self
    }

    #[must_use]
    pub const fn with_max_node_growth(mut self, value: usize) -> Self {
        self.max_node_growth = value;
        self
    }
}

impl Default for AegraphLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// Search failures never expose a partially explored result.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum AegraphError {
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error("acyclic e-graph exceeded the union limit ({limit})")]
    UnionLimit { limit: usize },
    #[error("acyclic e-graph exceeded the node growth limit ({limit})")]
    NodeGrowthLimit { limit: usize },
    #[error(transparent)]
    Polynomial(#[from] SimplificationError),
}

/// Extracted value and search accounting, excluding guard operands.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct AegraphResult {
    pub expression: Expr,
    pub cost_before: usize,
    pub cost_after: usize,
    pub unions: usize,
    pub node_growth: usize,
}

/// Selects a cheapest representative among locally explored equalities.
///
/// Arithmetic uses canonical `Expr` constructors, never permutations, regroupings
/// or arbitrary distributivity. Polynomial islands are normalized outside the
/// search. A sum can see the harmonic forms of its children even when they cost
/// more individually. No reverse expansion or global saturation is attempted.
///
/// Cost counts value occurrences (five units per function, one otherwise),
/// saturating at `usize::MAX`. Equal costs favor the first candidate, starting
/// with the input. Stored domain restrictions survive; branch-sensitive rules
/// require proofs from `assumptions`. The result is relative to those facts.
///
/// # Errors
/// Returns [`AegraphError`] on cancellation, exhaustion of a caller-supplied
/// budget or failure in polynomial normalization.
pub fn simplify_aegraph(
    expression: &Expr,
    assumptions: &Assumptions,
    limits: AegraphLimits,
) -> Result<AegraphResult, AegraphError> {
    let mut values = Values::default();
    let cost_before = values.try_fold(expression)?.cost;
    values.growth = WorkGuard::with_limit(Some(limits.max_node_growth));
    let mut graph = Aegraph {
        assumptions,
        values,
        classes: HashMap::new(),
        unions: WorkGuard::with_limit(Some(limits.max_unions)),
    };
    graph.try_fold(expression)?;
    check_cancelled()?;
    let best = graph.classes[expression].best();
    let cost_after = graph.values.index[best].cost;
    Ok(AegraphResult {
        expression: best.clone(),
        cost_before,
        cost_after,
        unions: graph.unions.used(),
        node_growth: graph.values.growth.used(),
    })
}

// A class stores immutable Expr snapshots, not redirects to mutable classes.
// Each snapshot embeds already built children. In particular x and log(exp(x))
// can be joined without making x point back to its own parent.
struct EClass {
    members: Vec<Expr>,
    cheapest: usize,
    harmonic: Option<usize>,
}

impl EClass {
    fn new(source: &Expr) -> Self {
        Self {
            members: vec![source.clone()],
            cheapest: 0,
            harmonic: None,
        }
    }

    fn best(&self) -> &Expr {
        &self.members[self.cheapest]
    }

    fn harmonic_or_best(&self) -> &Expr {
        &self.members[self.harmonic.unwrap_or(self.cheapest)]
    }
}

struct Aegraph<'a> {
    assumptions: &'a Assumptions,
    values: Values,
    classes: HashMap<Expr, EClass>,
    unions: WorkGuard,
}

impl TryFold for Aegraph<'_> {
    type Output = ();
    type Error = AegraphError;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<()>, AegraphError> {
        if self.classes.contains_key(node) {
            return Ok(Some(()));
        }
        let info = self.values.index[node];
        if !info.polynomial {
            return Ok(None);
        }
        let mut class = EClass::new(node);
        if info.factored {
            let canonical = canonical_polynomial(node, info.cost)?;
            if canonical != *node && self.values.try_fold(&canonical)?.cost <= info.cost {
                class = EClass::new(&canonical);
            }
        }
        self.classes.insert(node.clone(), class);
        Ok(Some(()))
    }

    fn fold(&mut self, node: &Expr, _: Vec<()>) -> Result<(), AegraphError> {
        let mut class = EClass::new(node);
        if let Some(rebuilt) = rebuild_with_children(node, |child| self.classes[child].best()) {
            self.union(&mut class, rebuilt.clone())?;
            self.local_equalities(&mut class, &rebuilt)?;
        }
        if let ExprView::Add(terms) = node.view()
            && terms
                .iter()
                .any(|term| self.classes[term].harmonic.is_some())
        {
            // Project coherent sets of waves, not the Cartesian product of classes.
            let sum = Expr::add(
                terms
                    .iter()
                    .map(|term| self.classes[term].harmonic_or_best().clone()),
            );
            self.join_sum(&mut class, sum)?;
            if let Some(paired) = self.paired_projection(terms)? {
                self.join_sum(&mut class, paired)?;
            }
        }
        self.classes.insert(node.clone(), class);
        Ok(())
    }
}

impl Aegraph<'_> {
    fn local_equalities(&mut self, class: &mut EClass, node: &Expr) -> Result<(), AegraphError> {
        let candidate = match node.view() {
            ExprView::Add(_) => combine_log_sum(node, |arg| self.positive_real(arg)),
            ExprView::Function {
                function,
                args: [argument],
            } => {
                let head = function.name();
                exact_wave(head, argument)
                    .or_else(|| cancel_exp_log(node, |arg| self.positive_real(arg)))
                    .or_else(|| inverse(head, argument, self.assumptions))
                    .or_else(|| combine_exponential_node(node))
            }
            ExprView::Pow { .. } | ExprView::Mul(_) => combine_exponential_node(node),
            _ => None,
        };
        if let Some(value) = candidate {
            self.union(class, value)?;
        }
        if let Some(harmonic) = harmonic_alternative(node) {
            class.harmonic = Some(self.union(class, harmonic)?);
        }
        Ok(())
    }

    // A frequency occurring twice can cancel. Preserve unrelated products in a
    // second projection without enumerating subsets of the sum or AC matches.
    fn paired_projection(&self, terms: &[Expr]) -> Result<Option<Expr>, Cancelled> {
        let mut frequencies = HashMap::new();
        let mut paired = vec![false; terms.len()];
        for (i, term) in terms.iter().enumerate() {
            check_cancelled()?;
            let projected = self.classes[term].harmonic_or_best();
            let waves = match projected.view() {
                ExprView::Add(waves) => waves,
                _ => std::slice::from_ref(projected),
            };
            for wave in waves {
                let base = match wave.view() {
                    ExprView::Mul([weight, base]) if weight.as_rational().is_some() => base,
                    _ => wave,
                };
                if is_trig_atom(base)
                    && let Some(other) = frequencies.insert(base, i)
                {
                    paired[i] = true;
                    paired[other] = true;
                }
            }
        }
        if !paired.contains(&true) || !paired.contains(&false) {
            return Ok(None);
        }
        Ok(Some(Expr::add(terms.iter().zip(paired).map(
            |(term, paired)| {
                let class = &self.classes[term];
                if paired {
                    class.harmonic_or_best()
                } else {
                    class.best()
                }
                .clone()
            },
        ))))
    }

    fn join_sum(&mut self, class: &mut EClass, sum: Expr) -> Result<(), AegraphError> {
        let combined = combine_log_sum(&sum, |arg| self.positive_real(arg));
        self.union(class, sum)?;
        if let Some(value) = combined {
            self.union(class, value)?;
        }
        Ok(())
    }

    fn positive_real(&self, argument: &Expr) -> bool {
        let value = argument.without_conditions();
        self.assumptions.decide(&Predicate::Real(value.clone())) == PredicateDecision::True
            && self.assumptions.decide(&Predicate::positive(value)) == PredicateDecision::True
    }

    fn union(&mut self, class: &mut EClass, value: Expr) -> Result<usize, AegraphError> {
        let source = &class.members[0];
        let value = value.with_conditions(source.domain_conditions().iter().cloned());
        if let Some(index) = class.members.iter().position(|old| *old == value) {
            return Ok(index);
        }
        self.unions
            .tick()
            .map_err(|error| error.into_error(|limit| AegraphError::UnionLimit { limit }))?;
        let cost = self.values.try_fold(&value)?.cost;
        let index = class.members.len();
        if cost < self.values.index[class.best()].cost {
            class.cheapest = index;
        }
        class.members.push(value);
        Ok(index)
    }
}

// Index the source once before enabling the growth meter. A candidate fold
// stops as soon as it reaches an interned child, including a rejected variant.
#[derive(Default)]
struct Values {
    index: HashMap<Expr, ValueInfo>,
    growth: WorkGuard,
}

#[derive(Clone, Copy)]
struct ValueInfo {
    cost: usize,
    polynomial: bool,
    factored: bool,
}

impl TryFold for Values {
    type Output = ValueInfo;
    type Error = AegraphError;

    fn shortcut(&mut self, node: &Expr) -> Result<Option<ValueInfo>, AegraphError> {
        Ok(self.index.get(node).copied())
    }

    fn fold(&mut self, node: &Expr, children: Vec<ValueInfo>) -> Result<ValueInfo, AegraphError> {
        self.growth
            .tick()
            .map_err(|error| error.into_error(|limit| AegraphError::NodeGrowthLimit { limit }))?;
        let head_cost: usize = if matches!(node.view(), ExprView::Function { .. }) {
            5
        } else {
            1
        };
        let cost = children
            .iter()
            .fold(head_cost, |sum, child| sum.saturating_add(child.cost));
        let polynomial = match node.view() {
            ExprView::Function { .. } | ExprView::RationalPow { .. } => false,
            ExprView::Pow { exponent, .. } => !exponent.is_negative() && children[0].polynomial,
            _ => children.iter().all(|child| child.polynomial),
        };
        let factored = polynomial
            && (children.iter().any(|child| child.factored)
                || matches!(node.view(), ExprView::Mul(_) | ExprView::Pow { .. })
                    && node
                        .children()
                        .iter()
                        .any(|child| matches!(child.view(), ExprView::Add(_))));
        let info = ValueInfo {
            cost,
            polynomial,
            factored,
        };
        self.index.insert(node.clone(), info);
        Ok(info)
    }
}

fn canonical_polynomial(node: &Expr, cost: usize) -> Result<Expr, AegraphError> {
    // A compact power is not a request for its multinomial expansion. Admit
    // polynomial lowering only within the value size of the island itself.
    let limits = TransformLimits::unbounded().with_max_polynomial_terms(cost as u64);
    match expand_polynomial_preserving_domain(node, limits) {
        Ok(value) => Ok(value),
        Err(SimplificationError::ResourceLimited(_)) => Ok(node.clone()),
        Err(error) => {
            check_cancelled()?;
            Err(error.into())
        }
    }
}

fn inverse(head: &str, argument: &Expr, assumptions: &Assumptions) -> Option<Expr> {
    if matches!(head, "log" | "Log") && argument.as_rational().is_some_and(One::is_one) {
        return Some(Expr::integer(0));
    }
    let (inner, value) = unary_function(argument)?;
    let head = canonical_trig_head(head).unwrap_or(head);
    let inner = canonical_trig_head(inner).unwrap_or(inner);
    let proven = |predicate| assumptions.decide(&predicate) == PredicateDecision::True;
    let x = value.without_conditions();
    let valid = match (head, inner) {
        ("log" | "Log", "exp" | "Exp")
        | ("tan", "atan" | "arctan" | "ArcTan")
        | ("sinh", "asinh" | "arcsinh" | "ArcSinh")
        | ("asinh" | "arcsinh" | "ArcSinh", "sinh")
        | ("atanh" | "arctanh" | "ArcTanh", "tanh") => true,
        ("sin", "asin" | "arcsin" | "ArcSin") | ("cos", "acos" | "arccos" | "ArcCos") => proven(
            Predicate::nonnegative(Expr::integer(1) - Expr::pow(x, 2).ok()?),
        ),
        ("tanh", "atanh" | "arctanh" | "ArcTanh") => proven(Predicate::positive(
            Expr::integer(1) - Expr::pow(x, 2).ok()?,
        )),
        ("cosh", "acosh" | "arccosh" | "ArcCosh") => {
            proven(Predicate::nonnegative(x - Expr::integer(1)))
        }
        ("acosh" | "arccosh" | "ArcCosh", "cosh") => proven(Predicate::nonnegative(x)),
        _ => false,
    };
    (valid && proven(Predicate::Real(value.without_conditions()))).then(|| value.clone())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{DomainCondition, cos, exp, ln, sin};

    fn search(source: &Expr) -> AegraphResult {
        simplify_aegraph(source, &Assumptions::new(), AegraphLimits::default()).unwrap()
    }

    fn square(x: Expr) -> Expr {
        Expr::pow(x, 2).unwrap()
    }

    fn unit(x: &Expr) -> Expr {
        square(sin(x)) + square(cos(x))
    }

    #[test]
    fn local_double_angles_and_hyperbolic_identities_reduce_cost() {
        let x = Expr::symbol("x");
        let twice = Expr::integer(2) * x.clone();
        let sh = Expr::apply("sinh", [x.clone()]);
        let ch = Expr::apply("cosh", [x.clone()]);
        for (source, target) in [
            (unit(&x), Expr::integer(1)),
            (square(cos(&x)) - square(sin(&x)), cos(&twice)),
            (Expr::integer(2) * sin(&x) * cos(&x), sin(&twice)),
            (square(ch.clone()) - square(sh.clone()), Expr::integer(1)),
            (
                square(ch.clone()) + square(sh.clone()),
                Expr::apply("cosh", [twice.clone()]),
            ),
            (Expr::integer(2) * sh * ch, Expr::apply("sinh", [twice])),
        ] {
            let result = search(&source);
            assert_eq!(result.expression, target, "input {source}");
            assert!(result.cost_after < result.cost_before);
        }
    }

    #[test]
    fn sum_sees_costlier_product_forms_without_expanding_standalone_waves() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let product = sin(&x) * sin(&y);
        let result = search(&product);
        assert_eq!(result.expression, product);
        assert!(result.unions > 0 && result.node_growth > 0);
        let guard = DomainCondition::NonZero(y.clone());
        let source = (product + cos(&x) * cos(&y)).with_domain_condition(guard.clone());
        let result = search(&source);
        assert_eq!(
            result.expression,
            cos(x.clone() - y.clone()).with_domain_condition(guard)
        );
        assert!(result.cost_after < result.cost_before);
        let mixed = sin(&x) * cos(&y) + sin(&y) * cos(&x);
        assert_eq!(search(&mixed).expression, sin(x + y));
    }

    #[test]
    fn mixed_sum_preserves_unpaired_squares_and_mixed_case_heads() {
        let x = Expr::symbol("x");
        let background = Expr::add((0..32).map(|i| square(sin(Expr::symbol(format!("y{i}"))))));
        let source = square(Expr::apply("Sin", [x.clone()])) + square(cos(&x)) + background.clone();
        let result = search(&source);
        assert_eq!(result.expression, Expr::integer(1) + background);
        assert!(result.cost_after < result.cost_before);
    }

    #[test]
    fn exponentials_compose_with_guarded_logarithms_and_keep_restrictions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let product = exp(&x) * exp(&y);
        assert_eq!(search(&product).expression, exp(x.clone() + y.clone()));
        let guard = DomainCondition::predicate("example::source", [y.clone()]);
        let logs = (ln(&x) + ln(&y)).with_domain_condition(guard.clone());
        let mut facts = Assumptions::new();
        facts.assume(Predicate::positive(x.clone()), true).unwrap();
        let run = |node: &Expr, facts: &Assumptions| {
            simplify_aegraph(node, facts, AegraphLimits::default())
                .unwrap()
                .expression
        };
        assert_eq!(run(&logs, &facts), logs);
        facts.assume(Predicate::positive(y.clone()), true).unwrap();
        let argument = x.clone() * y.clone();
        assert_eq!(
            run(&logs, &facts),
            ln(&argument).with_domain_condition(guard.clone())
        );
        assert_eq!(
            run(&exp(&logs), &facts),
            argument.with_domain_condition(guard)
        );
        assert_eq!(run(&ln(&product), &facts), x + y);
    }

    #[test]
    fn inverse_rules_refuse_unknown_complex_and_out_of_branch_arguments() {
        let z = Expr::symbol("z");
        let w = Expr::symbol("w");
        let unconstrained = [
            exp(ln(&z)),
            ln(exp(&z)),
            ln(exp(&z)) + ln(exp(&w)),
            Expr::apply("asin", [sin(&z)]),
            sin(Expr::apply("asin", [Expr::integer(2)])),
            Expr::apply("acosh", [Expr::apply("cosh", [Expr::integer(-2)])]),
        ];
        for source in unconstrained {
            assert_eq!(search(&source).expression, source);
        }
        let mut real = Assumptions::new();
        real.assume(Predicate::Real(z.clone()), true).unwrap();
        for source in [
            ln(exp(&z)),
            Expr::apply("asinh", [Expr::apply("sinh", [z.clone()])]),
        ] {
            let result = simplify_aegraph(&source, &real, AegraphLimits::default()).unwrap();
            assert_eq!(result.expression, z);
        }
        let half = Expr::rational(1, 2).unwrap();
        assert_eq!(
            search(&sin(Expr::apply("ArcSin", [half.clone()]))).expression,
            half
        );
    }

    #[test]
    fn polynomial_islands_are_not_search_spaces() {
        let x = Expr::symbol("x");
        let one = Expr::integer(1);
        let factors = (x.clone() + one.clone()) * (x.clone() - one.clone());
        let expanded = square(x.clone()) - one.clone();
        let result = search(&factors);
        assert_eq!(result.expression, expanded);
        assert_eq!(result.unions, 0);
        let unit = square(sin(factors)) + square(cos(expanded));
        assert_eq!(search(&unit).expression, one);
        let huge = Expr::pow(x + Expr::integer(1), 1_000_000).unwrap();
        let result = search(&huge);
        assert_eq!(result.expression, huge);
        assert_eq!((result.unions, result.node_growth), (0, 0));
    }

    #[test]
    fn undefined_rebuild_does_not_replace_a_symbolic_denominator() {
        let reciprocal = Expr::pow(unit(&Expr::symbol("x")) - Expr::integer(1), -1).unwrap();
        assert_eq!(search(&reciprocal).expression, reciprocal);
    }

    #[test]
    fn budgets_are_inclusive_deterministic_and_interruptible() {
        let source = unit(&Expr::symbol("x"));
        let reference = search(&source);
        let limits = AegraphLimits::unbounded()
            .with_max_unions(reference.unions)
            .with_max_node_growth(reference.node_growth);
        let run = |limits| simplify_aegraph(&source, &Assumptions::new(), limits);
        assert_eq!(run(limits).unwrap(), reference);
        let limit = reference.unions - 1;
        assert_eq!(
            run(limits.with_max_unions(limit)),
            Err(AegraphError::UnionLimit { limit })
        );
        let limit = reference.node_growth - 1;
        assert_eq!(
            run(limits.with_max_node_growth(limit)),
            Err(AegraphError::NodeGrowthLimit { limit })
        );
        let cancelled = symrs_core::with_timeout(Duration::ZERO, || run(limits));
        assert!(matches!(cancelled, Err(AegraphError::Cancelled(_))));
    }

    #[test]
    fn shared_subgraphs_are_charged_once_even_under_many_parents() {
        let pair = unit(&Expr::symbol("x"));
        let single = search(&pair);
        let repeated = Expr::apply("samples", std::iter::repeat_n(pair, 4096));
        let result = search(&repeated);
        assert_eq!(
            result.expression,
            Expr::apply("samples", std::iter::repeat_n(Expr::integer(1), 4096))
        );
        assert_eq!(result.unions, single.unions + 1);
        assert_eq!(result.node_growth, single.node_growth + 1);
    }

    #[test]
    fn wide_fourier_sum_has_linear_search_growth() {
        for n in [32usize, 256, 1024] {
            let source = Expr::add((0..n).map(|i| unit(&Expr::symbol(format!("x{i}")))));
            let result = search(&source);
            assert_eq!(result.expression, Expr::integer(n));
            assert_eq!((result.cost_before, result.cost_after), (14 * n + 1, 1));
            assert!(result.unions <= 2 * n + 1);
            assert!(result.node_growth <= 10 * n);
        }
    }
}
