use std::{cell::RefCell, sync::LazyLock};

use num_traits::Signed;
use symrs_core::{
    Expr, ExprError, ExprView, Symbol,
    conditional_matching::match_conditional,
    pattern::{AttributeMap, Bindings, ExprHead, HeadAttributes, MatchError, MatchLimits, Pattern},
    rewrite::AlgebraicRewrite,
};

pub(crate) use dispatch::BoundRules;

/// Compile a named Rust pattern factory and guarded integration action into a
/// constant descriptor. Rank encodes DownValues specificity (more specific
/// rules have a higher rank). Opaque Rust conditions have no inferable rank.
/// The pattern factory and action can be function items or noncapturing closures.
#[macro_export]
macro_rules! integ_rule {
    ($name:literal, $rank:expr, $pattern:expr, $action:expr $(,)?) => {
        $crate::CompiledRule::new($name, $rank, $pattern, $action)
    };
}

/// One immutable descriptor. Matching and algebraic actions are ordinary Rust code.
#[derive(Clone, Copy, Debug)]
pub struct CompiledRule {
    name: &'static str,
    priority: i16,
    pattern: fn(&Symbol) -> Pattern,
    action: fn(&RuleInput<'_>) -> Option<RulePlan>,
}

impl CompiledRule {
    /// Constructs a descriptor; use [`integ_rule!`] for a rule declaration.
    pub const fn new(
        name: &'static str,
        priority: i16,
        pattern: fn(&Symbol) -> Pattern,
        action: fn(&RuleInput<'_>) -> Option<RulePlan>,
    ) -> Self {
        assert!(!name.is_empty(), "integration rule id must not be empty");
        Self {
            name,
            priority,
            pattern,
            action,
        }
    }

    pub(crate) const fn identity(self) -> (&'static str, i16) {
        (self.name, self.priority)
    }

    pub(crate) const EMPTY: Self = Self {
        name: "",
        priority: 0,
        pattern: |_| unreachable!(),
        action: |_| None,
    };

    pub(crate) fn bind(self, variable: &Symbol) -> BoundRule {
        BoundRule {
            rule: self,
            pattern: (self.pattern)(variable),
        }
    }
}

static ATTRIBUTES: LazyLock<AttributeMap> = LazyLock::new(|| {
    let ac = HeadAttributes {
        associative: true,
        commutative: true,
        implicit_suffix: vec![],
    };
    AttributeMap::from([
        (ExprHead::Add, ac.clone()),
        (ExprHead::Mul, ac),
        (
            ExprHead::Power,
            HeadAttributes {
                implicit_suffix: vec![Expr::integer(1)],
                ..HeadAttributes::default()
            },
        ),
    ])
});

pub(crate) struct BoundRule {
    rule: CompiledRule,
    pattern: Pattern,
}

impl BoundRule {
    pub(crate) fn identity(&self) -> (&'static str, i16) {
        self.rule.identity()
    }

    pub(crate) fn select(
        &self,
        expression: &Expr,
        variable: &Symbol,
        limits: MatchLimits,
    ) -> Result<Option<(Bindings, RulePlan)>, MatchError> {
        let plan = RefCell::new(None);
        let matched = match_conditional(
            &self.pattern,
            expression,
            &ATTRIBUTES,
            limits,
            &|bindings| {
                let input = RuleInput {
                    expression,
                    variable,
                    bindings,
                };
                let candidate = (self.rule.action)(&input);
                let accepted = candidate.is_some();
                *plan.borrow_mut() = candidate;
                accepted
            },
        )?;
        Ok(matched.map(|m| {
            (
                m.bindings,
                plan.into_inner().expect("accepted action supplied a plan"),
            )
        }))
    }
}

/// Expression and bindings supplied to one guarded action. Return `None` to
/// reject this binding, allowing other AC assignments before the next rule.
pub struct RuleInput<'a> {
    expression: &'a Expr,
    variable: &'a Symbol,
    bindings: &'a Bindings,
}

impl RuleInput<'_> {
    /// The expression currently being matched.
    pub fn expression(&self) -> &Expr {
        self.expression
    }
    /// The integration variable.
    pub fn variable(&self) -> &Symbol {
        self.variable
    }
    /// The integration variable as an expression, for building primitives.
    pub fn x(&self) -> Expr {
        Expr::symbol(self.variable.name())
    }

    /// Returns a binding declared by the rule pattern. Panics for undeclared names.
    pub fn binding(&self, name: &str) -> &Expr {
        &self.bindings[name]
    }

    /// True when `value` does not contain the integration variable.
    pub fn is_constant(&self, value: &Expr) -> bool {
        if value.children().is_empty() && value.domain_conditions().is_empty() {
            return value.as_symbol() != Some(self.variable);
        }
        !value.contains_symbol(self.variable)
    }
}

/// One rewrite: an explicit primitive plus weighted recursive integrals.
/// Only the driver executes requests; it enforces one shared recursion budget.
pub struct RulePlan {
    value: Expr,
    requests: Vec<(Expr, Expr)>,
}

impl RulePlan {
    /// A constant primitive with no recursive requests.
    pub fn new(value: Expr) -> Self {
        Self {
            value,
            requests: vec![],
        }
    }

    /// One recursive integral with unit weight and a zero constant term.
    pub fn integral(integrand: Expr) -> Self {
        Self::new(Expr::integer(0)).with_integral(Expr::integer(1), integrand)
    }

    /// Adds `weight * integral(integrand)`; zero weights are dropped.
    #[must_use]
    pub fn with_integral(mut self, weight: Expr, integrand: Expr) -> Self {
        let weight = weight.without_conditions();
        if !weight.is_zero() {
            self.requests.push((weight, integrand));
        }
        self
    }

    pub(crate) fn has_requests(&self) -> bool {
        !self.requests.is_empty()
    }

    pub(crate) fn resolve(&self, mut integrate: impl FnMut(&Expr) -> Expr) -> Expr {
        self.try_resolve::<std::convert::Infallible>(|input| Ok(integrate(input)))
            .unwrap()
    }

    pub(crate) fn try_resolve<E>(
        &self,
        mut integrate: impl FnMut(&Expr) -> Result<Expr, E>,
    ) -> Result<Expr, E> {
        if self.requests.is_empty() {
            return Ok(self.value.clone());
        }
        let resolved = self
            .requests
            .iter()
            .map(|(weight, integrand)| Ok(Expr::mul([weight.clone(), integrate(integrand)?])));
        std::iter::once(Ok(self.value.clone()))
            .chain(resolved)
            .sum()
    }
}

pub(crate) fn algebraic(expression: &Expr) -> Result<Expr, ExprError> {
    // A zero-pass algebraic rewrite selects the value-only expression without
    // rebuilding the tree or applying any ordering-dependent transformations.
    Ok(AlgebraicRewrite.simplify(expression, &[], 0)?.expression)
}

pub(crate) fn prepare_integrand(expression: &Expr) -> Result<Expr, ExprError> {
    let value = algebraic(expression)?;
    // Each recursive integral gets its own dispatch. Keep function arguments
    // intact, since compiled patterns can depend on their original spelling.
    let normalized = match value.view() {
        ExprView::Mul(factors) => normalize_product_reciprocals(factors),
        _ => normalize_reciprocal_power(&value),
    };
    normalized.as_ref().map_or(Ok(value), algebraic)
}

fn normalize_product_reciprocals(factors: &[Expr]) -> Option<Expr> {
    let mut rewritten = None;
    for (index, factor) in factors.iter().enumerate() {
        if let Some(normalized) = normalize_reciprocal_power(factor) {
            rewritten.get_or_insert_with(|| factors.to_vec())[index] = normalized;
        }
    }
    rewritten.map(Expr::mul)
}

fn normalize_reciprocal_power(expression: &Expr) -> Option<Expr> {
    let ExprView::Pow { base, exponent } = expression.view() else {
        return None;
    };
    if *exponent == (-1).into() {
        normalize_reciprocal(base)
    } else {
        None
    }
}

fn normalize_reciprocal(expression: &Expr) -> Option<Expr> {
    match expression.view() {
        // Negating a positive exponent preserves parity and adds precisely the
        // nonzero restriction imposed by the outer reciprocal.
        ExprView::Pow { base, exponent } if exponent.is_positive() => {
            Expr::pow(base.clone(), -exponent).ok()
        }
        ExprView::RationalPow { base, exponent } if exponent.is_positive() => {
            Expr::pow_rational(base.clone(), -exponent).ok()
        }
        ExprView::Mul(factors) => {
            let reciprocals = factors
                .iter()
                .map(|factor| {
                    normalize_reciprocal(factor).or_else(|| Expr::pow(factor.clone(), -1).ok())
                })
                .collect::<Option<Vec<_>>>()?;
            Some(Expr::mul(reciprocals))
        }
        _ => None,
    }
}

mod dispatch {
    use std::collections::BTreeMap;

    use num_traits::One;
    use symrs_core::{
        Expr, ExprView,
        pattern::{ExprHead, Pattern},
    };

    use super::BoundRule;

    pub(crate) struct BoundRules {
        ordered: Vec<BoundRule>,
        index: Option<Vec<HeadIndex>>,
    }

    impl BoundRules {
        pub(crate) fn new(ordered: Vec<BoundRule>, index_heads: bool) -> Self {
            let index = index_heads.then(|| ordered.chunks(BLOCK).map(HeadIndex::new).collect());
            Self { ordered, index }
        }

        pub(crate) fn candidates<'a>(
            &'a self,
            expression: &'a Expr,
        ) -> impl Iterator<Item = &'a BoundRule> {
            let indexed =
                self.index
                    .iter()
                    .flatten()
                    .enumerate()
                    .flat_map(move |(block, index)| {
                        let mut active = index.active(expression);
                        std::iter::from_fn(move || {
                            if active == 0 {
                                return None;
                            }
                            let position = active.trailing_zeros() as usize;
                            active &= active - 1;
                            Some(&self.ordered[block * BLOCK + position])
                        })
                    });
            self.ordered
                .iter()
                .take(if self.index.is_none() {
                    self.ordered.len()
                } else {
                    0
                })
                .chain(indexed)
        }
    }

    const BLOCK: usize = u64::BITS as usize;

    #[derive(Default)]
    struct HeadIndex {
        fallback: u64,
        functions: BTreeMap<String, u64>,
        roots: [u64; Root::COUNT],
    }

    impl HeadIndex {
        fn new(rules: &[BoundRule]) -> Self {
            let mut index = Self::default();
            for (i, rule) in rules.iter().enumerate() {
                let mask = 1 << i;
                let roots = possible_roots(&rule.pattern);
                for (root, entries) in index.roots.iter_mut().enumerate() {
                    if roots & (1 << root) != 0 {
                        *entries |= mask;
                    }
                }
                if let Some(name) = necessary_head(&rule.pattern) {
                    *index.functions.entry(name.into()).or_default() |= mask;
                } else {
                    index.fallback |= mask;
                }
            }
            index
        }

        fn active(&self, expression: &Expr) -> u64 {
            let roots = self.roots[Root::of(expression) as usize];
            let mut mask = self.fallback;
            if roots & !mask != 0 {
                visit_surface(expression, &mut |head| {
                    mask |= self.functions.get(head).copied().unwrap_or(0)
                });
            }
            mask & roots
        }
    }

    #[derive(Clone, Copy)]
    enum Root {
        Sum,
        Product,
        Call,
        Power,
        Atom,
    }

    impl Root {
        const COUNT: usize = Self::Atom as usize + 1;
        const ALL: u8 = (1 << Self::COUNT) - 1;

        fn of(expression: &Expr) -> Self {
            match expression.view() {
                ExprView::Add(_) => Self::Sum,
                ExprView::Mul(_) => Self::Product,
                ExprView::Function { .. } => Self::Call,
                ExprView::Pow { .. } | ExprView::RationalPow { .. } => Self::Power,
                ExprView::Rational(_) | ExprView::Symbol(_) => Self::Atom,
            }
        }

        const fn bit(self) -> u8 {
            1 << self as usize
        }
    }

    fn possible_roots(pattern: &Pattern) -> u8 {
        match pattern {
            Pattern::Capture { pattern, .. } => possible_roots(pattern),
            Pattern::Literal(expression) => Root::of(expression).bit(),
            Pattern::Alt(choices) => choices
                .iter()
                .fold(0, |roots, choice| roots | possible_roots(choice)),
            Pattern::Blank { head: Some(head) } => match head {
                ExprHead::Add => Root::Sum.bit(),
                ExprHead::Mul => Root::Product.bit(),
                ExprHead::Function(_) => Root::Call.bit(),
                ExprHead::Power => Root::Power.bit() | Root::Call.bit(),
                ExprHead::Integer | ExprHead::Rational | ExprHead::Number | ExprHead::Symbol => {
                    Root::Atom.bit()
                }
            },
            Pattern::Node {
                head: ExprHead::Function(_),
                ..
            } => Root::Call.bit(),
            Pattern::Node {
                head: ExprHead::Power,
                args,
            } => {
                // Unary exp(u) and symbolic Power(a,b) are also viewed as powers.
                let intrinsic = Root::Power.bit() | Root::Call.bit();
                match args.as_slice() {
                    [_, Pattern::Literal(n)] if !n.as_rational().is_some_and(One::is_one) => {
                        intrinsic
                    }
                    [base, _] => intrinsic | possible_roots(base),
                    _ => Root::ALL,
                }
            }
            Pattern::Node { head, args } if matches!(head, ExprHead::Add | ExprHead::Mul) => {
                let root = if matches!(head, ExprHead::Add) {
                    Root::Sum
                } else {
                    Root::Product
                };
                let mut required = args
                    .iter()
                    .filter(|arg| !matches!(arg, Pattern::Optional { .. } | Pattern::SeqZero(_)));
                match (required.next(), required.next()) {
                    (None, _) => Root::ALL,
                    (Some(single), None) => root.bit() | possible_roots(single),
                    _ => root.bit(),
                }
            }
            _ => Root::ALL,
        }
    }

    // The matcher presents Add/Mul as associative singletons and may omit a
    // power exponent. None of those coercions can create a named function,
    // except the synthetic E base of exp(u), which is never used as a key.
    fn necessary_head(pattern: &Pattern) -> Option<&str> {
        match pattern {
            Pattern::Capture { pattern, .. } => necessary_head(pattern),
            Pattern::Alt(choices) => {
                let (first, rest) = choices.split_first()?;
                let head = necessary_head(first)?;
                rest.iter()
                    .all(|choice| necessary_head(choice) == Some(head))
                    .then_some(head)
            }
            Pattern::Node {
                head: ExprHead::Add | ExprHead::Mul,
                args,
            } => args.iter().find_map(necessary_head),
            Pattern::Node {
                head: ExprHead::Power,
                args,
            } => args.first().and_then(necessary_head),
            Pattern::Node {
                head: ExprHead::Function(name),
                ..
            }
            | Pattern::Blank {
                head: Some(ExprHead::Function(name)),
            } if name != "E" => Some(name),
            _ => None,
        }
    }

    fn visit_surface(expression: &Expr, visitor: &mut impl FnMut(&str)) {
        match expression.view() {
            ExprView::Add(args) | ExprView::Mul(args) => {
                for arg in args {
                    visit_surface(arg, visitor);
                }
            }
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                visit_surface(base, visitor)
            }
            ExprView::Function { function, args } => {
                visitor(function.name());
                if function.name() == "Power"
                    && let [base, _] = args
                {
                    visit_surface(base, visitor);
                }
            }
            ExprView::Rational(_) | ExprView::Symbol(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reciprocal_normalization_does_not_cancel_negative_inner_powers() {
        let x = Expr::symbol("x");
        let reciprocal = Expr::pow(x, -1).unwrap();
        let integrand = Expr::pow(reciprocal, -1).unwrap();
        assert_eq!(
            prepare_integrand(&integrand).unwrap(),
            algebraic(&integrand).unwrap(),
        );
    }

    #[test]
    fn reciprocal_normalization_preserves_function_argument_syntax() {
        let x = Expr::symbol("x");
        let nested = Expr::pow(Expr::pow(x, 2).unwrap(), -1).unwrap();
        let integrand = Expr::apply("f", [nested]);
        assert_eq!(
            prepare_integrand(&integrand).unwrap(),
            algebraic(&integrand).unwrap(),
        );
    }
}
