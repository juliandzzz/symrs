use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap},
};

use crate::expr::{DomainCondition, Expr, ExprError, ExprView};

use super::{SymbolAttribute, SymbolAttributes, SymbolRegistry};

/// Applies the attributes declared in `registry` to `expr`.
///
/// Registered names are rewritten to their canonical qualified names. Function
/// applications whose head declares [`SymbolAttribute::Flat`],
/// [`SymbolAttribute::Linear`], or a symmetry attribute are normalized:
/// nested calls are flattened, linear arguments are distributed and their
/// scalar factors extracted with exact rational arithmetic, and arguments are
/// sorted, signed, or cyclically rotated. Domain conditions on rewritten nodes
/// are preserved.
///
/// # Errors
/// Propagates construction errors from rebuilding power nodes. A canonicalized
/// expression has the same defined values as the input, so reconstructed powers
/// remain defined whenever the original was.
pub fn canonicalize_attributes(expr: &Expr, registry: &SymbolRegistry) -> Result<Expr, ExprError> {
    if registry.is_empty() {
        return Ok(expr.clone());
    }
    let mut canonicalizer = Canonicalizer {
        registry,
        changes: HashMap::new(),
        scalars: HashMap::new(),
    };
    Ok(canonicalizer
        .canonicalize(expr)?
        .unwrap_or_else(|| expr.clone()))
}

// Keep the source alive: linear expansion and carried conditions can introduce
// temporary nodes whose addresses must not be reused during this pass.
type SharedMemo<T> = HashMap<usize, (Expr, T)>;

struct Canonicalizer<'a> {
    registry: &'a SymbolRegistry,
    changes: SharedMemo<Option<Expr>>,
    scalars: SharedMemo<bool>,
}

impl Canonicalizer<'_> {
    // None means unchanged, including on a memo hit. Only changed branches rebuild.
    fn canonicalize(&mut self, expr: &Expr) -> Result<Option<Expr>, ExprError> {
        let shared = expr.shared_node_id();
        if let Some(id) = shared
            && let Some((_, change)) = self.changes.get(&id)
        {
            return Ok(change.clone());
        }

        let rebuilt = match expr.view() {
            ExprView::Rational(_) => None,
            ExprView::Symbol(symbol) => {
                let canonical = self.registry.canonical_name(symbol.name());
                (canonical.as_ref() != symbol.name()).then(|| Expr::symbol(canonical.as_ref()))
            }
            ExprView::Add(children) => self.canonicalize_slice(children)?.map(Expr::add),
            ExprView::Mul(children) => self.canonicalize_slice(children)?.map(Expr::mul),
            ExprView::Pow { base, exponent } => self
                .canonicalize(base)?
                .map(|base| Expr::pow(base, exponent.clone()))
                .transpose()?,
            ExprView::RationalPow { base, exponent } => self
                .canonicalize(base)?
                .map(|base| Expr::pow_rational(base, exponent.clone()))
                .transpose()?,
            ExprView::Function { function, args } => {
                self.canonicalize_function(function.name(), args)?
            }
        };

        let conditions = self.canonicalize_conditions(expr.domain_conditions())?;
        let change = match (rebuilt, conditions) {
            (None, None) => None,
            (node, Some(conditions)) => Some(
                node.unwrap_or_else(|| rebuild_without_conditions(expr))
                    .with_conditions(conditions),
            ),
            (Some(node), None) if expr.domain_conditions().is_empty() => Some(node),
            (Some(node), None) => {
                Some(node.with_conditions(expr.domain_conditions().iter().cloned()))
            }
        }
        .filter(|value| value != expr);
        if let Some(id) = shared {
            self.changes.insert(id, (expr.clone(), change.clone()));
        }
        Ok(change)
    }

    fn canonicalize_slice(&mut self, exprs: &[Expr]) -> Result<Option<Vec<Expr>>, ExprError> {
        let mut rebuilt: Option<Vec<Expr>> = None;
        for (index, expr) in exprs.iter().enumerate() {
            let next = self.canonicalize(expr)?;
            if let Some(out) = rebuilt.as_mut() {
                out.push(next.unwrap_or_else(|| expr.clone()));
            } else if let Some(owned) = next {
                let mut out = Vec::with_capacity(exprs.len());
                out.extend(exprs[..index].iter().cloned());
                out.push(owned);
                rebuilt = Some(out);
            }
        }
        Ok(rebuilt)
    }

    fn canonicalize_conditions(
        &mut self,
        conditions: &[DomainCondition],
    ) -> Result<Option<Vec<DomainCondition>>, ExprError> {
        if conditions.is_empty() {
            return Ok(None);
        }
        let mut rebuilt: Option<Vec<DomainCondition>> = None;
        for (index, condition) in conditions.iter().enumerate() {
            let changed = match condition {
                DomainCondition::NonZero(value) => {
                    self.canonicalize(value)?.map(DomainCondition::NonZero)
                }
                DomainCondition::Predicate { name, args } => self
                    .canonicalize_slice(args)?
                    .map(|new_args| DomainCondition::predicate(&**name, new_args)),
            };
            if let Some(out) = rebuilt.as_mut() {
                out.push(changed.unwrap_or_else(|| condition.clone()));
            } else if let Some(new_condition) = changed {
                let mut out = Vec::with_capacity(conditions.len());
                out.extend(conditions[..index].iter().cloned());
                out.push(new_condition);
                rebuilt = Some(out);
            }
        }
        Ok(rebuilt)
    }

    fn canonicalize_function(
        &mut self,
        name: &str,
        args: &[Expr],
    ) -> Result<Option<Expr>, ExprError> {
        let canonical_name = self.registry.canonical_name(name);
        let attributes = self.registry.attributes(name);
        if !attributes.has_structural() && canonical_name.as_ref() == name {
            return Ok(self
                .canonicalize_slice(args)?
                .map(|args| Expr::apply(name, args)));
        }
        let canonical_name = canonical_name.into_owned();

        let mut carried = Vec::new();
        let args = if attributes.contains(SymbolAttribute::Flat) {
            let flat = flatten(args.to_vec(), &canonical_name, self.registry, &mut carried);
            match self.canonicalize_slice(&flat)? {
                Some(new_args) => new_args,
                None => flat,
            }
        } else {
            match self.canonicalize_slice(args)? {
                Some(new_args) => new_args,
                None => args.to_vec(),
            }
        };

        let body = if attributes.contains(SymbolAttribute::Linear) {
            self.expand_linear(&canonical_name, args, attributes, &mut carried)
        } else {
            build_function(&canonical_name, args, attributes, &mut carried)
        };
        let result = match self.canonicalize_conditions(&carried)? {
            Some(new_carried) => body.with_conditions(new_carried),
            None if carried.is_empty() => body,
            None => body.with_conditions(carried),
        };
        Ok(Some(result))
    }

    fn expand_linear(
        &mut self,
        head: &str,
        args: Vec<Expr>,
        attributes: SymbolAttributes,
        carried: &mut Vec<DomainCondition>,
    ) -> Expr {
        let mut combinations: Vec<(Expr, Vec<Expr>)> = vec![(Expr::integer(1), Vec::new())];
        for arg in args {
            let terms = match arg.view() {
                ExprView::Add(children) => {
                    carried.extend(arg.domain_conditions().iter().cloned());
                    children.to_vec()
                }
                _ => vec![arg],
            };
            let capacity = combinations.len().saturating_mul(terms.len());
            let mut next = Vec::with_capacity(capacity);
            for (scalar, chosen) in combinations {
                for term in &terms {
                    let (term_scalar, term_value) = self.split_scalar(term, carried);
                    let mut next_args = chosen.clone();
                    next_args.push(term_value);
                    if attributes.contains(SymbolAttribute::Flat) {
                        next_args = flatten(next_args, head, self.registry, carried);
                    }
                    next.push((Expr::mul([scalar.clone(), term_scalar]), next_args));
                }
            }
            combinations = next;
        }

        let terms: Vec<Expr> = combinations
            .into_iter()
            .map(|(scalar, args)| {
                let function = build_function(head, args, attributes, carried);
                Expr::mul([scalar, function])
            })
            .collect();
        Expr::add(terms)
    }

    fn split_scalar(&mut self, term: &Expr, carried: &mut Vec<DomainCondition>) -> (Expr, Expr) {
        if let ExprView::Mul(factors) = term.view() {
            carried.extend(term.domain_conditions().iter().cloned());
            let mut scalar_factors = Vec::new();
            let mut value_factors = Vec::new();
            for factor in factors {
                if self.is_scalar_expr(factor) {
                    scalar_factors.push(factor.clone());
                } else {
                    value_factors.push(factor.clone());
                }
            }
            (Expr::mul(scalar_factors), Expr::mul(value_factors))
        } else if self.is_scalar_expr(term) {
            (term.clone(), Expr::integer(1))
        } else {
            (Expr::integer(1), term.clone())
        }
    }

    fn is_scalar_expr(&mut self, expr: &Expr) -> bool {
        let shared = expr.shared_node_id();
        if let Some(id) = shared
            && let Some((_, scalar)) = self.scalars.get(&id)
        {
            return *scalar;
        }
        let scalar = match expr.view() {
            ExprView::Rational(_) => true,
            ExprView::Symbol(symbol) => self
                .registry
                .attributes(symbol.name())
                .contains(SymbolAttribute::Scalar),
            ExprView::Add(children) | ExprView::Mul(children) => {
                children.iter().all(|child| self.is_scalar_expr(child))
            }
            ExprView::Pow { base, .. } | ExprView::RationalPow { base, .. } => {
                self.is_scalar_expr(base)
            }
            ExprView::Function { function, args } => {
                let builtin_constant =
                    args.is_empty() && matches!(function.name(), "E" | "Pi" | "I");
                builtin_constant
                    || self
                        .registry
                        .attributes(function.name())
                        .contains(SymbolAttribute::Scalar)
            }
        };
        if let Some(id) = shared {
            self.scalars.insert(id, (expr.clone(), scalar));
        }
        scalar
    }
}

fn flatten(
    args: Vec<Expr>,
    head: &str,
    registry: &SymbolRegistry,
    carried: &mut Vec<DomainCondition>,
) -> Vec<Expr> {
    let mut pending: Vec<Expr> = args.into_iter().rev().collect();
    let mut flattened = Vec::new();
    while let Some(arg) = pending.pop() {
        if let ExprView::Function {
            function,
            args: nested,
        } = arg.view()
            && registry.canonical_name(function.name()).as_ref() == head
        {
            carried.extend(arg.domain_conditions().iter().cloned());
            pending.extend(nested.iter().rev().cloned());
        } else {
            flattened.push(arg);
        }
    }
    flattened
}

fn build_function(
    head: &str,
    mut args: Vec<Expr>,
    attributes: SymbolAttributes,
    carried: &mut Vec<DomainCondition>,
) -> Expr {
    if attributes.contains(SymbolAttribute::Antisymmetric) {
        let negative = odd_permutation(&args);
        args.sort();
        let mut values = BTreeSet::new();
        let repeated = args
            .iter()
            .any(|arg| !values.insert(arg.strip_conditions_for_algebraic()));
        if repeated {
            for arg in &args {
                carried.extend(arg.domain_conditions().iter().cloned());
            }
            return Expr::integer(0);
        }
        let function = Expr::apply(head, args);
        return if negative {
            Expr::mul([Expr::integer(-1), function])
        } else {
            function
        };
    }
    if attributes.contains(SymbolAttribute::Symmetric) {
        args.sort();
    } else if attributes.contains(SymbolAttribute::Cyclesymmetric) {
        rotate_to_lexicographic_minimum(&mut args);
    }
    Expr::apply(head, args)
}

fn odd_permutation(args: &[Expr]) -> bool {
    let mut odd = false;
    for (index, left) in args.iter().enumerate() {
        for right in &args[index + 1..] {
            if left > right {
                odd = !odd;
            }
        }
    }
    odd
}

fn rotate_to_lexicographic_minimum(args: &mut [Expr]) {
    let count = args.len();
    if count <= 1 {
        return;
    }
    let mut best = 0;
    for offset in 1..count {
        if rotation_is_less(args, offset, best) {
            best = offset;
        }
    }
    args.rotate_left(best);
}

fn rotation_is_less(args: &[Expr], left: usize, right: usize) -> bool {
    let count = args.len();
    for index in 0..count {
        match args[(left + index) % count].cmp(&args[(right + index) % count]) {
            Ordering::Less => return true,
            Ordering::Greater => return false,
            Ordering::Equal => {}
        }
    }
    false
}

fn rebuild_without_conditions(expr: &Expr) -> Expr {
    match expr.view() {
        ExprView::Rational(value) => Expr::from_normalized_rational(value.clone()),
        ExprView::Symbol(symbol) => Expr::symbol(symbol),
        ExprView::Add(terms) => Expr::add(terms.iter().cloned()),
        ExprView::Mul(factors) => Expr::mul(factors.iter().cloned()),
        ExprView::Pow { base, exponent } => {
            Expr::pow(base.clone(), exponent.clone()).expect("existing power is valid")
        }
        ExprView::RationalPow { base, exponent } => {
            Expr::pow_rational(base.clone(), exponent.clone())
                .expect("existing rational power is valid")
        }
        ExprView::Function { function, args } => Expr::apply(function.name(), args.iter().cloned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DomainCondition, Expr, ExprView, SymbolAttribute};

    fn symbol(name: &str) -> Expr {
        Expr::symbol(name)
    }

    fn integer(value: i64) -> Expr {
        Expr::integer(value)
    }

    fn rational(numerator: i64, denominator: i64) -> Expr {
        Expr::rational(numerator, denominator).unwrap()
    }

    fn function(name: &str, args: impl IntoIterator<Item = Expr>) -> Expr {
        Expr::apply(name, args)
    }

    fn guard(name: &str) -> DomainCondition {
        DomainCondition::NonZero(symbol(name))
    }

    fn attribute_registry() -> SymbolRegistry {
        let mut registry = SymbolRegistry::default();
        registry
            .register("fs", SymbolAttribute::Symmetric)
            .register("fa", SymbolAttribute::Antisymmetric)
            .register("fc", SymbolAttribute::Cyclesymmetric)
            .register("flat", SymbolAttribute::Flat)
            .register("dot", [SymbolAttribute::Symmetric, SymbolAttribute::Linear])
            .register("a", SymbolAttribute::Scalar)
            .register("b", SymbolAttribute::Scalar);
        registry
    }

    fn canonicalize(expr: &Expr, registry: &SymbolRegistry) -> Expr {
        canonicalize_attributes(expr, registry).unwrap()
    }

    #[test]
    fn an_empty_registry_is_a_structural_no_op() {
        let expr =
            function("f", [integer(3), integer(2), integer(1)]).with_domain_condition(guard("x"));
        let result = canonicalize(&expr, &SymbolRegistry::default());
        assert_eq!(result, expr);
        assert!(result.shares_value_node(&expr));
    }

    #[test]
    fn shared_values_and_guards_reuse_the_same_canonical_node() {
        let mut registry = attribute_registry();
        let mut dag = symbol("raw");
        for _ in 0..30 {
            dag = function("pair", [dag.clone(), dag]);
        }
        let input =
            function("outer", [dag.clone()]).with_domain_condition(DomainCondition::NonZero(dag));
        assert!(canonicalize(&input, &registry).shares_value_node(&input));

        registry.alias("raw", "x");
        let result = canonicalize(&input, &registry);
        let [DomainCondition::NonZero(guard)] = result.domain_conditions() else {
            panic!("expected one nonzero guard");
        };
        assert!(guard.shares_value_node(&result.children()[0]));
        assert_eq!(result.node_count(), 32);
        assert_eq!(result.free_symbols_iter().next().unwrap().name(), "x");
    }

    #[test]
    fn linear_scalar_extraction_visits_shared_arithmetic_once() {
        let mut scalar = symbol("a");
        for _ in 0..30 {
            scalar = Expr::add([
                Expr::pow(scalar.clone(), 2).unwrap(),
                Expr::pow(scalar, 3).unwrap(),
            ]);
        }
        let arg = Expr::pow(scalar, 2).unwrap();
        let input = function("dot", [arg.clone()]);
        let expected = Expr::mul([arg, function("dot", [integer(1)])]);
        assert!(canonicalize(&input, &attribute_registry()) == expected);
    }

    #[test]
    fn unrelated_metadata_leaves_expressions_structurally_unchanged() {
        let mut registry = SymbolRegistry::default();
        registry.register("unrelated", SymbolAttribute::Symmetric);
        let x = symbol("x");
        let expr = Expr::add([
            Expr::mul([
                integer(2),
                Expr::pow(x.clone(), -1).expect("negative power"),
            ]),
            function("g", [Expr::arctanh(x)]),
        ]);
        let result = canonicalize(&expr, &registry);
        assert_eq!(result, expr);
        assert!(result.shares_value_node(&expr));
    }

    #[test]
    fn unknown_names_in_a_nonempty_registry_are_unchanged() {
        let registry = attribute_registry();
        let expr = function("unknown", [integer(3), integer(2), integer(1)]);
        let result = canonicalize(&expr, &registry);
        assert_eq!(result, expr);
        assert!(result.shares_value_node(&expr));
    }

    #[test]
    fn symmetric_functions_sort_their_arguments() {
        let registry = attribute_registry();
        let expr = function("fs", [integer(3), integer(2), integer(1)]);
        assert_eq!(
            canonicalize(&expr, &registry),
            function("fs", [integer(1), integer(2), integer(3)])
        );
    }

    #[test]
    fn antisymmetric_functions_sort_and_track_permutation_sign() {
        let registry = attribute_registry();
        let swapped = function("fa", [integer(2), integer(1)]);
        assert_eq!(
            canonicalize(&swapped, &registry),
            -function("fa", [integer(1), integer(2)])
        );

        let rotated = function("fa", [integer(3), integer(2), integer(1)]);
        assert_eq!(
            canonicalize(&rotated, &registry),
            -function("fa", [integer(1), integer(2), integer(3)])
        );

        let repeated = function("fa", [symbol("x"), symbol("x")]);
        assert_eq!(canonicalize(&repeated, &registry), integer(0));
    }

    #[test]
    fn antisymmetric_repeated_values_with_distinct_guards_vanish_and_keep_guards() {
        let mut registry = SymbolRegistry::default();
        registry.register("fa", SymbolAttribute::Antisymmetric);
        let x = symbol("x");
        let left = x.clone().with_domain_condition(guard("p"));
        let right = x.with_domain_condition(guard("q"));
        let expr = function("fa", [left, right]);
        let result = canonicalize(&expr, &registry);
        let expected = Expr::integer(0).with_conditions([guard("p"), guard("q")]);
        assert_eq!(result, expected);
    }

    #[test]
    fn cyclesymmetric_functions_choose_the_lexicographically_smallest_rotation() {
        let registry = attribute_registry();
        let expr = function("fc", [integer(2), integer(1), integer(3)]);
        assert_eq!(canonicalize(&expr, &registry).to_string(), "fc(1, 3, 2)");

        let already_minimal = function("fc", [integer(1), integer(3), integer(2)]);
        let result = canonicalize(&already_minimal, &registry);
        assert_eq!(result, already_minimal);
    }

    #[test]
    fn flat_functions_flatten_nested_calls_with_the_same_head() {
        let registry = attribute_registry();
        let nested = function(
            "flat",
            [integer(1), function("flat", [integer(2), integer(3)])],
        );
        assert_eq!(
            canonicalize(&nested, &registry).to_string(),
            "flat(1, 2, 3)"
        );
    }

    #[test]
    fn linear_functions_distribute_extract_rationals_and_sort_terms() {
        let registry = attribute_registry();
        let x = symbol("x");
        let y = symbol("y");
        let z = symbol("z");
        let first = Expr::add([Expr::mul([integer(3), x.clone()]), y.clone()]);
        let second = Expr::add([x.clone(), Expr::mul([integer(2), y.clone()]), z.clone()]);
        let expr = function("dot", [first, second]);
        let expected = Expr::add([
            Expr::mul([integer(2), function("dot", [y.clone(), y.clone()])]),
            Expr::mul([integer(3), function("dot", [x.clone(), x.clone()])]),
            Expr::mul([integer(3), function("dot", [x.clone(), z.clone()])]),
            Expr::mul([integer(7), function("dot", [x.clone(), y.clone()])]),
            function("dot", [y.clone(), z.clone()]),
        ]);
        assert_eq!(canonicalize(&expr, &registry), expected);

        let fractional = function(
            "dot",
            [
                Expr::add([Expr::mul([rational(1, 2), x.clone()]), y.clone()]),
                z.clone(),
            ],
        );
        let expected = Expr::add([
            Expr::mul([rational(1, 2), function("dot", [x.clone(), z.clone()])]),
            function("dot", [y.clone(), z.clone()]),
        ]);
        assert_eq!(canonicalize(&fractional, &registry), expected);
    }

    #[test]
    fn linear_functions_extract_scalar_symbols_and_scalar_products() {
        let registry = attribute_registry();
        let x = symbol("x");
        let y = symbol("y");
        let z = symbol("z");
        let a = symbol("a");

        let expr = function(
            "dot",
            [Expr::add([Expr::mul([a, x.clone()]), y.clone()]), z],
        );
        assert_eq!(
            canonicalize(&expr, &registry).to_string(),
            "a*dot(x, z) + dot(y, z)"
        );

        let scalar_sum = Expr::add([Expr::mul([symbol("a"), symbol("b")]), integer(1)]);
        let expected = Expr::mul([
            scalar_sum.clone(),
            function("dot", [x.clone(), symbol("z")]),
        ]);
        let nested = function("dot", [Expr::mul([scalar_sum, x]), symbol("z")]);
        assert_eq!(canonicalize(&nested, &registry), expected);
    }

    #[test]
    fn scalar_marked_function_heads_are_scalar_regardless_of_arguments() {
        let mut registry = attribute_registry();
        registry.register("norm", SymbolAttribute::Scalar);
        let expr = function(
            "dot",
            [
                Expr::mul([function("norm", [symbol("t")]), symbol("x")]),
                symbol("z"),
            ],
        );
        let expected = Expr::mul([
            function("dot", [symbol("x"), symbol("z")]),
            function("norm", [symbol("t")]),
        ]);
        assert_eq!(canonicalize(&expr, &registry), expected);
    }

    #[test]
    fn linear_functions_reduce_a_fully_scalar_argument_to_the_unit_argument() {
        let registry = attribute_registry();
        let expr = function("dot", [symbol("a"), symbol("z")]);
        assert_eq!(canonicalize(&expr, &registry).to_string(), "a*dot(1, z)");
    }

    #[test]
    fn flat_and_symmetric_attributes_compose() {
        let mut registry = SymbolRegistry::default();
        registry.register(
            "f",
            [
                SymbolAttribute::Flat,
                SymbolAttribute::Symmetric,
                SymbolAttribute::Linear,
            ],
        );
        let expr = function(
            "f",
            [function("f", [symbol("b"), symbol("a")]), symbol("c")],
        );
        assert_eq!(canonicalize(&expr, &registry).to_string(), "f(a, b, c)");
    }

    #[test]
    fn symmetry_preserves_conditions_on_the_rewritten_function() {
        let registry = attribute_registry();
        let expr = function("fs", [integer(2), integer(1)]).with_domain_condition(guard("g"));
        let result = canonicalize(&expr, &registry);
        assert_eq!(result.to_string(), "fs(1, 2) where nonzero(g)");
        assert_eq!(result.domain_conditions(), &[guard("g")]);
    }

    #[test]
    fn linear_distribution_preserves_conditions_from_sum_and_product_nodes() {
        let registry = attribute_registry();
        let x = symbol("x");
        let y = symbol("y");
        let z = symbol("z");

        let sum = Expr::add([x.clone(), y.clone()]).with_domain_condition(guard("sum_guard"));
        let distributed = function("dot", [sum, z.clone()]);
        let result = canonicalize(&distributed, &registry);
        assert_eq!(
            result.to_string(),
            "dot(x, z) + dot(y, z) where nonzero(sum_guard)"
        );
        assert!(result.domain_conditions().contains(&guard("sum_guard")));

        let product = Expr::mul([symbol("a"), x]).with_domain_condition(guard("product_guard"));
        let extracted = function("dot", [product, z]);
        let result = canonicalize(&extracted, &registry);
        assert_eq!(
            result.to_string(),
            "a*dot(x, z) where nonzero(product_guard)"
        );
        assert!(result.domain_conditions().contains(&guard("product_guard")));
    }

    #[test]
    fn flat_flattening_preserves_inner_function_conditions() {
        let registry = attribute_registry();
        let inner = function("flat", [symbol("x"), symbol("y")])
            .with_domain_condition(guard("inner_guard"));
        let expr = function("flat", [inner, symbol("z")]);
        let result = canonicalize(&expr, &registry);
        assert_eq!(
            result.to_string(),
            "flat(x, y, z) where nonzero(inner_guard)"
        );
        assert!(result.domain_conditions().contains(&guard("inner_guard")));
    }

    #[test]
    fn flat_preflattening_handles_children_that_would_gain_signs() {
        let mut registry = SymbolRegistry::default();
        registry.register(
            "fa",
            [SymbolAttribute::Flat, SymbolAttribute::Antisymmetric],
        );
        let inner =
            function("fa", [symbol("c"), symbol("b")]).with_domain_condition(guard("inner_guard"));
        let expr = function("fa", [symbol("a"), inner]);
        let result = canonicalize(&expr, &registry);
        assert_eq!(
            result.to_string(),
            "-fa(a, b, c) where nonzero(inner_guard)"
        );
        assert!(result.domain_conditions().contains(&guard("inner_guard")));
    }

    #[test]
    fn rewritten_leaf_names_do_not_duplicate_old_guard_expressions() {
        let mut registry = SymbolRegistry::default();
        registry
            .register("x", SymbolAttribute::Real)
            .alias("y", "x");

        let symbolic = Expr::symbol("y").with_domain_condition(guard("y"));
        let result = canonicalize(&symbolic, &registry);
        assert_eq!(result.to_string(), "x where nonzero(x)");
        assert_eq!(result.domain_conditions().len(), 1);

        let numeric = rational(1, 2).with_domain_condition(guard("y"));
        let result = canonicalize(&numeric, &registry);
        assert_eq!(result.to_string(), "1/2 where nonzero(x)");
        assert_eq!(result.domain_conditions().len(), 1);
    }

    #[test]
    fn nested_argument_conditions_survive_reordering() {
        let registry = attribute_registry();
        let guarded = Expr::arctanh(symbol("x"));
        let expr = function("fs", [guarded.clone(), integer(0)]);
        let result = canonicalize(&expr, &registry);
        assert_eq!(
            result.to_string(),
            "fs(0, ArcTanh(x)) where symrs::math::real_open_unit_interval(x)"
        );
        assert!(matches!(result.view(), ExprView::Function { .. }));
        assert_eq!(
            result.children()[1].domain_conditions(),
            guarded.domain_conditions()
        );
    }

    #[test]
    fn names_and_aliases_are_rewritten_to_the_canonical_qualified_name() {
        let mut registry = SymbolRegistry::default();
        registry
            .set_default_namespace("physics")
            .register("dot", [SymbolAttribute::Symmetric, SymbolAttribute::Linear])
            .register("x", [])
            .alias("D", "dot");
        let expr = function("D", [Expr::mul([integer(2), symbol("x")]), integer(1)]);
        assert_eq!(
            canonicalize(&expr, &registry).to_string(),
            "2*physics::dot(1, physics::x)"
        );
    }

    #[test]
    fn mixed_domains_combine_assumptions_with_structure_without_new_conditions() {
        let mut registry = attribute_registry();
        registry
            .register("xr", SymbolAttribute::Real)
            .register("ni", [SymbolAttribute::Integer, SymbolAttribute::Positive]);
        let expr = function(
            "dot",
            [
                Expr::add([Expr::mul([integer(2), symbol("xr")]), symbol("ni")]),
                symbol("xr"),
            ],
        );
        let result = canonicalize(&expr, &registry);
        let expected = Expr::add([
            Expr::mul([integer(2), function("dot", [symbol("xr"), symbol("xr")])]),
            function("dot", [symbol("ni"), symbol("xr")]),
        ]);
        assert_eq!(result, expected);
        assert!(result.domain_conditions().is_empty());
        assert!(
            registry
                .attributes("ni")
                .contains_all(SymbolAttributes::from([
                    SymbolAttribute::Integer,
                    SymbolAttribute::Positive,
                ]))
        );
        assert!(registry.attributes("xr").contains(SymbolAttribute::Real));
    }

    #[test]
    fn canonicalization_is_idempotent() {
        let registry = attribute_registry();
        let expr = function(
            "dot",
            [
                Expr::add([Expr::mul([integer(3), symbol("x")]), symbol("y")]),
                Expr::add([symbol("x"), symbol("z")]),
            ],
        );
        let once = canonicalize(&expr, &registry);
        let twice = canonicalize(&once, &registry);
        assert_eq!(once, twice);
        assert!(once.shares_value_node(&twice));
    }
}
