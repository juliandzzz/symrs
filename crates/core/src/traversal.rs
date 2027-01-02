//! Structural traversal and substitution over exact expressions.

use std::{
    borrow::Cow,
    collections::{BTreeSet, HashMap},
};

use crate::expr::{DomainCondition, Expr, ExprError, ExprView, Symbol};
/// A bottom-up, fallible fold of the value DAG. Children are supplied in
/// [`Expr::children`] order, including repeated edges. Domain restrictions
/// remain on the input node and are not implicit arithmetic operands.
pub trait TryFold {
    type Output: Clone;
    type Error: From<crate::Cancelled>;

    /// Resolve an opaque subtree without visiting its descendants.
    fn shortcut(&mut self, _node: &Expr) -> Result<Option<Self::Output>, Self::Error> {
        Ok(None)
    }

    fn fold(
        &mut self,
        node: &Expr,
        children: Vec<Self::Output>,
    ) -> Result<Self::Output, Self::Error>;

    /// Fold each stored node once. Traversal takes O(V + E) time excluding
    /// callbacks and cloning outputs on shared edges. The memo is scoped to
    /// the borrowed root, so node addresses cannot be recycled during a fold.
    fn try_fold(&mut self, root: &Expr) -> Result<Self::Output, Self::Error> {
        let mut memo = HashMap::<usize, Self::Output>::new();
        let mut pending = vec![(root, None)];
        let mut values = Vec::new();
        while let Some((node, start)) = pending.pop() {
            crate::check_cancelled()?;
            let id = node.value_node_id();
            let result = if let Some(start) = start {
                self.fold(node, values.split_off(start))?
            } else if let Some(value) = memo.get(&id) {
                values.push(value.clone());
                continue;
            } else if let Some(value) = self.shortcut(node)? {
                value
            } else if node.children().is_empty() {
                self.fold(node, Vec::new())?
            } else {
                pending.push((node, Some(values.len())));
                pending.extend(node.children().iter().rev().map(|child| (child, None)));
                continue;
            };
            // Single-owner internal nodes can move their entire result up
            // the stack. Immortal leaves have no reference-count hint.
            if node.children().is_empty() || node.shared_node_id().is_some() {
                memo.insert(id, result.clone());
            }
            values.push(result);
        }
        Ok(values.pop().expect("root was folded"))
    }
}

/// A cancellable visit of distinct stored nodes, including guard operands.
pub trait Visit {
    type Error: From<crate::Cancelled>;

    fn visit(&mut self, node: &Expr) -> Result<(), Self::Error>;

    /// Visit each node once in [`Expr::subexprs`] order.
    fn try_visit(&mut self, root: &Expr) -> Result<(), Self::Error> {
        for node in root.subexprs() {
            crate::check_cancelled()?;
            self.visit(node)?;
        }
        Ok(())
    }
}

impl<E: From<crate::Cancelled>, F: FnMut(&Expr) -> Result<(), E>> Visit for F {
    type Error = E;

    fn visit(&mut self, node: &Expr) -> Result<(), E> {
        self(node)
    }
}

/// Returns the symbols in the expression and its domain restrictions.
pub fn free_symbols(expr: &Expr) -> BTreeSet<Symbol> {
    expr.free_symbols_iter().cloned().collect()
}

/// Performs simultaneous structural substitution and rebuilds affected nodes
/// through the canonical constructors.
///
/// Replacement expressions are not themselves substituted. Domain conditions
/// are substituted as well, so restrictions cannot disappear silently.
///
/// # Errors
/// Returns an expression error when substitution makes a stored power
/// undefined, such as replacing the base of x^-1 by zero.
pub fn substitute(expr: &Expr, replacements: &HashMap<Expr, Expr>) -> Result<Expr, ExprError> {
    substitute_applications(
        expr,
        replacements,
        |_, _| None,
        |name, args| Ok(Expr::apply(name, args)),
    )
}

/// Applies simultaneous structural substitution with custom application scopes.
/// `scoped` may replace an application before descent; `rebuild` handles
/// ordinary applications after their arguments change. Source guards follow
/// the substitution in both cases.
pub fn substitute_applications(
    expr: &Expr,
    replacements: &HashMap<Expr, Expr>,
    scoped: impl Fn(&Expr, &HashMap<Expr, Expr>) -> Option<Expr>,
    rebuild: fn(&str, Vec<Expr>) -> Result<Expr, ExprError>,
) -> Result<Expr, ExprError> {
    if replacements.is_empty() {
        return Ok(expr.clone());
    }
    Ok(substitute_inner(
        expr,
        &Substitution::Structural {
            replacements,
            scoped: &scoped,
            rebuild,
        },
        &mut HashMap::new(),
    )?
    .into_owned())
}

/// Simultaneously substitutes symbols by identity, independent of domain
/// conditions attached to their occurrences. Conditions in `expr` are
/// themselves substituted and retained.
/// Calls `rebuild_function` when an application has substituted arguments.
///
/// # Errors
/// Returns an expression error when a substituted power is undefined.
pub fn substitute_symbols(
    expr: &Expr,
    replacements: &HashMap<Symbol, Expr>,
    rebuild_function: fn(&str, Vec<Expr>) -> Result<Expr, ExprError>,
) -> Result<Expr, ExprError> {
    if replacements.is_empty() {
        return Ok(expr.clone());
    }
    Ok(substitute_inner(
        expr,
        &Substitution::Symbols {
            replacements,
            target_mask: replacements
                .keys()
                .fold(0, |mask, symbol| mask | symbol.bloom_mask()),
            rebuild_function,
        },
        &mut HashMap::new(),
    )?
    .into_owned())
}

type ScopedApplication<'a> = dyn Fn(&Expr, &HashMap<Expr, Expr>) -> Option<Expr> + 'a;

enum Substitution<'a> {
    Structural {
        replacements: &'a HashMap<Expr, Expr>,
        scoped: &'a ScopedApplication<'a>,
        rebuild: fn(&str, Vec<Expr>) -> Result<Expr, ExprError>,
    },
    Symbols {
        target_mask: u64,
        replacements: &'a HashMap<Symbol, Expr>,
        rebuild_function: fn(&str, Vec<Expr>) -> Result<Expr, ExprError>,
    },
}

impl Substitution<'_> {
    fn get(&self, expr: &Expr) -> Option<&Expr> {
        match self {
            Self::Symbols { replacements, .. } => replacements.get(expr.as_symbol()?),
            Self::Structural { replacements, .. } => replacements.get(expr).or_else(|| {
                if expr.domain_conditions().is_empty() {
                    return None;
                }
                replacements.get(&expr.without_conditions())
            }),
        }
    }

    fn scope(&self, expr: &Expr) -> Option<Expr> {
        match self {
            Self::Structural {
                replacements,
                scoped,
                ..
            } => scoped(expr, replacements),
            Self::Symbols { .. } => None,
        }
    }

    fn rebuild_function(&self, name: &str, args: Vec<Expr>) -> Result<Expr, ExprError> {
        match self {
            Self::Structural { rebuild, .. } => rebuild(name, args),
            Self::Symbols {
                rebuild_function, ..
            } => rebuild_function(name, args),
        }
    }
}

fn substitute_inner<'a>(
    expr: &'a Expr,
    replacements: &Substitution<'_>,
    memo: &mut HashMap<usize, Cow<'a, Expr>>,
) -> Result<Cow<'a, Expr>, ExprError> {
    if let Substitution::Symbols { target_mask, .. } = replacements
        && expr.sym_mask() & target_mask == 0
    {
        return Ok(Cow::Borrowed(expr));
    }
    // The source root keeps every key alive for the lifetime of this memo.
    // Structural replacement matching below is still by expression value.
    let id = expr.value_node_id();
    if let Some(result) = memo.get(&id) {
        return Ok(result.clone());
    }

    if let Some(replacement) = replacements.get(expr) {
        let result = match substitute_conditions(expr.domain_conditions(), replacements, memo)? {
            Some(conditions) => replacement.with_conditions(conditions),
            None if expr.domain_conditions().is_empty() => replacement.clone(),
            None => replacement.with_conditions(expr.domain_conditions().iter().cloned()),
        };
        let result: Cow<'a, Expr> = Cow::Owned(result);
        memo.insert(id, result.clone());
        return Ok(result);
    }

    let rebuilt = match expr.view() {
        ExprView::Rational(_) | ExprView::Symbol(_) => Cow::Borrowed(expr),
        ExprView::Add(terms) => match substitute_slice(terms, replacements, memo)? {
            Some(rebuilt_terms) => Cow::Owned(Expr::add(rebuilt_terms)),
            None => Cow::Borrowed(expr),
        },
        ExprView::Mul(factors) => match substitute_slice(factors, replacements, memo)? {
            Some(rebuilt_factors) => Cow::Owned(Expr::mul(rebuilt_factors)),
            None => Cow::Borrowed(expr),
        },
        ExprView::Pow { base, exponent } => match substitute_inner(base, replacements, memo)? {
            Cow::Owned(new_base) => Cow::Owned(Expr::pow(new_base, exponent.clone())?),
            Cow::Borrowed(_) => Cow::Borrowed(expr),
        },
        ExprView::RationalPow { base, exponent } => {
            match substitute_inner(base, replacements, memo)? {
                Cow::Owned(new_base) => Cow::Owned(Expr::pow_rational(new_base, exponent.clone())?),
                Cow::Borrowed(_) => Cow::Borrowed(expr),
            }
        }
        ExprView::Function { function, args } => {
            if let Some(scoped) = replacements.scope(expr) {
                Cow::Owned(scoped)
            } else if expr.is_indexed_algebraic_root() {
                Cow::Borrowed(expr)
            } else {
                match substitute_slice(args, replacements, memo)? {
                    Some(args) => Cow::Owned(replacements.rebuild_function(function.name(), args)?),
                    None => Cow::Borrowed(expr),
                }
            }
        }
    };
    let updated_conditions = substitute_conditions(expr.domain_conditions(), replacements, memo)?;
    let result = match (rebuilt, updated_conditions) {
        (Cow::Borrowed(_), None) => Cow::Borrowed(expr),
        (Cow::Borrowed(_), Some(conditions)) => {
            Cow::Owned(rebuild_without_conditions(expr).with_conditions(conditions))
        }
        (Cow::Owned(node), Some(conditions)) => Cow::Owned(node.with_conditions(conditions)),
        (Cow::Owned(node), None) if expr.domain_conditions().is_empty() => Cow::Owned(node),
        (Cow::Owned(node), None) => {
            Cow::Owned(node.with_conditions(expr.domain_conditions().iter().cloned()))
        }
    };
    memo.insert(id, result.clone());
    Ok(result)
}

fn substitute_slice<'a>(
    items: &'a [Expr],
    replacements: &Substitution<'_>,
    memo: &mut HashMap<usize, Cow<'a, Expr>>,
) -> Result<Option<Vec<Expr>>, ExprError> {
    let mut rebuilt: Option<Vec<Expr>> = None;
    for (index, item) in items.iter().enumerate() {
        let next = substitute_inner(item, replacements, memo)?;
        if let Some(out) = rebuilt.as_mut() {
            out.push(next.into_owned());
        } else if let Cow::Owned(owned) = next {
            let mut out = Vec::with_capacity(items.len());
            out.extend(items[..index].iter().cloned());
            out.push(owned);
            rebuilt = Some(out);
        }
    }
    Ok(rebuilt)
}

fn substitute_conditions<'a>(
    conditions: &'a [DomainCondition],
    replacements: &Substitution<'_>,
    memo: &mut HashMap<usize, Cow<'a, Expr>>,
) -> Result<Option<Vec<DomainCondition>>, ExprError> {
    if conditions.is_empty() {
        return Ok(None);
    }
    let mut rebuilt: Option<Vec<DomainCondition>> = None;
    for (index, condition) in conditions.iter().enumerate() {
        let changed = match condition {
            DomainCondition::NonZero(value) => match substitute_inner(value, replacements, memo)? {
                Cow::Owned(new_value) => Some(DomainCondition::NonZero(new_value)),
                Cow::Borrowed(_) => None,
            },
            DomainCondition::Predicate { name, args } => {
                substitute_slice(args, replacements, memo)?
                    .map(|new_args| DomainCondition::predicate(name.as_ref(), new_args))
            }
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
    use num_traits::One;

    #[derive(Default)]
    struct CountPaths(usize);

    impl TryFold for CountPaths {
        type Output = u128;
        type Error = crate::Cancelled;

        fn fold(&mut self, _: &Expr, children: Vec<u128>) -> Result<u128, Self::Error> {
            self.0 += 1;
            Ok(children.into_iter().sum::<u128>().max(1))
        }
    }

    #[test]
    fn dag_fold_preserves_multiplicity_and_visit_includes_guards_once() {
        for depth in [8, 32, 96] {
            let mut expr = Expr::integer(1);
            for _ in 0..depth {
                expr = Expr::apply("pair", [expr.clone(), expr]);
            }
            let expr = expr.with_domain_condition(DomainCondition::NonZero(Expr::symbol("z")));
            let mut count = CountPaths::default();
            assert_eq!(count.try_fold(&expr), Ok(1u128 << depth));
            assert_eq!(count.0, depth + 1);
            let mut visits = 0;
            (|_: &Expr| {
                visits += 1;
                Ok::<_, crate::Cancelled>(())
            })
            .try_visit(&expr)
            .unwrap();
            assert_eq!(visits, depth + 2);
        }
    }

    #[test]
    fn dag_walks_stop_before_callbacks_on_cancellation() {
        let token = crate::CancellationToken::new();
        token.cancel();
        crate::with_cancellation(&token, || {
            let root = Expr::symbol("x");
            let mut count = CountPaths::default();
            assert!(count.try_fold(&root).is_err());
            assert_eq!(count.0, 0);
            let mut visit = |_: &Expr| -> Result<(), crate::Cancelled> { panic!("cancelled") };
            assert!(visit.try_visit(&root).is_err());
        });
    }

    #[test]
    fn structural_substitution_rebuilds_and_normalizes() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let expression = Expr::add([
            Expr::apply("f", [x.clone()]),
            Expr::pow(x.clone(), 2).expect("positive power"),
        ]);
        let replacements = HashMap::from([(x.clone(), Expr::add([y.clone(), Expr::integer(1)]))]);
        let result = substitute(&expression, &replacements).expect("substitution is defined");
        let expected = Expr::add([
            Expr::apply("f", [Expr::add([y.clone(), Expr::integer(1)])]),
            Expr::pow(Expr::add([y, Expr::integer(1)]), 2).expect("positive power"),
        ]);
        assert_eq!(result, expected);
        assert_eq!(
            free_symbols(&result)
                .iter()
                .map(Symbol::name)
                .collect::<Vec<_>>(),
            ["y"]
        );
    }

    #[test]
    fn substitution_preserves_and_transforms_domain_restrictions() {
        let x = Expr::symbol("x");
        let inverse = Expr::pow(x.clone(), -1).expect("symbolic inverse");
        let replacements = HashMap::from([(x.clone(), Expr::integer(0))]);
        assert_eq!(
            substitute(&inverse, &replacements),
            Err(ExprError::UndefinedZeroPower)
        );

        let cancelled = Expr::mul([x.clone(), inverse]);
        let transformed =
            substitute(&cancelled, &replacements).expect("condition remains explicit");
        assert_eq!(
            transformed.as_rational(),
            Some(&num_rational::BigRational::one())
        );
        assert_eq!(
            transformed.domain_conditions(),
            &[DomainCondition::NonZero(Expr::integer(0))]
        );
    }

    #[test]
    fn substitution_matches_conditioned_value_and_transforms_its_guard() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let replacement = Expr::add([y.clone(), Expr::integer(1)]);
        let expression = x
            .clone()
            .with_domain_condition(DomainCondition::NonZero(Expr::add([x, Expr::integer(1)])));
        let replacements = HashMap::from([(Expr::symbol("x"), replacement.clone())]);

        let substituted = substitute(&expression, &replacements).expect("conditioned value");
        let expected_condition =
            DomainCondition::NonZero(Expr::add([replacement.clone(), Expr::integer(1)]));

        assert_eq!(
            substituted,
            replacement.with_domain_condition(expected_condition)
        );
    }

    #[test]
    fn symbol_substitution_matches_bare_and_guarded_occurrences() {
        let x = Expr::symbol("x");
        let guarded = x
            .clone()
            .with_domain_condition(DomainCondition::predicate("positive", [x.clone()]));
        let expr = Expr::apply("f", [x.clone(), guarded]);
        let replacements = HashMap::from([(x.as_symbol().unwrap().clone(), Expr::integer(2))]);
        let result = substitute_symbols(&expr, &replacements, |name, args| {
            Ok(Expr::apply(name, args))
        })
        .expect("symbol substitution");
        let two = Expr::integer(2);
        let expected = Expr::apply(
            "f",
            [
                two.clone(),
                two.clone()
                    .with_domain_condition(DomainCondition::predicate("positive", [two])),
            ],
        );
        assert_eq!(result, expected);
    }

    #[test]
    fn free_variables_include_guard_expressions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let guarded = Expr::integer(1)
            .with_domain_condition(DomainCondition::NonZero(Expr::add([x.clone(), y.clone()])));
        assert_eq!(
            free_symbols(&guarded),
            BTreeSet::from([Symbol::new("x"), Symbol::new("y")])
        );
    }

    #[test]
    fn package_predicates_survive_and_follow_substitution() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let condition = DomainCondition::predicate("algebra::integer", [x.clone()]);
        let expression = Expr::integer(1).with_domain_condition(condition);
        let replacements = HashMap::from([(x, y.clone())]);
        let replaced = substitute(&expression, &replacements).expect("predicate substitution");
        assert_eq!(
            replaced.domain_conditions(),
            &[DomainCondition::predicate("algebra::integer", [y.clone()])]
        );
        assert_eq!(free_symbols(&replaced), BTreeSet::from([Symbol::new("y")]));
    }

    #[test]
    fn expr_sum_product_and_assign_operators_match_canonical_forms() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let sum_owned: Expr = [x.clone(), y.clone(), Expr::integer(2)].into_iter().sum();
        let sum_ref: Expr = [&x, &y].into_iter().sum();
        let empty_sum: Expr = std::iter::empty::<Expr>().sum();
        assert_eq!(
            sum_owned,
            Expr::add([x.clone(), y.clone(), Expr::integer(2)])
        );
        assert_eq!(sum_ref, Expr::add([x.clone(), y.clone()]));
        assert_eq!(empty_sum, Expr::integer(0));

        let prod_owned: Expr = [x.clone(), y.clone(), Expr::integer(3)]
            .into_iter()
            .product();
        let prod_ref: Expr = [&x, &y].into_iter().product();
        let empty_prod: Expr = std::iter::empty::<Expr>().product();
        assert_eq!(
            prod_owned,
            Expr::mul([x.clone(), y.clone(), Expr::integer(3)])
        );
        assert_eq!(prod_ref, Expr::mul([x.clone(), y.clone()]));
        assert_eq!(empty_prod, Expr::integer(1));

        let mut acc = x.clone();
        acc += &y;
        acc -= 2;
        acc *= &x;
        assert_eq!(acc, (&x + &y - Expr::integer(2)) * &x);
    }

    #[test]
    fn lazy_subexprs_free_symbols_iter_and_contains_symbol_deduplicate_dag() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let z = Expr::symbol("z");
        let shared = Expr::add([x.clone(), y.clone()]);
        let expr = Expr::mul([shared.clone(), shared.clone()])
            .with_domain_condition(DomainCondition::NonZero(z.clone()));
        let visited: Vec<&Expr> = expr.subexprs().collect();
        let shared_hits = visited.iter().filter(|&&node| node == &shared).count();
        assert_eq!(shared_hits, 1);
        let collected: BTreeSet<Symbol> = expr.free_symbols_iter().cloned().collect();
        assert_eq!(collected, free_symbols(&expr));
        assert!(expr.contains_symbol(&Symbol::new("x")));
        assert!(expr.contains_symbol(&Symbol::new("z")));
        assert!(!expr.contains_symbol(&Symbol::new("w")));
    }

    #[test]
    fn symbol_borrow_str_and_expr_from_conversions_work() {
        let mut map = HashMap::new();
        let x: Symbol = "x".into();
        let y: Symbol = "y".parse().expect("infallible symbol parse");
        map.insert(x.clone(), Expr::from(42i32));
        assert_eq!(map.get("x"), Some(&Expr::integer(42)));
        assert_eq!(x.as_ref(), "x");
        assert_eq!(x.to_string(), "x");
        assert_eq!(Expr::from(&x), Expr::symbol("x"));
        assert_eq!(Expr::from(y), Expr::symbol("y"));
        assert_eq!(Expr::from(7u64), Expr::integer(7));
        assert_eq!(Expr::from(9usize), Expr::integer(9));
    }

    #[test]
    fn cow_substitute_borrows_unchanged_subtrees_and_preserves_conditions() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let untouched = Expr::add([Expr::apply("f", [y.clone()]), Expr::integer(3)]);
        let replacements = HashMap::from([(x.clone(), Expr::integer(5))]);
        let mut memo = HashMap::new();
        let cow = substitute_inner(
            &untouched,
            &Substitution::Structural {
                replacements: &replacements,
                scoped: &|_, _| None,
                rebuild: |name, args| Ok(Expr::apply(name, args)),
            },
            &mut memo,
        )
        .unwrap();
        assert!(matches!(cow, Cow::Borrowed(_)));
        assert_eq!(cow.as_ref(), &untouched);

        let guarded = Expr::apply("g", [y.clone()])
            .with_domain_condition(DomainCondition::NonZero(x.clone()));
        let substituted = substitute(&guarded, &replacements).unwrap();
        assert_eq!(
            substituted,
            Expr::apply("g", [y]).with_domain_condition(DomainCondition::NonZero(Expr::integer(5)))
        );
    }

    #[test]
    fn symbol_substitution_skips_misses_and_transforms_guard_only_symbols() {
        let x = Symbol::new("x");
        let replacements = HashMap::from([(x.clone(), Expr::from_i64(7))]);
        let constant = Expr::apply("unchanged", [Expr::from_i64(3)]);
        let mut memo = HashMap::new();
        let substitution = Substitution::Symbols {
            target_mask: x.bloom_mask(),
            replacements: &replacements,
            rebuild_function: |name, args| Ok(Expr::apply(name, args)),
        };
        assert!(matches!(
            substitute_inner(&constant, &substitution, &mut memo),
            Ok(Cow::Borrowed(_))
        ));
        assert!(memo.is_empty());
        let guard = DomainCondition::predicate("test", [Expr::from(x)]);
        let source = constant.with_domain_condition(guard);
        let updated = substitute_symbols(&source, &replacements, |name, args| {
            Ok(Expr::apply(name, args))
        })
        .unwrap();
        assert_eq!(
            updated,
            constant.with_domain_condition(DomainCondition::predicate("test", [Expr::from_i64(7)]))
        );
    }

    #[test]
    fn pointer_memo_reuses_shared_rewrites_but_structural_keys_match_distinct_nodes() {
        let make = || Expr::apply("f", [Expr::symbol("x")]);
        let shared = make();
        let root = Expr::apply("g", [shared.clone(), shared, make()]);
        let symbol_map = HashMap::from([(Symbol::new("x"), Expr::from_i64(2))]);
        let result =
            substitute_symbols(&root, &symbol_map, |name, args| Ok(Expr::apply(name, args)))
                .unwrap();
        assert!(result.children()[0].shares_value_node(&result.children()[1]));
        assert_eq!(result.children()[0], result.children()[2]);
        let structural = HashMap::from([(make(), Expr::from_i64(3))]);
        assert_eq!(
            substitute(&root, &structural).unwrap(),
            Expr::apply("g", (0..3).map(|_| Expr::from_i64(3)))
        );
    }

    #[test]
    fn indexed_algebraic_roots_bind_dummy_variable_in_free_symbols_and_substitution() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let alpha = Expr::symbol("_alpha0");
        let quartic = Expr::add([x.pow_i64(4).unwrap(), x.clone(), Expr::integer(1)]);
        let real_root = Expr::apply("Root", [quartic.clone(), Expr::integer(0)]);
        let complex_root = Expr::apply("ComplexRoot", [quartic, Expr::integer(1)]);
        let units_cube_root = Expr::apply("Root", [x.clone(), Expr::integer(3)]);
        let bivariate_root = Expr::apply("Root", [x.pow_i64(2).unwrap() - &y, Expr::integer(0)]);

        assert!(real_root.is_indexed_algebraic_root());
        assert!(complex_root.is_indexed_algebraic_root());
        assert!(Expr::apply("Root", [x.clone(), Expr::integer(0)]).is_indexed_algebraic_root());
        assert!(!units_cube_root.is_indexed_algebraic_root());
        assert!(!bivariate_root.is_indexed_algebraic_root());
        assert!(
            !Expr::apply("Root", [Expr::integer(2), Expr::integer(0)]).is_indexed_algebraic_root()
        );
        assert!(
            !Expr::apply(
                "Root",
                [x.pow_i64(2).unwrap() - Expr::integer(1), Expr::integer(-1)]
            )
            .is_indexed_algebraic_root()
        );

        assert!(free_symbols(&real_root).is_empty());
        assert!(free_symbols(&complex_root).is_empty());
        assert!(!real_root.contains_symbol(&Symbol::new("x")));
        assert!(!complex_root.contains_symbol(&Symbol::new("x")));
        assert_eq!(
            free_symbols(&units_cube_root),
            BTreeSet::from([Symbol::new("x")])
        );
        assert!(units_cube_root.contains_symbol(&Symbol::new("x")));
        assert_eq!(
            free_symbols(&bivariate_root),
            BTreeSet::from([Symbol::new("x"), Symbol::new("y")])
        );

        let mixed = &real_root + &x;
        assert_eq!(free_symbols(&mixed), BTreeSet::from([Symbol::new("x")]));
        assert!(mixed.contains_symbol(&Symbol::new("x")));

        let sub_x = HashMap::from([(x.clone(), Expr::integer(7))]);
        assert_eq!(substitute(&real_root, &sub_x).unwrap(), real_root);
        assert_eq!(substitute(&complex_root, &sub_x).unwrap(), complex_root);
        assert_eq!(
            substitute(&mixed, &sub_x).unwrap(),
            &real_root + Expr::integer(7)
        );
        assert_eq!(
            substitute(&units_cube_root, &sub_x).unwrap(),
            Expr::apply("Root", [Expr::integer(7), Expr::integer(3)])
        );
        let sym_sub = HashMap::from([(Symbol::new("x"), Expr::integer(7))]);
        assert_eq!(
            substitute_symbols(&mixed, &sym_sub, |name, args| Ok(Expr::apply(name, args))).unwrap(),
            &real_root + Expr::integer(7)
        );

        let whole_node_sub = HashMap::from([(real_root.clone(), alpha.clone())]);
        assert_eq!(substitute(&mixed, &whole_node_sub).unwrap(), &alpha + &x);

        let guarded_root = real_root
            .clone()
            .with_domain_condition(DomainCondition::NonZero(y.clone()));
        assert_eq!(
            free_symbols(&guarded_root),
            BTreeSet::from([Symbol::new("y")])
        );
        assert!(!guarded_root.contains_symbol(&Symbol::new("x")));
        assert!(guarded_root.contains_symbol(&Symbol::new("y")));
        let sub_y = HashMap::from([(y, Expr::integer(5))]);
        assert_eq!(
            substitute(&guarded_root, &sub_y).unwrap(),
            real_root.with_domain_condition(DomainCondition::NonZero(Expr::integer(5)))
        );
    }
}
