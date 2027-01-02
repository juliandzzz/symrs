//! First-order rewriting over finite ranked signatures, with exact
//! unification, termination and confluence checks, and bounded completion.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::ControlFlow,
};

use crate::{Budget, LogicError, LogicLimits};

mod completion;
mod index;
mod order;
mod term;
mod unification;

pub use completion::{CompletionOutcome, complete};
pub use order::ReductionOrder;
pub use term::{Position, Substitution, Term, positions, replace_at, substitute};
pub use unification::{UnificationError, unify};

use index::{Index, Query};
use term::{Signature, SubstitutionMode, copy, equal, instantiate, rename, replace, walk};
use unification::unify_with;

/// A rewrite rule with a nonvariable left side and no extra right-side variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Rule {
    lhs: Term,
    rhs: Term,
}

impl Rule {
    /// Constructs a rule, also checking that each application symbol has one arity.
    pub fn new(lhs: &Term, rhs: &Term, limits: &LogicLimits) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        let mut signature = Signature::default();
        signature.check(lhs, &mut budget)?;
        signature.check(rhs, &mut budget)?;
        if matches!(lhs, Term::Var(_)) {
            return Err(LogicError::InvalidInput(
                "variable left side of rewrite rule".into(),
            ));
        }

        let mut lhs_vars = BTreeSet::new();
        let _ = walk(lhs, &mut budget, |term, _, _| {
            if let Term::Var(name) = term {
                lhs_vars.insert(name.as_str());
            }
            Ok(ControlFlow::<()>::Continue(()))
        })?;
        let _ = walk(rhs, &mut budget, |term, _, _| {
            if let Term::Var(name) = term
                && !lhs_vars.contains(name.as_str())
            {
                return Err(LogicError::InvalidInput(format!(
                    "extra right-side variable {name:?}"
                )));
            }
            Ok(ControlFlow::<()>::Continue(()))
        })?;

        Ok(Self {
            lhs: copy(lhs, &mut budget)?,
            rhs: copy(rhs, &mut budget)?,
        })
    }

    pub fn lhs(&self) -> &Term {
        &self.lhs
    }

    pub fn rhs(&self) -> &Term {
        &self.rhs
    }
}

/// One critical peak. `left` is the outer reduct, and `right` is the inner
/// reduct at `position` in the outer left side. Rule indices are zero-based.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CriticalPair {
    pub outer_rule: usize,
    pub inner_rule: usize,
    pub position: Position,
    pub left: Term,
    pub right: Term,
}

/// Exact confluence verdict on a terminating rewrite system.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Confluence {
    Confluent,
    /// Two distinct normal forms descending from the same critical peak.
    NonConfluent {
        pair: Box<CriticalPair>,
        left_normal_form: Term,
        right_normal_form: Term,
    },
}

/// Matches `pattern` to `subject` by binding variables only in the pattern.
/// Subject variables are rigid, and repeated pattern variables must agree.
pub fn match_term(
    pattern: &Term,
    subject: &Term,
    limits: &LogicLimits,
) -> Result<Option<Substitution>, LogicError> {
    let mut budget = Budget::new(limits);
    for term in [pattern, subject] {
        let _ = walk(term, &mut budget, |_, _, _| {
            Ok(ControlFlow::<()>::Continue(()))
        })?;
    }
    let Some(bindings) = match_with(pattern, subject, &mut budget)? else {
        return Ok(None);
    };
    let mut result = BTreeMap::new();
    for (name, value) in bindings {
        budget.charge(name.len())?;
        result.insert(name.to_owned(), copy(value, &mut budget)?);
    }
    Ok(Some(result))
}

/// Applies one rule at a specified position. `None` is a valid position
/// at which the rule does not match; an invalid position is an error.
pub fn rewrite_at(
    term: &Term,
    position: &[usize],
    rule: &Rule,
    limits: &LogicLimits,
) -> Result<Option<Term>, LogicError> {
    let mut budget = Budget::new(limits);
    let mut signature = rules_signature(std::slice::from_ref(rule), &mut budget)?;
    signature.check(term, &mut budget)?;
    budget.depth(position.len().saturating_add(1))?;
    budget.charge(position.len())?;
    let redex = term
        .subterm(position)
        .ok_or_else(|| LogicError::InvalidInput("invalid term position".into()))?;
    rewrite_root(redex, rule, &mut budget)?
        .map(|replacement| replace(term, position, &replacement, &mut budget))
        .transpose()
}

/// Reduces by leftmost-outermost position and then rule order, to a normal form.
/// On exhaustion, returns a limit error rather than a partial normal form.
pub fn normalize(term: &Term, rules: &[Rule], limits: &LogicLimits) -> Result<Term, LogicError> {
    let mut budget = Budget::new(limits);
    rules_signature(rules, &mut budget)?.check(term, &mut budget)?;
    let index = Index::build(rules, &mut budget)?;
    normalize_with(term, rules, &index, None, &mut budget)
}

/// Enumerates all ordered nonvariable overlaps, with the two rule copies
/// renamed apart. Only the tautological root overlap of a rule with itself
/// is omitted; proper self-overlaps and overlaps at repeated positions remain.
pub fn critical_pairs(
    rules: &[Rule],
    limits: &LogicLimits,
) -> Result<Vec<CriticalPair>, LogicError> {
    let mut budget = Budget::new(limits);
    rules_signature(rules, &mut budget)?;
    let mut pairs = Vec::new();
    let index = Index::build(rules, &mut budget)?;
    let _ = visit_overlaps(rules, &index, &mut budget, |pair, budget| {
        budget.nodes(pairs.len() + 1)?;
        pairs.push(pair);
        Ok(ControlFlow::Continue(()))
    })?;
    Ok(pairs)
}

/// Checks confluence after certifying that every rule decreases the supplied
/// reduction order. A failure to establish termination is not nonconfluence.
pub fn check_confluence(
    rules: &[Rule],
    order: &ReductionOrder,
    limits: &LogicLimits,
) -> Result<Confluence, LogicError> {
    let mut budget = Budget::new(limits);
    if !order.certifies_termination_with(rules, &mut budget)? {
        return Err(LogicError::InvalidInput(
            "reduction order does not orient every rule".into(),
        ));
    }
    confluence_with(rules, &mut budget)
}

/// Checks confluence under the caller’s premise that `rules` terminate.
/// Use [`check_confluence`] to check that premise against a reduction order.
pub fn check_confluence_assuming_termination(
    rules: &[Rule],
    limits: &LogicLimits,
) -> Result<Confluence, LogicError> {
    let mut budget = Budget::new(limits);
    rules_signature(rules, &mut budget)?;
    confluence_with(rules, &mut budget)
}

fn confluence_with(rules: &[Rule], budget: &mut Budget) -> Result<Confluence, LogicError> {
    let mut result = Confluence::Confluent;
    let index = Index::build(rules, budget)?;
    let _ = visit_overlaps(rules, &index, budget, |pair, budget| {
        if equal(&pair.left, &pair.right, budget)? {
            return Ok(ControlFlow::Continue(()));
        }
        let left_normal_form = normalize_with(&pair.left, rules, &index, None, budget)?;
        let right_normal_form = normalize_with(&pair.right, rules, &index, None, budget)?;
        if equal(&left_normal_form, &right_normal_form, budget)? {
            Ok(ControlFlow::Continue(()))
        } else {
            result = Confluence::NonConfluent {
                pair: Box::new(pair),
                left_normal_form,
                right_normal_form,
            };
            Ok(ControlFlow::Break(()))
        }
    })?;
    // Equal normal forms witness joinability for every critical pair. Distinct
    // normal forms refute confluence even if that particular pair is joinable.
    Ok(result)
}

fn rules_signature(rules: &[Rule], budget: &mut Budget) -> Result<Signature, LogicError> {
    budget.nodes(rules.len())?;
    let mut signature = Signature::default();
    for rule in rules {
        signature.check(&rule.lhs, budget)?;
        signature.check(&rule.rhs, budget)?;
    }
    Ok(signature)
}

fn normalize_with(
    term: &Term,
    rules: &[Rule],
    index: &Index,
    skip: Option<usize>,
    budget: &mut Budget,
) -> Result<Term, LogicError> {
    match reduce(term, rules, index, skip, budget)? {
        Some(result) => Ok(result),
        None => copy(term, budget),
    }
}

// Return None for an already normal side so interreduction needs neither
// a fresh copy nor an equality check for every rule after each insertion.
fn reduce(
    term: &Term,
    rules: &[Rule],
    index: &Index,
    skip: Option<usize>,
    budget: &mut Budget,
) -> Result<Option<Term>, LogicError> {
    let mut scan = RedexScan {
        rules,
        index,
        skip,
        frontier: Vec::new(),
    };
    let Some(first) = scan.find(term, 0, budget)? else {
        return Ok(None);
    };
    let mut current = if scan.frontier.is_empty() {
        first
    } else {
        replace(term, &scan.frontier, &first, budget)?
    };
    let mut size = symbol_count(&current, 1, budget)?;
    while let Some(replacement) = scan.find(&current, 0, budget)? {
        let mut redex = &mut current;
        for &child in &scan.frontier {
            let Term::App(_, args) = redex else {
                unreachable!("position from redex scan")
            };
            redex = &mut args[child];
        }
        let depth = scan.frontier.len() + 1;
        size -= symbol_count(redex, depth, budget)?;
        size += symbol_count(&replacement, depth, budget)?;
        budget.nodes(size)?;
        *redex = replacement;
    }
    Ok(Some(current))
}

struct RedexScan<'a> {
    rules: &'a [Rule],
    index: &'a Index,
    skip: Option<usize>,
    // At depth d, every child before frontier[d] is known irreducible.
    // These tags survive a descendant rewrite, but ancestors must be
    // rematched first to retain leftmost-outermost semantics.
    frontier: Position,
}

impl RedexScan<'_> {
    fn find(
        &mut self,
        term: &Term,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<Option<Term>, LogicError> {
        budget.tick()?;
        let Term::App(_, args) = term else {
            return Ok(None);
        };
        for number in self.index.candidates(term, Query::Match, budget)? {
            if Some(number) != self.skip
                && let Some(result) = rewrite_root(term, &self.rules[number], budget)?
            {
                self.frontier.truncate(depth);
                return Ok(Some(result));
            }
        }
        if self.frontier.len() == depth {
            self.frontier.push(0);
        }
        while let Some(arg) = args.get(self.frontier[depth]) {
            if let Some(result) = self.find(arg, depth + 1, budget)? {
                return Ok(Some(result));
            }
            self.frontier[depth] += 1;
        }
        self.frontier.pop();
        Ok(None)
    }
}

fn symbol_count(term: &Term, depth: usize, budget: &mut Budget) -> Result<usize, LogicError> {
    budget.depth(depth)?;
    budget.tick()?;
    match term {
        Term::Var(_) => Ok(1),
        Term::App(_, args) => args.iter().try_fold(1, |count, arg| {
            Ok(count + symbol_count(arg, depth + 1, budget)?)
        }),
    }
}

fn rewrite_root(
    redex: &Term,
    rule: &Rule,
    budget: &mut Budget,
) -> Result<Option<Term>, LogicError> {
    let Some(bindings) = match_with(&rule.lhs, redex, budget)? else {
        return Ok(None);
    };
    Ok(Some(instantiate(
        &rule.rhs,
        &|name| bindings.get(name).copied(),
        SubstitutionMode::Simultaneous,
        budget,
    )?))
}

fn match_with<'a>(
    pattern: &'a Term,
    subject: &'a Term,
    budget: &mut Budget,
) -> Result<Option<BTreeMap<&'a str, &'a Term>>, LogicError> {
    fn at<'a>(
        pattern: &'a Term,
        subject: &'a Term,
        bindings: &mut BTreeMap<&'a str, &'a Term>,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        budget.tick()?;
        match (pattern, subject) {
            (Term::Var(name), _) => {
                budget.charge(name.len())?;
                if let Some(previous) = bindings.get(name.as_str()) {
                    return equal(previous, subject, budget);
                }
                budget.nodes(bindings.len() + 1)?;
                bindings.insert(name, subject);
                Ok(true)
            }
            (Term::App(f, lhs), Term::App(g, rhs)) if lhs.len() == rhs.len() => {
                budget.charge(f.len().min(g.len()))?;
                if f != g {
                    return Ok(false);
                }
                for (left, right) in lhs.iter().zip(rhs) {
                    if !at(left, right, bindings, budget)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    let mut bindings = BTreeMap::new();
    Ok(at(pattern, subject, &mut bindings, budget)?.then_some(bindings))
}

fn visit_overlaps(
    rules: &[Rule],
    index: &Index,
    budget: &mut Budget,
    mut visitor: impl FnMut(CriticalPair, &mut Budget) -> Result<ControlFlow<()>, LogicError>,
) -> Result<ControlFlow<()>, LogicError> {
    budget.nodes(rules.len())?;
    let mut inners = Vec::with_capacity(rules.len());
    for rule in rules {
        inners.push(Rule {
            lhs: rename(&rule.lhs, "inner:", budget)?,
            rhs: rename(&rule.rhs, "inner:", budget)?,
        });
    }
    for (outer_rule, outer) in rules.iter().enumerate() {
        let outer_lhs = rename(&outer.lhs, "outer:", budget)?;
        let outer_rhs = rename(&outer.rhs, "outer:", budget)?;
        let flow = walk(&outer_lhs, budget, |subterm, position, budget| {
            if matches!(subterm, Term::Var(_)) {
                return Ok(ControlFlow::Continue(()));
            }
            for inner_rule in index.candidates(subterm, Query::Unify, budget)? {
                let inner = &inners[inner_rule];
                if outer_rule == inner_rule && position.is_empty() {
                    continue;
                }
                let unifier = match unify_with(subterm, &inner.lhs, budget) {
                    Ok(unifier) => unifier,
                    Err(UnificationError::Logic(error)) => return Err(error),
                    Err(
                        UnificationError::OccursCheck { .. }
                        | UnificationError::SymbolConflict { .. },
                    ) => continue,
                };
                let replacement = replace(&outer_lhs, position, &inner.rhs, budget)?;
                let left = unifier.apply(&outer_rhs, budget)?;
                let right = unifier.apply(&replacement, budget)?;
                budget.charge(position.len())?;
                let flow = visitor(
                    CriticalPair {
                        outer_rule,
                        inner_rule,
                        position: position.to_vec(),
                        left,
                        right,
                    },
                    budget,
                )?;
                if flow.is_break() {
                    return Ok(flow);
                }
            }
            Ok(ControlFlow::Continue(()))
        })?;
        if flow.is_break() {
            return Ok(flow);
        }
    }
    Ok(ControlFlow::Continue(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_and_replacement_are_ordered_and_checked() {
        let term = app("f", [app("g", [var("x")]), constant("a")]);
        assert_eq!(
            positions(&term, &limits()).unwrap(),
            [vec![], vec![0], vec![0, 0], vec![1]]
        );
        assert_eq!(term.subterm(&[0, 0]), Some(&var("x")));
        assert_eq!(term.subterm(&[0, 0, 0]), None);
        assert_eq!(
            replace_at(&term, &[0, 0], &constant("b"), &limits()).unwrap(),
            app("f", [app("g", [constant("b")]), constant("a")]),
        );
        assert!(matches!(
            replace_at(&term, &[2], &var("x"), &limits()),
            Err(LogicError::InvalidInput(_))
        ));
    }

    #[test]
    fn simultaneous_substitution_does_not_follow_bindings() {
        let term = app("pair", [var("x"), var("y")]);
        let substitution = BTreeMap::from([("x".into(), var("y")), ("y".into(), constant("a"))]);
        assert_eq!(
            substitute(&term, &substitution, &limits()).unwrap(),
            app("pair", [var("y"), constant("a")])
        );
        let recursive = BTreeMap::from([("x".into(), app("f", [var("x")]))]);
        assert_eq!(
            substitute(&var("x"), &recursive, &limits()).unwrap(),
            app("f", [var("x")])
        );
    }

    #[test]
    fn matching_checks_repeated_captures_and_never_binds_subject_variables() {
        let pattern = app("pair", [var("x"), var("x")]);
        let rigid = app("g", [var("z")]);
        let hits = match_term(
            &pattern,
            &app("pair", [rigid.clone(), rigid.clone()]),
            &limits(),
        )
        .unwrap();
        assert_eq!(hits.unwrap(), BTreeMap::from([("x".into(), rigid.clone())]));
        let mismatch = match_term(&pattern, &app("pair", [rigid, var("z")]), &limits()).unwrap();
        assert_eq!(mismatch, None);
        assert_eq!(
            match_term(&constant("a"), &var("z"), &limits()).unwrap(),
            None
        );
    }

    #[test]
    fn unification_reports_an_idempotent_most_general_solution() {
        let left = app("triple", [var("x"), var("y"), var("keep")]);
        let right = app("triple", [var("y"), app("h", [var("z")]), var("keep")]);
        let unifier = unify(&left, &right, &limits()).unwrap();
        let hz = app("h", [var("z")]);
        assert_eq!(
            unifier,
            BTreeMap::from([("x".into(), hz.clone()), ("y".into(), hz)])
        );
        assert_eq!(
            substitute(&left, &unifier, &limits()).unwrap(),
            substitute(&right, &unifier, &limits()).unwrap(),
        );
        for image in unifier.values() {
            assert_eq!(substitute(image, &unifier, &limits()).unwrap(), *image);
        }
    }

    #[test]
    fn unification_distinguishes_indirect_occurs_check_and_conflicts() {
        let left = app("pair", [var("x"), var("y")]);
        let right = app("pair", [var("y"), app("f", [var("x")])]);
        assert_eq!(
            unify(&left, &right, &limits()),
            Err(UnificationError::OccursCheck {
                variable: "y".into()
            })
        );
        assert_eq!(
            unify(&constant("f"), &app("f", [var("x")]), &limits()),
            Err(UnificationError::SymbolConflict {
                left: "f".into(),
                left_arity: 0,
                right: "f".into(),
                right_arity: 1
            }),
        );
        assert!(matches!(
            unify(&constant("a"), &constant("b"), &limits()),
            Err(UnificationError::SymbolConflict { .. })
        ));
    }

    #[test]
    fn rewrite_instantiation_and_strategy_respect_term_variable_names() {
        let r = rule(
            app("f", [var("x"), var("y")]),
            app("pair", [var("x"), var("y")]),
        );
        let inner = app("f", [var("y"), constant("a")]);
        let outer = app("wrapper", [inner.clone()]);
        assert_eq!(rewrite_at(&outer, &[], &r, &limits()).unwrap(), None);
        assert_eq!(
            rewrite_at(&outer, &[0], &r, &limits()).unwrap(),
            Some(app("wrapper", [app("pair", [var("y"), constant("a")])])),
        );
        assert!(matches!(
            rewrite_at(&outer, &[1], &r, &limits()),
            Err(LogicError::InvalidInput(_))
        ));
        let first = rule(constant("a"), constant("b"));
        let second = rule(constant("a"), constant("c"));
        assert_eq!(
            normalize(&outer, &[r, first, second], &limits()).unwrap(),
            app("wrapper", [app("pair", [var("y"), constant("b")])])
        );
    }

    #[test]
    fn exact_and_wildcard_paths_keep_rule_priority_and_recheck_ancestors() {
        let a = constant("a");
        let b = constant("b");
        let looping = constant("loop");
        let subject = app("pair", [a.clone(), looping.clone()]);
        let mut rules = [
            rule(a, b.clone()),
            rule(looping.clone(), looping.clone()),
            rule(app("pair", [b.clone(), looping]), constant("specific")),
            rule(app("pair", [b, var("x")]), constant("general")),
        ];
        assert_eq!(
            normalize(&subject, &rules, &limits()).unwrap(),
            constant("specific")
        );
        rules.swap(2, 3);
        assert_eq!(
            normalize(&subject, &rules, &limits()).unwrap(),
            constant("general")
        );
    }

    #[test]
    fn indexed_overlaps_agree_with_pairwise_unification_on_nested_patterns() {
        let patterns = [
            var("x"),
            constant("a"),
            constant("b"),
            app("g", [var("x")]),
            app("g", [app("g", [constant("a")])]),
        ];
        let mut rules = Vec::new();
        for first in &patterns {
            for second in &patterns {
                rules.push(rule(
                    app("pair", [first.clone(), second.clone()]),
                    constant("r"),
                ));
            }
        }
        let mut expected = Vec::new();
        let mut budget = Budget::new(&limits());
        for (i, outer) in rules.iter().enumerate() {
            for (j, inner) in rules.iter().enumerate() {
                let inner = rename(inner.lhs(), "fresh:", &mut budget).unwrap();
                if i != j && unify(outer.lhs(), &inner, &limits()).is_ok() {
                    expected.push((i, j));
                }
            }
        }
        let actual: Vec<_> = critical_pairs(&rules, &limits())
            .unwrap()
            .into_iter()
            .map(|p| (p.outer_rule, p.inner_rule))
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn in_place_rewrites_check_the_whole_term_after_each_step() {
        let rules = [
            rule(constant("a"), constant("b")),
            rule(
                constant("b"),
                app("g", [constant("c"), constant("c"), constant("c")]),
            ),
        ];
        let subject = app("f", [constant("a"), constant("a"), constant("a")]);
        for limit in [limits().with_max_nodes(5), limits().with_max_depth(2)] {
            assert!(matches!(
                normalize(&subject, &rules, &limit),
                Err(LogicError::LimitExceeded(_))
            ));
        }
    }

    #[test]
    fn malformed_rules_and_inconsistent_signatures_are_rejected() {
        assert!(matches!(
            Rule::new(&var("x"), &constant("a"), &limits()),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            Rule::new(&app("f", [var("x")]), &var("y"), &limits()),
            Err(LogicError::InvalidInput(_))
        ));
        let f0 = rule(constant("f"), constant("a"));
        let f1 = rule(app("f", [var("x")]), var("x"));
        assert!(matches!(
            critical_pairs(&[f0, f1], &limits()),
            Err(LogicError::InvalidInput(_))
        ));
    }

    #[test]
    fn critical_pairs_rename_apart_and_include_proper_self_overlaps() {
        let r0 = rule(app("f", [var("x")]), constant("b"));
        let r1 = rule(app("f", [app("g", [var("x")])]), constant("c"));
        let hits = critical_pairs(&[r0, r1], &limits()).unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!((hits[0].outer_rule, hits[0].inner_rule), (0, 1));
        assert!(hits[0].position.is_empty());
        assert_eq!(
            (&hits[0].left, &hits[0].right),
            (&constant("b"), &constant("c"))
        );

        let r = rule(app("f", [app("f", [var("x")])]), app("g", [var("x")]));
        let hits = critical_pairs(&[r], &limits()).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!((hits[0].outer_rule, hits[0].inner_rule), (0, 0));
        assert_eq!(hits[0].position, [0]);
        let common = var("inner:x");
        assert_eq!(hits[0].left, app("g", [app("f", [common.clone()])]));
        assert_eq!(hits[0].right, app("f", [app("g", [common])]));
    }

    #[test]
    fn critical_pairs_retain_all_distinct_nonvariable_positions() {
        let r0 = rule(app("pair", [constant("a"), constant("a")]), constant("b"));
        let r1 = rule(constant("a"), constant("c"));
        let hits = critical_pairs(&[r0, r1], &limits()).unwrap();
        assert_eq!(
            hits.iter()
                .map(|cp| cp.position.as_slice())
                .collect::<Vec<_>>(),
            [&[0], &[1]]
        );
        assert_eq!(hits[0].right, app("pair", [constant("c"), constant("a")]));
        assert_eq!(hits[1].right, app("pair", [constant("a"), constant("c")]));
    }

    #[test]
    fn certified_confluence_covers_joinable_overlaps_and_nonlinear_variable_peaks() {
        let a = constant("a");
        let fxx = app("f", [var("x"), var("x")]);
        let rules = [
            rule(fxx, a.clone()),
            rule(constant("b"), constant("c")),
            rule(app("f", [constant("b"), constant("b")]), constant("c")),
            rule(a.clone(), constant("c")),
        ];
        let order = ReductionOrder::lpo(&["f", "b", "a", "c"], &limits()).unwrap();
        assert_eq!(
            check_confluence(&rules, &order, &limits()).unwrap(),
            Confluence::Confluent
        );
        assert_eq!(
            normalize(&app("f", [constant("b"), constant("b")]), &rules, &limits()).unwrap(),
            constant("c")
        );
    }

    #[test]
    fn divergent_normal_forms_are_a_witness_even_when_both_peaks_can_join() {
        let rules = [
            rule(constant("a"), constant("b")),
            rule(constant("a"), constant("c")),
            rule(constant("b"), constant("d")),
            rule(constant("b"), constant("e")),
            rule(constant("c"), constant("e")),
        ];
        let order = ReductionOrder::lpo(&["a", "b", "c", "d", "e"], &limits()).unwrap();
        let result = check_confluence(&rules, &order, &limits()).unwrap();
        let Confluence::NonConfluent {
            pair,
            left_normal_form,
            right_normal_form,
        } = result
        else {
            panic!("missing witness")
        };
        assert_eq!((pair.left, pair.right), (constant("b"), constant("c")));
        assert_eq!(
            (left_normal_form, right_normal_form),
            (constant("d"), constant("e"))
        );
    }

    #[test]
    fn confluence_matches_exhaustive_reachability_on_four_constant_dags() {
        const N: usize = 4;
        let symbols = ["a", "b", "c", "d"];
        let order = ReductionOrder::lpo(&symbols, &limits()).unwrap();
        let edges: Vec<_> = (0..N)
            .flat_map(|i| (i + 1..N).map(move |j| (i, j)))
            .collect();
        for mask in 0..(1 << edges.len()) {
            let mut rules = Vec::new();
            let mut reachable = [[false; N]; N];
            let mut terminal = [true; N];
            for (i, row) in reachable.iter_mut().enumerate() {
                row[i] = true;
            }
            for (bit, &(i, j)) in edges.iter().enumerate() {
                if mask & (1 << bit) != 0 {
                    terminal[i] = false;
                    reachable[i][j] = true;
                    rules.push(rule(constant(symbols[i]), constant(symbols[j])));
                }
            }
            for k in 0..N {
                let via = reachable[k];
                for row in &mut reachable {
                    if row[k] {
                        for (reaches, edge) in row.iter_mut().zip(via) {
                            *reaches |= edge;
                        }
                    }
                }
            }
            let expected = reachable
                .iter()
                .all(|row| row.iter().zip(terminal).filter(|(r, t)| **r && *t).count() == 1);
            let verdict = check_confluence(&rules, &order, &limits()).unwrap();
            assert_eq!(
                matches!(verdict, Confluence::Confluent),
                expected,
                "edge mask {mask:#b}"
            );
            if let Confluence::NonConfluent {
                pair,
                left_normal_form,
                right_normal_form,
            } = verdict
            {
                let index = |term: &Term| {
                    symbols
                        .iter()
                        .position(|name| constant(name) == *term)
                        .unwrap()
                };
                let source = index(rules[pair.outer_rule].lhs());
                let left = index(&left_normal_form);
                let right = index(&right_normal_form);
                assert_ne!(left, right);
                assert!(terminal[left] && terminal[right]);
                assert!(reachable[source][left] && reachable[source][right]);
            }
        }
    }

    #[test]
    fn limits_fail_closed_on_looping_and_expanding_reductions() {
        let small = LogicLimits {
            max_steps: 128,
            ..limits()
        };
        let a = constant("a");
        let looping = rule(a.clone(), a.clone());
        assert!(matches!(
            normalize(&a, std::slice::from_ref(&looping), &small),
            Err(LogicError::LimitExceeded("work steps"))
        ));
        let order = ReductionOrder::lpo(&["a"], &limits()).unwrap();
        assert!(matches!(
            check_confluence(&[looping], &order, &limits()),
            Err(LogicError::InvalidInput(_))
        ));
        let duplication = rule(app("f", [var("x")]), app("g", [var("x"), var("x")]));
        let subject = app("f", [app("h", [a])]);
        let small = LogicLimits {
            max_nodes: 4,
            ..limits()
        };
        assert!(matches!(
            normalize(&subject, &[duplication], &small),
            Err(LogicError::LimitExceeded("structure size"))
        ));
    }

    #[test]
    fn limits_bound_expanded_unifiers_not_only_input_depth() {
        let x = var("x");
        let y = var("y");
        let left = app("pair", [x, y.clone()]);
        let right = app("pair", [app("f", [y]), app("g", [constant("a")])]);
        let shallow = LogicLimits {
            max_depth: 2,
            ..limits()
        };
        let deeper_left = app("pair", [var("x"), var("y"), var("z")]);
        let deeper_right = app(
            "pair",
            [
                app("f", [var("y")]),
                app("g", [var("z")]),
                app("h", [constant("a")]),
            ],
        );
        assert!(matches!(
            unify(&left, &right, &shallow),
            Err(UnificationError::Logic(LogicError::LimitExceeded("depth")))
        ));
        let depth_three = LogicLimits {
            max_depth: 3,
            ..limits()
        };
        assert!(matches!(
            unify(&deeper_left, &deeper_right, &depth_three),
            Err(UnificationError::Logic(LogicError::LimitExceeded("depth")))
        ));
    }

    fn limits() -> LogicLimits {
        LogicLimits::default()
    }

    fn var(name: &str) -> Term {
        Term::Var(name.into())
    }

    fn constant(name: &str) -> Term {
        Term::App(name.into(), vec![])
    }

    fn app<const N: usize>(name: &str, terms: [Term; N]) -> Term {
        Term::App(name.into(), Vec::from(terms))
    }

    fn rule(lhs: Term, rhs: Term) -> Rule {
        Rule::new(&lhs, &rhs, &limits()).unwrap()
    }
}
