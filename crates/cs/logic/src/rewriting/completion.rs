//! Bounded Knuth–Bendix completion under an exact reduction order.

use std::collections::VecDeque;
use std::ops::ControlFlow;

use super::{
    Index, ReductionOrder, Rule, Signature, Term, equal, normalize_with, reduce, symbol_count,
    visit_overlaps,
};
use crate::{Budget, LogicError, LogicLimits};

/// The result of completing a finite set of equations under a fixed order.
#[derive(Debug)]
#[non_exhaustive]
pub enum CompletionOutcome {
    /// A terminating, confluent, interreduced system presenting the input equations.
    Convergent(Vec<Rule>),
    /// Completion could not make further progress. The two sides of this remaining
    /// equation are in normal form under the current rules and incomparable under
    /// the supplied order. This does not rule out a different completion strategy.
    Unorientable { left: Term, right: Term },
}

/// Attempts deterministic Knuth–Bendix completion under `order`.
///
/// Among orientable critical pairs, the pair with the fewest combined symbols
/// after normalization is selected first, with ties broken by traversal order.
///
/// A convergent result is certified by decreasing rules and a full scan of their
/// critical pairs, each of which reduces to a common term. The inference steps
/// preserve the equational theory of the input.
///
/// # Errors
///
/// Returns [`LogicError::InvalidInput`] for an inconsistent signature or an
/// order inadmissible on that signature, and [`LogicError::LimitExceeded`] when
/// resource limits prevent completion.
pub fn complete(
    equations: &[(Term, Term)],
    order: &ReductionOrder,
    limits: &LogicLimits,
) -> Result<CompletionOutcome, LogicError> {
    let mut budget = Budget::new(limits);
    budget.nodes(equations.len())?;
    let mut signature = Signature::default();
    for (left, right) in equations {
        signature.check(left, &mut budget)?;
        signature.check(right, &mut budget)?;
    }
    order.validate_signature(&signature, &mut budget)?;
    Completion {
        rules: Vec::new(),
        index: Index::default(),
        pending: VecDeque::new(),
        order,
        budget,
    }
    .run(equations)
}

struct Completion<'a> {
    rules: Vec<Rule>,
    index: Index,
    pending: VecDeque<(Term, Term)>,
    order: &'a ReductionOrder,
    budget: Budget,
}

impl Completion<'_> {
    fn run(mut self, equations: &[(Term, Term)]) -> Result<CompletionOutcome, LogicError> {
        for (left, right) in equations {
            self.process_equation(left, right)?;
        }
        let overlap = loop {
            self.retry_pending()?;
            match self.select_overlap()? {
                Simplified::Oriented(rule) => self.adjoin(rule)?,
                Simplified::Joined => break None,
                Simplified::Unorientable(left, right) => break Some((left, right)),
            }
        };
        Ok(match self.pending.pop_front().or(overlap) {
            Some((left, right)) => CompletionOutcome::Unorientable { left, right },
            None => CompletionOutcome::Convergent(self.rules),
        })
    }

    fn retry_pending(&mut self) -> Result<(), LogicError> {
        loop {
            let mut changed = false;
            for _ in 0..self.pending.len() {
                let (left, right) = self
                    .pending
                    .pop_front()
                    .expect("one obligation per iteration");
                changed |= self.process_equation(&left, &right)?;
            }
            if !changed {
                return Ok(());
            }
        }
    }

    fn process_equation(&mut self, left: &Term, right: &Term) -> Result<bool, LogicError> {
        match simplify(
            left,
            right,
            &self.rules,
            &self.index,
            self.order,
            &mut self.budget,
        )? {
            Simplified::Joined => Ok(false),
            Simplified::Unorientable(left, right) => {
                self.defer(left, right)?;
                Ok(false)
            }
            Simplified::Oriented(rule) => {
                self.adjoin(rule)?;
                Ok(true)
            }
        }
    }

    fn select_overlap(&mut self) -> Result<Simplified, LogicError> {
        let mut next = Simplified::Joined;
        let mut smallest = None;
        let _ = visit_overlaps(
            &self.rules,
            &self.index,
            &mut self.budget,
            |pair, budget| {
                let simplified = simplify(
                    &pair.left,
                    &pair.right,
                    &self.rules,
                    &self.index,
                    self.order,
                    budget,
                )?;
                match simplified {
                    Simplified::Oriented(ref rule) => {
                        let size = symbol_count(rule.lhs(), 1, budget)?
                            + symbol_count(rule.rhs(), 1, budget)?;
                        if smallest.is_none_or(|previous| size < previous) {
                            smallest = Some(size);
                            next = simplified;
                        }
                    }
                    Simplified::Unorientable(..) if matches!(next, Simplified::Joined) => {
                        budget.tick()?;
                        next = simplified;
                    }
                    _ => {}
                }
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok(next)
    }

    fn adjoin(&mut self, rule: Rule) -> Result<(), LogicError> {
        self.budget.nodes(self.rules.len() + 1)?;
        self.budget.tick()?;
        self.index
            .insert(self.rules.len(), rule.lhs(), &mut self.budget)?;
        self.rules.push(rule);
        let mut index = 0;
        while let Some(rule) = self.rules.get(index) {
            if let Some(lhs) = reduce(
                rule.lhs(),
                &self.rules,
                &self.index,
                Some(index),
                &mut self.budget,
            )? {
                // Collapse retains the original equation. swap_remove changes
                // rule priority, so rebuild before testing the swapped-in rule.
                let original = self.rules.swap_remove(index);
                self.index = Index::build(&self.rules, &mut self.budget)?;
                self.defer(lhs, original.rhs)?;
            } else {
                if let Some(rhs) = reduce(
                    rule.rhs(),
                    &self.rules,
                    &self.index,
                    Some(index),
                    &mut self.budget,
                )? {
                    self.rules[index].rhs = rhs;
                }
                index += 1;
            }
        }
        Ok(())
    }

    fn defer(&mut self, left: Term, right: Term) -> Result<(), LogicError> {
        self.budget.nodes(self.pending.len() + 1)?;
        self.budget.tick()?;
        self.pending.push_back((left, right));
        Ok(())
    }
}

enum Simplified {
    Joined,
    Oriented(Rule),
    Unorientable(Term, Term),
}

fn simplify(
    left: &Term,
    right: &Term,
    rules: &[Rule],
    index: &Index,
    order: &ReductionOrder,
    budget: &mut Budget,
) -> Result<Simplified, LogicError> {
    let left = normalize_with(left, rules, index, None, budget)?;
    let right = normalize_with(right, rules, index, None, budget)?;
    if equal(&left, &right, budget)? {
        Ok(Simplified::Joined)
    } else if order.greater_with(&left, &right, budget)? {
        Ok(Simplified::Oriented(Rule {
            lhs: left,
            rhs: right,
        }))
    } else if order.greater_with(&right, &left, budget)? {
        Ok(Simplified::Oriented(Rule {
            lhs: right,
            rhs: left,
        }))
    } else {
        Ok(Simplified::Unorientable(left, right))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapse_retains_the_original_equation_and_compose_reduces_the_tail() {
        let x = var("x");
        let a = app("a", []);
        let b = app("b", []);
        let gx = app("g", [x.clone()]);
        let fx = app("f", [x.clone()]);
        let rules = converge(
            &[
                (app("f", [a.clone()]), b.clone()),
                (gx.clone(), a.clone()),
                (x.clone(), fx.clone()),
            ],
            &["f", "g", "a", "b"],
        );
        assert_eq!(rules.len(), 3);
        for (left, right) in [(a, b.clone()), (gx, b), (fx, x)] {
            assert!(
                rules
                    .iter()
                    .any(|rule| rule.lhs() == &left && rule.rhs() == &right)
            );
        }
    }

    #[test]
    fn proper_self_overlap_generates_a_new_rule() {
        let x = var("x");
        let a = app("a", []);
        let rules = converge(&[(app("f", [app("f", [x])]), a.clone())], &["f", "a"]);
        assert_eq!(rules.len(), 2);
        let fa = app("f", [a.clone()]);
        assert!(
            rules
                .iter()
                .any(|rule| rule.lhs() == &fa && rule.rhs() == &a)
        );
    }

    #[test]
    fn selects_the_smallest_normalized_overlap_with_stable_ties() {
        let x = var("x");
        let a = app("a", []);
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f", "g", "h", "z", "a"], &limits).unwrap();
        let twice = |name| app(name, [app(name, [x.clone()])]);
        let rules = vec![
            Rule {
                lhs: twice("f"),
                rhs: app("g", [x.clone()]),
            },
            Rule {
                lhs: twice("h"),
                rhs: a.clone(),
            },
            Rule {
                lhs: twice("z"),
                rhs: a.clone(),
            },
        ];
        let mut budget = Budget::new(&limits);
        let mut completion = Completion {
            index: Index::build(&rules, &mut budget).unwrap(),
            rules,
            pending: VecDeque::new(),
            order: &order,
            budget,
        };
        let Simplified::Oriented(rule) = completion.select_overlap().unwrap() else {
            panic!("expected an orientable critical pair");
        };
        assert_eq!(rule.lhs(), &app("h", [a.clone()]));
        assert_eq!(rule.rhs(), &a);
    }

    #[test]
    fn a_later_overlap_resolves_previously_unorientable_obligations() {
        let x = var("x");
        let y = var("y");
        let a = app("a", []);
        let hxy = app("h", [x.clone(), y.clone()]);
        let hyx = app("h", [y.clone(), x.clone()]);
        let rules = converge(
            &[
                (hxy.clone(), hyx.clone()),
                (
                    app("p", [a.clone(), var("u"), x.clone(), y.clone()]),
                    hxy.clone(),
                ),
                (app("p", [var("v"), a.clone(), x.clone(), y.clone()]), hyx),
                (
                    app("r", [a.clone(), var("u"), x.clone(), y.clone()]),
                    hxy.clone(),
                ),
                (app("r", [var("v"), a.clone(), x, y]), a.clone()),
            ],
            &["p", "r", "h", "a"],
        );
        let normal = super::super::normalize(&hxy, &rules, &LogicLimits::default());
        assert_eq!(normal.unwrap(), a);
    }

    #[test]
    fn reports_an_unorientable_critical_pair_even_without_pending_input() {
        let x = var("x");
        let y = var("y");
        let a = app("a", []);
        let equations = [
            (
                app("p", [a.clone(), var("u"), x.clone(), y.clone()]),
                app("h", [x.clone(), y.clone()]),
            ),
            (
                app("p", [var("v"), a, x.clone(), y.clone()]),
                app("h", [y, x]),
            ),
        ];
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["p", "h", "a"], &limits).unwrap();
        let CompletionOutcome::Unorientable { left, right } =
            complete(&equations, &order, &limits).unwrap()
        else {
            panic!("expected a residual critical pair");
        };
        let (Term::App(lf, la), Term::App(rf, ra)) = (left, right) else {
            panic!("expected h applied to two distinct variables on each side");
        };
        assert_eq!((lf.as_str(), rf.as_str()), ("h", "h"));
        assert_eq!(la.len(), 2);
        assert_ne!(la[0], la[1]);
        assert_eq!(ra, [la[1].clone(), la[0].clone()]);
    }

    #[test]
    fn returns_the_stalled_input_equation_in_normal_form() {
        let x = var("x");
        let y = var("y");
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
        let equations = [
            (app("f", [x.clone()]), x.clone()),
            (app("f", [x.clone()]), y.clone()),
        ];
        let result = complete(&equations, &order, &limits).unwrap();
        assert!(
            matches!(result, CompletionOutcome::Unorientable { left, right } if left == x && right == y)
        );
    }

    #[test]
    fn validates_the_whole_signature_before_processing_equations() {
        let x = var("x");
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
        let malformed = [
            (app("f", [x.clone()]), x.clone()),
            (app("f", []), x.clone()),
        ];
        let unranked = [(app("g", [x.clone()]), x)];
        for equations in [&malformed[..], &unranked[..]] {
            assert!(matches!(
                complete(equations, &order, &limits),
                Err(LogicError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn resource_exhaustion_is_an_error_not_an_outcome() {
        let limits = LogicLimits::default();
        let limits_used = LogicLimits {
            max_steps: 1,
            ..limits
        };
        let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
        let x = var("x");
        let equations = [(app("f", [x.clone()]), x)];
        assert!(matches!(
            complete(&equations, &order, &limits_used),
            Err(LogicError::LimitExceeded(_))
        ));
    }

    fn converge(equations: &[(Term, Term)], precedence: &[&str]) -> Vec<Rule> {
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(precedence, &limits).unwrap();
        let outcome = complete(equations, &order, &limits).unwrap();
        let CompletionOutcome::Convergent(rules) = outcome else {
            panic!("unexpected outcome: {outcome:?}");
        };
        let mut budget = Budget::new(&limits);
        let trie = Index::build(&rules, &mut budget).unwrap();
        for (index, rule) in rules.iter().enumerate() {
            assert!(
                order
                    .greater_with(rule.lhs(), rule.rhs(), &mut budget)
                    .unwrap()
            );
            assert_eq!(
                &normalize_with(rule.lhs(), &rules, &trie, Some(index), &mut budget).unwrap(),
                rule.lhs()
            );
            assert_eq!(
                &normalize_with(rule.rhs(), &rules, &trie, None, &mut budget).unwrap(),
                rule.rhs()
            );
        }
        for (left, right) in equations {
            assert_eq!(
                normalize_with(left, &rules, &trie, None, &mut budget).unwrap(),
                normalize_with(right, &rules, &trie, None, &mut budget).unwrap(),
            );
        }
        assert_eq!(
            visit_overlaps(&rules, &trie, &mut budget, |pair, budget| {
                assert_eq!(
                    normalize_with(&pair.left, &rules, &trie, None, budget)?,
                    normalize_with(&pair.right, &rules, &trie, None, budget)?,
                );
                Ok(ControlFlow::Continue(()))
            })
            .unwrap(),
            ControlFlow::Continue(()),
        );
        rules
    }

    fn var(name: &str) -> Term {
        Term::Var(name.into())
    }

    fn app<const N: usize>(name: &str, args: [Term; N]) -> Term {
        Term::App(name.into(), args.into())
    }
}
