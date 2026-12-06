use std::cmp::Ordering;
use std::collections::{BTreeMap, btree_map::Entry};
use std::num::NonZeroU64;
use std::ops::ControlFlow;

use super::{Rule, Signature, Term, equal, rules_signature, walk};
use crate::{Budget, LogicError, LogicLimits};

/// A strict reduction order on terms over a ranked first-order signature.
///
/// LPO is the lexicographic path order with left-to-right argument status.
/// KBO is the Knuth–Bendix order with nonnegative symbol weights.
/// Both use an explicit symbol precedence and can leave terms incomparable.
#[derive(Clone, Debug)]
pub struct ReductionOrder {
    symbols: BTreeMap<String, Symbol>,
    variable_weight: Option<NonZeroU64>,
}

#[derive(Clone, Debug)]
struct Symbol {
    position: usize,
    weight: u64,
}

impl ReductionOrder {
    /// Constructs LPO from distinct function symbols, greatest first.
    ///
    /// The precedence must list every function symbol used in a comparison.
    /// Constants are function symbols of arity zero.
    ///
    /// # Errors
    ///
    /// Returns an error for duplicate symbols or an exhausted budget.
    pub fn lpo(precedence: &[&str], limits: &LogicLimits) -> Result<Self, LogicError> {
        Self::from_precedence(precedence.iter().map(|&name| (name, 0)), None, limits)
    }

    /// Constructs KBO from `(symbol, weight)` entries in decreasing precedence.
    ///
    /// All variables have the same positive `variable_weight`. When comparing
    /// terms, every used symbol must be listed, every constant must weigh at
    /// least `variable_weight`, and a zero-weight unary symbol must come first
    /// in the precedence, even if some listed symbols are unused.
    ///
    /// # Errors
    ///
    /// Returns an error for zero variable weight, duplicate symbols or an
    /// exhausted budget. Arity-dependent checks occur when terms are supplied.
    pub fn kbo(
        variable_weight: u64,
        precedence: &[(&str, u64)],
        limits: &LogicLimits,
    ) -> Result<Self, LogicError> {
        let variable_weight = NonZeroU64::new(variable_weight).ok_or_else(|| {
            LogicError::InvalidInput("KBO variable weight must be positive".into())
        })?;
        Self::from_precedence(precedence.iter().copied(), Some(variable_weight), limits)
    }

    /// Returns whether `left` is strictly greater than `right`.
    ///
    /// `false` includes equality, the reverse ordering, and incomparability.
    ///
    /// # Errors
    ///
    /// Returns an error for an inconsistent ranked signature, missing symbols,
    /// inadmissible weights, or an exhausted budget.
    pub fn greater(
        &self,
        left: &Term,
        right: &Term,
        limits: &LogicLimits,
    ) -> Result<bool, LogicError> {
        let mut budget = Budget::new(limits);
        let mut signature = Signature::default();
        signature.check(left, &mut budget)?;
        signature.check(right, &mut budget)?;
        self.validate_signature(&signature, &mut budget)?;
        self.greater_with(left, right, &mut budget)
    }

    /// Checks whether every rule strictly decreases, certifying termination.
    ///
    /// `false` means this order did not certify termination; it does not
    /// establish nontermination.
    ///
    /// # Errors
    ///
    /// Returns an error for an inconsistent ranked signature, missing symbols,
    /// inadmissible weights, or an exhausted budget.
    pub fn certifies_termination(
        &self,
        rules: &[Rule],
        limits: &LogicLimits,
    ) -> Result<bool, LogicError> {
        self.certifies_termination_with(rules, &mut Budget::new(limits))
    }

    pub(super) fn certifies_termination_with(
        &self,
        rules: &[Rule],
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        let signature = rules_signature(rules, budget)?;
        self.validate_signature(&signature, budget)?;
        for rule in rules {
            if !self.greater_with(rule.lhs(), rule.rhs(), budget)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn validate_signature(
        &self,
        signature: &Signature,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        for (name, &arity) in signature.arities() {
            budget.tick()?;
            let symbol = self.symbols.get(name).ok_or_else(|| {
                LogicError::InvalidInput(format!("symbol {name:?} is missing from the precedence"))
            })?;
            if let Some(variable_weight) = self.variable_weight {
                if arity == 0 && symbol.weight < variable_weight.get() {
                    return Err(LogicError::InvalidInput(format!(
                        "KBO constant {name:?} weighs less than a variable"
                    )));
                }
                if arity == 1 && symbol.weight == 0 && symbol.position != 0 {
                    return Err(LogicError::InvalidInput(format!(
                        "zero-weight unary symbol {name:?} is not greatest in the KBO precedence"
                    )));
                }
            }
        }
        Ok(())
    }

    // The terms must belong to a checked signature and satisfy the depth cap.
    pub(super) fn greater_with(
        &self,
        left: &Term,
        right: &Term,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        if let Some(weight) = self.variable_weight {
            self.kbo_greater(left, right, weight.get(), budget)
        } else {
            Ok(self.lpo_compare(left, right, &mut BTreeMap::new(), budget)? == Lpo::Greater)
        }
    }

    fn from_precedence<'a>(
        precedence: impl ExactSizeIterator<Item = (&'a str, u64)>,
        variable_weight: Option<NonZeroU64>,
        limits: &LogicLimits,
    ) -> Result<Self, LogicError> {
        let mut budget = Budget::new(limits);
        budget.nodes(precedence.len())?;
        let mut symbols = BTreeMap::new();
        for (position, (name, weight)) in precedence.enumerate() {
            budget.tick()?;
            budget.charge(name.len())?;
            match symbols.entry(name.to_owned()) {
                Entry::Vacant(slot) => {
                    slot.insert(Symbol { position, weight });
                }
                Entry::Occupied(_) => {
                    return Err(LogicError::InvalidInput(format!(
                        "duplicate symbol {name:?} in the precedence"
                    )));
                }
            }
        }
        Ok(Self {
            symbols,
            variable_weight,
        })
    }

    fn lpo_compare(
        &self,
        left: &Term,
        right: &Term,
        memo: &mut LpoMemo,
        budget: &mut Budget,
    ) -> Result<Lpo, LogicError> {
        budget.tick()?;
        if std::ptr::eq(left, right) {
            return Ok(Lpo::Equal);
        }
        let key = (std::ptr::from_ref(left), std::ptr::from_ref(right));
        if let Some(&answer) = memo.get(&key) {
            return Ok(answer);
        }
        let answer = self.lpo_compare_uncached(left, right, memo, budget)?;
        budget.nodes(memo.len() + 1)?;
        memo.insert(key, answer);
        Ok(answer)
    }

    fn lpo_compare_uncached(
        &self,
        left: &Term,
        right: &Term,
        memo: &mut LpoMemo,
        budget: &mut Budget,
    ) -> Result<Lpo, LogicError> {
        // Every recursive comparison replaces at least one side with a proper
        // subterm, so the stack is bounded by the sum of the checked depths.
        let (left_name, left_args) = match left {
            Term::App(name, args) => (name, args),
            Term::Var(left_name) => {
                let Term::Var(right_name) = right else {
                    return Ok(Lpo::Other);
                };
                budget.charge(left_name.len().min(right_name.len()))?;
                return Ok(if left_name == right_name {
                    Lpo::Equal
                } else {
                    Lpo::Other
                });
            }
        };
        if let Term::App(right_name, right_args) = right {
            budget.charge(left_name.len())?;
            budget.charge(right_name.len())?;
            let precedes = match self.compare_roots(left_name, right_name) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => {
                    let mut lex = Lpo::Equal;
                    for (left_arg, right_arg) in left_args.iter().zip(right_args) {
                        lex = self.lpo_compare(left_arg, right_arg, memo, budget)?;
                        if lex != Lpo::Equal {
                            break;
                        }
                    }
                    if lex == Lpo::Equal {
                        return Ok(Lpo::Equal);
                    }
                    lex == Lpo::Greater
                }
            };
            if precedes {
                let mut dominates = true;
                for arg in right_args {
                    if self.lpo_compare(left, arg, memo, budget)? != Lpo::Greater {
                        dominates = false;
                        break;
                    }
                }
                if dominates {
                    return Ok(Lpo::Greater);
                }
            }
        }
        for arg in left_args {
            if self.lpo_compare(arg, right, memo, budget)? != Lpo::Other {
                return Ok(Lpo::Greater);
            }
        }
        Ok(Lpo::Other)
    }

    fn kbo_greater(
        &self,
        mut left: &Term,
        mut right: &Term,
        variable_weight: u64,
        budget: &mut Budget,
    ) -> Result<bool, LogicError> {
        loop {
            let mut variable_balance = BTreeMap::new();
            let left_weight =
                self.kbo_weight(left, variable_weight, &mut variable_balance, 1, budget)?;
            let right_weight =
                self.kbo_weight(right, variable_weight, &mut variable_balance, -1, budget)?;
            budget.charge(variable_balance.len())?;
            if variable_balance.values().any(|&count| count < 0) {
                return Ok(false);
            }
            match left_weight.cmp(&right_weight) {
                Ordering::Greater => return Ok(true),
                Ordering::Less => return Ok(false),
                Ordering::Equal => {}
            }
            let Term::App(left_name, left_args) = left else {
                return Ok(false);
            };
            let Term::App(right_name, right_args) = right else {
                // Equal weight and the variable condition force a nonempty
                // chain of zero-weight unary symbols over this variable.
                return Ok(true);
            };
            match self.compare_roots(left_name, right_name) {
                Ordering::Greater => return Ok(true),
                Ordering::Less => return Ok(false),
                Ordering::Equal => {
                    let mut differing_pair = None;
                    for (left_arg, right_arg) in left_args.iter().zip(right_args) {
                        if !equal(left_arg, right_arg, budget)? {
                            differing_pair = Some((left_arg, right_arg));
                            break;
                        }
                    }
                    match differing_pair {
                        Some(pair) => (left, right) = pair,
                        None => return Ok(false),
                    }
                }
            }
        }
    }

    fn kbo_weight<'a>(
        &self,
        term: &'a Term,
        variable_weight: u64,
        variable_balance: &mut BTreeMap<&'a str, i128>,
        delta: i128,
        budget: &mut Budget,
    ) -> Result<u128, LogicError> {
        // At most usize::MAX nodes contribute per term, so u64 weights and
        // signed occurrence counts fit in u128 and i128, respectively.
        let mut weight = 0u128;
        let _ = walk(term, budget, |term, _, budget| {
            let node_weight = match term {
                Term::Var(name) => {
                    *variable_balance.entry(name.as_str()).or_insert(0) += delta;
                    budget.nodes(variable_balance.len())?;
                    variable_weight
                }
                Term::App(name, _) => self.symbols[name].weight,
            };
            weight += u128::from(node_weight);
            Ok(ControlFlow::<()>::Continue(()))
        })?;
        Ok(weight)
    }

    fn compare_roots(&self, left: &str, right: &str) -> Ordering {
        self.symbols[right]
            .position
            .cmp(&self.symbols[left].position)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lpo {
    Equal,
    Greater,
    Other,
}

// Addresses identify borrowed occurrences within one comparison only.
type LpoMemo = BTreeMap<(*const Term, *const Term), Lpo>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpo_has_the_subterm_property_without_ordering_distinct_variables() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["g", "f"], &limits).unwrap();
        let x = var("x");
        let y = var("y");
        let gx = app("g", [x.clone()]);
        let fgx = app("f", [gx.clone()]);
        assert!(order.greater(&fgx, &gx, &limits).unwrap());
        assert!(order.greater(&fgx, &x, &limits).unwrap());
        assert!(!order.greater(&fgx, &y, &limits).unwrap());
        assert!(!order.greater(&x, &fgx, &limits).unwrap());
        assert!(!order.greater(&x, &y, &limits).unwrap());
        assert!(!order.greater(&fgx, &fgx.clone(), &limits).unwrap());
    }

    #[test]
    fn lpo_root_precedence_can_outweigh_term_size() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f", "g", "a"], &limits).unwrap();
        let a = app("a", []);
        let left = app("f", [a.clone()]);
        let right = app("g", [app("g", [app("g", [a])])]);
        assert!(order.greater(&left, &right, &limits).unwrap());
        assert!(!order.greater(&right, &left, &limits).unwrap());
    }

    #[test]
    fn lpo_lexicographic_case_must_dominate_every_right_argument() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f", "b", "a"], &limits).unwrap();
        let a = app("a", []);
        let b = app("b", []);
        let left = app("f", [b.clone(), a.clone()]);
        let smaller = app("f", [a.clone(), b]);
        let not_smaller = app("f", [a, left.clone()]);
        assert!(order.greater(&left, &smaller, &limits).unwrap());
        assert!(!order.greater(&left, &not_smaller, &limits).unwrap());
        assert!(order.greater(&not_smaller, &left, &limits).unwrap());
    }

    #[test]
    fn kbo_compares_exact_weights_before_root_precedence() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::kbo(
            1,
            &[
                ("g", u64::MAX - 1),
                ("h", u64::MAX),
                ("f", u64::MAX),
                ("a", u64::MAX),
            ],
            &limits,
        )
        .unwrap();
        let a = app("a", []);
        let f = app("f", [a.clone()]);
        let g = app("g", [a.clone()]);
        let h = app("h", [a]);
        assert!(order.greater(&f, &g, &limits).unwrap());
        assert!(!order.greater(&g, &f, &limits).unwrap());
        assert!(order.greater(&h, &f, &limits).unwrap());
    }

    #[test]
    fn kbo_checks_variable_multiplicity_before_comparing_weights() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::kbo(1, &[("f", 10), ("g", 1)], &limits).unwrap();
        let x = var("x");
        let left = app("f", [x.clone()]);
        let right = app("g", [x.clone(), x]);
        assert!(!order.greater(&left, &right, &limits).unwrap());
        assert!(!order.greater(&right, &left, &limits).unwrap());
        assert!(!order.greater(&left, &var("y"), &limits).unwrap());
    }

    #[test]
    fn kbo_same_root_uses_first_unequal_argument_with_its_own_variable_condition() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::kbo(1, &[("f", 1), ("b", 1), ("a", 1)], &limits).unwrap();
        let x = var("x");
        let y = var("y");
        let left = app("f", [x.clone(), y.clone()]);
        let right = app("f", [y, x.clone()]);
        assert!(!order.greater(&left, &right, &limits).unwrap());
        assert!(!order.greater(&right, &left, &limits).unwrap());
        let a = app("a", []);
        let b = app("b", []);
        let left = app("f", [x.clone(), app("f", [b.clone(), a.clone()])]);
        let right = app("f", [x, app("f", [a, b])]);
        assert!(order.greater(&left, &right, &limits).unwrap());
        assert!(!order.greater(&right, &left, &limits).unwrap());
        assert!(!order.greater(&left, &left.clone(), &limits).unwrap());
    }

    #[test]
    fn kbo_accepts_equal_weight_unary_chain_and_nonmaximal_zero_weight_binary() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::kbo(1, &[("f", 0), ("g", 0)], &limits).unwrap();
        let x = var("x");
        let ff = app("f", [app("f", [x.clone()])]);
        let g = app("g", [x.clone(), x.clone()]);
        assert!(order.greater(&ff, &x, &limits).unwrap());
        assert!(!order.greater(&x, &ff, &limits).unwrap());
        assert!(order.greater(&g, &x, &limits).unwrap());
    }

    #[test]
    fn validates_explicit_precedence_and_arity_dependent_weights() {
        let limits = LogicLimits::default();
        let x = var("x");
        let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
        let f0 = app("f", []);
        let f1 = app("f", [x.clone()]);
        let g = app("g", []);
        assert!(matches!(
            order.greater(&f0, &f1, &limits),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            order.greater(&f0, &g, &limits),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            ReductionOrder::lpo(&["f", "f"], &limits),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            ReductionOrder::kbo(0, &[], &limits),
            Err(LogicError::InvalidInput(_))
        ));
        let order = ReductionOrder::kbo(2, &[("g", 1), ("f", 0)], &limits).unwrap();
        assert!(matches!(
            order.greater(&f1, &x, &limits),
            Err(LogicError::InvalidInput(_))
        ));
        assert!(matches!(
            order.greater(&g, &g, &limits),
            Err(LogicError::InvalidInput(_))
        ));
    }

    #[test]
    fn termination_requires_every_rule_to_decrease_in_the_same_order() {
        let limits = LogicLimits::default();
        let a = app("a", []);
        let b = app("b", []);
        let c = app("c", []);
        let ab = Rule::new(&a, &b, &limits).unwrap();
        let bc = Rule::new(&b, &c, &limits).unwrap();
        let b_to_a = Rule::new(&b, &a, &limits).unwrap();
        let lpo = ReductionOrder::lpo(&["a", "b", "c"], &limits).unwrap();
        assert!(lpo.certifies_termination(&[], &limits).unwrap());
        assert!(
            lpo.certifies_termination(&[ab.clone(), bc.clone()], &limits)
                .unwrap()
        );
        assert!(
            !lpo.certifies_termination(&[ab, b_to_a.clone()], &limits)
                .unwrap()
        );
        let kbo = ReductionOrder::kbo(2, &[("a", 2), ("b", 2), ("c", 2)], &limits).unwrap();
        assert!(
            kbo.certifies_termination(std::slice::from_ref(&bc), &limits)
                .unwrap()
        );
        let kbo = ReductionOrder::kbo(2, &[("a", 2), ("b", 2), ("c", 1)], &limits).unwrap();
        assert!(matches!(
            kbo.certifies_termination(&[b_to_a, bc], &limits),
            Err(LogicError::InvalidInput(_))
        ));
    }

    #[test]
    fn lpo_completes_at_the_checked_depth_boundary() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f", "g"], &limits).unwrap();
        let left = (1..limits.max_depth).fold(var("x"), |term, _| app("f", [term]));
        let right = (1..limits.max_depth).fold(var("y"), |term, _| app("g", [term]));
        assert!(!order.greater(&left, &right, &limits).unwrap());
    }

    #[test]
    fn resource_limits_never_become_negative_ordering_answers() {
        let limits = LogicLimits::default();
        let order = ReductionOrder::lpo(&["f"], &limits).unwrap();
        let tiny = LogicLimits {
            max_steps: 1,
            ..limits
        };
        assert!(matches!(
            ReductionOrder::lpo(&["f"], &tiny),
            Err(LogicError::LimitExceeded(_))
        ));
        let x = var("x");
        let fx = app("f", [x.clone()]);
        assert!(matches!(
            order.greater_with(&fx, &x, &mut Budget::new(&tiny)),
            Err(LogicError::LimitExceeded(_))
        ));
        let shallow = LogicLimits {
            max_depth: usize::MAX,
            ..limits
        };
        let deep = (0..160).fold(x.clone(), |term, _| app("f", [term]));
        assert!(matches!(
            order.greater(&deep, &x, &shallow),
            Err(LogicError::LimitExceeded("depth"))
        ));
    }

    fn var(name: &str) -> Term {
        Term::Var(name.into())
    }

    fn app(name: &str, args: impl Into<Vec<Term>>) -> Term {
        Term::App(name.into(), args.into())
    }
}
