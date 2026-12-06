use std::{cell::RefCell, sync::Arc};

use symrs_core::Symbol;

use crate::rule::{BoundRules, CompiledRule};

/// Compile slices of rule descriptors into a stable, rank-ordered rule table.
/// Equal ranks retain their order across and within slices.
#[macro_export]
macro_rules! rule_set {
    ($vis:vis static $name:ident = $($group:expr),* $(,)?) => {
        $vis static $name: $crate::RuleSet<{ $crate::RuleSet::<0>::rule_count(&[$($group),*]) }> =
            $crate::rule_set![$($group),*];
    };
    ($($group:expr),* $(,)?) => {{
        const GROUPS: &[&[$crate::CompiledRule]] = &[$($group),*];
        const ORDERED: $crate::RuleSet<{ $crate::RuleSet::<0>::rule_count(GROUPS) }> =
            $crate::RuleSet::from_groups(GROUPS);
        ORDERED
    }};
}

/// A rule table ordered at compile time. No run-time sorting or parsing occurs.
#[derive(Debug)]
pub struct RuleSet<const N: usize> {
    ordered: [CompiledRule; N],
}

const STANDARD_RULE_COUNT: usize = RuleSet::<0>::rule_count(&crate::rules::GROUPS);

impl RuleSet<STANDARD_RULE_COUNT> {
    const STANDARD: Self = Self::from_groups(&crate::rules::GROUPS);

    /// The compile-time Rust textbook and curated RUBI rules, without static-IR fallback.
    pub const fn standard() -> &'static Self {
        &Self::STANDARD
    }

    pub(crate) fn bind_standard(variable: &Symbol) -> Arc<BoundRules> {
        // Each thread keeps one pure binding of the immutable standard descriptors.
        // Batches still share each bound table across all their workers.
        thread_local! {
            static LAST: RefCell<Option<(Symbol, Arc<BoundRules>)>> = const { RefCell::new(None) };
        }
        LAST.with(|slot| {
            let mut slot = slot.borrow_mut();
            if let Some((bound_variable, rules)) = &*slot
                && bound_variable == variable
            {
                return Arc::clone(rules);
            }
            let rules = Arc::new(Self::standard().bind_indexed(variable));
            *slot = Some((variable.clone(), Arc::clone(&rules)));
            rules
        })
    }
}

const _: () = assert!(STANDARD_RULE_COUNT >= 300);

impl<const N: usize> RuleSet<N> {
    #[doc(hidden)]
    pub const fn rule_count(groups: &[&[CompiledRule]]) -> usize {
        let mut count = 0;
        let mut group = 0;
        while group < groups.len() {
            count += groups[group].len();
            group += 1;
        }
        count
    }

    #[doc(hidden)]
    pub const fn from_groups(groups: &[&[CompiledRule]]) -> Self {
        // The array is filled within the constructor; the placeholder never escapes.
        assert!(Self::rule_count(groups) == N, "incorrect rule count");
        let mut ordered = [CompiledRule::EMPTY; N];
        let mut index = 0;
        let mut group = 0;
        while group < groups.len() {
            let mut item = 0;
            while item < groups[group].len() {
                let rule = groups[group][item];
                let mut other = 0;
                let (name, priority) = rule.identity();
                while other < index {
                    assert!(
                        !same_id(ordered[other].identity().0, name),
                        "duplicate integration rule id"
                    );
                    other += 1;
                }
                let mut pos = index;
                while pos > 0 && ordered[pos - 1].identity().1 < priority {
                    ordered[pos] = ordered[pos - 1];
                    pos -= 1;
                }
                ordered[pos] = rule;
                index += 1;
                item += 1;
            }
            group += 1;
        }
        Self { ordered }
    }

    pub(crate) fn bind(&self, variable: &Symbol) -> BoundRules {
        self.bind_with_index(variable, false)
    }

    pub(crate) fn bind_indexed(&self, variable: &Symbol) -> BoundRules {
        self.bind_with_index(variable, true)
    }

    fn bind_with_index(&self, variable: &Symbol, indexed: bool) -> BoundRules {
        BoundRules::new(
            self.ordered
                .iter()
                .map(|rule| rule.bind(variable))
                .collect(),
            indexed,
        )
    }
}

const fn same_id(left: &str, right: &str) -> bool {
    let a = left.as_bytes();
    let b = right.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}
