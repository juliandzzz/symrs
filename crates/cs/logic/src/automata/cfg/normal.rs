//! Language-preserving simplification and Chomsky normal form.
use super::{ContextFreeGrammar, Symbol};
use std::collections::{BTreeMap, BTreeSet};

impl ContextFreeGrammar {
    pub fn nullable_symbols(&self) -> BTreeSet<String> {
        self.generating_symbols(false)
    }
    pub fn eliminate_unreachable(&self) -> Self {
        let reachable = self.reachable();
        Self::new(
            &self.start,
            self.productions()
                .filter(|(lhs, _)| reachable.contains(*lhs))
                .map(owned),
        )
    }
    pub fn eliminate_useless(&self) -> Self {
        let productive = self.generating_symbols(true);
        Self::new(
            &self.start,
            self.productions()
                .filter(|(lhs, rhs)| {
                    productive.contains(*lhs)
                        && rhs.iter().all(|s| is_generated(s, &productive, true))
                })
                .map(owned),
        )
        .eliminate_unreachable()
    }
    /// Preserves the empty word with a fresh start symbol whenever the original start is nullable.
    pub fn eliminate_epsilon(&self) -> Self {
        let nullable = self.nullable_symbols();
        let mut rules = BTreeMap::<String, BTreeSet<_>>::new();
        for (lhs, rhs) in self.productions() {
            let mut variants = BTreeSet::from([Vec::new()]);
            for item in rhs {
                let extended = variants
                    .iter()
                    .cloned()
                    .map(|mut prefix| {
                        prefix.push(item.clone());
                        prefix
                    })
                    .collect::<BTreeSet<_>>();
                variants = if is_generated(item, &nullable, false) {
                    &variants | &extended
                } else {
                    extended
                };
            }
            variants.remove(&[][..]);
            rules.entry(lhs.into()).or_default().extend(variants);
        }
        let start = if nullable.contains(&self.start) {
            let fresh = self.fresh_names().next();
            rules.insert(
                fresh.clone(),
                BTreeSet::from([vec![], vec![Symbol::NonTerminal(self.start.clone())]]),
            );
            fresh
        } else {
            self.start.clone()
        };
        Self { start, rules }
    }
    pub fn eliminate_unit(&self) -> Self {
        let mut rules = BTreeMap::<String, BTreeSet<_>>::new();
        for lhs in self.rules.keys() {
            let reachable = self.reachable_by(lhs, |rhs| match rhs {
                [Symbol::NonTerminal(name)] => vec![name.clone()],
                _ => Vec::new(),
            });
            for target in &reachable {
                if let Some(alternatives) = self.rules.get(target) {
                    rules.entry(lhs.clone()).or_default().extend(
                        alternatives
                            .iter()
                            .filter(|rhs| !matches!(rhs.as_slice(), [Symbol::NonTerminal(_)]))
                            .cloned(),
                    );
                }
            }
        }
        Self {
            start: self.start.clone(),
            rules,
        }
    }
    /// Returns a grammar for exactly the same language. Ambiguity need not be preserved.
    pub fn to_cnf(&self) -> Self {
        if self.is_cnf() {
            return self.clone();
        }
        self.eliminate_epsilon()
            .eliminate_unit()
            .eliminate_useless()
            .binarize()
    }
    fn generating_symbols(&self, terminals_allowed: bool) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        loop {
            let additions = self
                .productions()
                .filter(|(lhs, rhs)| {
                    !found.contains(*lhs)
                        && rhs
                            .iter()
                            .all(|s| is_generated(s, &found, terminals_allowed))
                })
                .map(|(lhs, _)| lhs.to_owned())
                .collect::<BTreeSet<_>>();
            if additions.is_empty() {
                return found;
            }
            found.extend(additions);
        }
    }
    fn reachable(&self) -> BTreeSet<String> {
        self.reachable_by(&self.start, |rhs| {
            rhs.iter()
                .filter_map(|s| match s {
                    Symbol::NonTerminal(name) => Some(name.clone()),
                    _ => None,
                })
                .collect()
        })
    }
    fn reachable_by(
        &self,
        start: &str,
        edges: impl Fn(&[Symbol]) -> Vec<String>,
    ) -> BTreeSet<String> {
        let mut found = BTreeSet::new();
        let mut pending = vec![start.to_owned()];
        while let Some(lhs) = pending.pop() {
            if let Some(group) = self.rules.get(&lhs)
                && !found.contains(&lhs)
            {
                pending.extend(group.iter().flat_map(|rhs| edges(rhs)));
            }
            found.insert(lhs);
        }
        found
    }
    fn binarize(&self) -> Self {
        let mut fresh = self.fresh_names();
        let mut terminals = BTreeMap::new();
        let mut rules = Vec::new();
        for (lhs, rhs) in self.productions() {
            if rhs.len() < 2 {
                rules.push(owned((lhs, rhs)));
                continue;
            }
            let mut sequence = rhs
                .iter()
                .map(|s| match s {
                    Symbol::Terminal(t) => {
                        let name = terminals.entry(t).or_insert_with(|| {
                            let name = fresh.next();
                            rules.push((name.clone(), vec![s.clone()]));
                            name
                        });
                        Symbol::NonTerminal(name.clone())
                    }
                    Symbol::NonTerminal(_) => s.clone(),
                })
                .collect::<Vec<_>>();
            let mut lhs = lhs.to_owned();
            let tail = sequence.split_off(sequence.len() - 2);
            for symbol in sequence {
                let rest = fresh.next();
                rules.push((lhs, vec![symbol, Symbol::NonTerminal(rest.clone())]));
                lhs = rest;
            }
            rules.push((lhs, tail));
        }
        Self::new(&self.start, rules)
    }
    fn fresh_names(&self) -> FreshName {
        let mut used = BTreeSet::from([self.start.clone()]);
        for (lhs, rhs) in self.productions() {
            used.insert(lhs.into());
            for item in rhs {
                if let Symbol::NonTerminal(name) = item {
                    used.insert(name.clone());
                }
            }
        }
        FreshName { used, index: 0 }
    }
}
struct FreshName {
    used: BTreeSet<String>,
    index: usize,
}
impl FreshName {
    fn next(&mut self) -> String {
        loop {
            let name = format!("__cnf{}", self.index);
            self.index += 1;
            if self.used.insert(name.clone()) {
                return name;
            }
        }
    }
}
fn is_generated(symbol: &Symbol, found: &BTreeSet<String>, terminals_allowed: bool) -> bool {
    match symbol {
        Symbol::Terminal(_) => terminals_allowed,
        Symbol::NonTerminal(n) => found.contains(n),
    }
}
fn owned((lhs, rhs): (&str, &[Symbol])) -> (String, Vec<Symbol>) {
    (lhs.into(), rhs.to_vec())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cnf_preserves_nullable_recursive_start_and_unit_cycles() {
        let n = |s: &str| Symbol::NonTerminal(s.into());
        let t = |s: &str| Symbol::Terminal(s.into());
        let g = ContextFreeGrammar::new(
            "S",
            [
                ("S".into(), vec![n("A")]),
                ("A".into(), vec![n("S")]),
                ("A".into(), vec![t("("), n("S"), t(")"), n("S")]),
                ("A".into(), vec![]),
                ("S".into(), vec![n("dead")]),
                ("__cnf0".into(), vec![t("dead")]),
            ],
        );
        assert_eq!(
            g.nullable_symbols(),
            BTreeSet::from(["S".into(), "A".into()])
        );
        assert_eq!(g.eliminate_useless().productions().count(), 4);
        let cnf = g.to_cnf();
        assert!(cnf.is_cnf());
        let empty: [&str; 0] = [];
        assert!(cnf.cyk_accepts(&empty));
        assert!(cnf.cyk_accepts(&["(", "(", ")", ")", "(", ")"]));
        assert!(!cnf.cyk_accepts(&["(", ")", ")", "("]));
    }
}
