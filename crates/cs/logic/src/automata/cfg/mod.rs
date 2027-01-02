//! Context-free grammars, pushdown machines and exact algebraic counting.
mod pda;
use num_bigint::BigUint;
use num_traits::{One, Zero};
pub use pda::{PdaAcceptance, PdaLimits, PdaTransition, PushdownAutomaton};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Symbol {
    Terminal(String),
    NonTerminal(String),
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ContextFreeGrammar {
    start: String,
    rules: BTreeMap<String, BTreeSet<Vec<Symbol>>>,
}
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CfgError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("CYK parse counting requires a grammar in Chomsky normal form")]
    NotCnf,
    #[error("invalid PDA state {0}")]
    InvalidState(usize),
    #[error("pushdown simulation exhausted its search limits")]
    PdaLimit,
    #[error("PDA conversion exceeded the candidate production budget")]
    PdaConversionLimit,
    #[error("generating function equations have infinitely many derivations in degree {0}")]
    InfiniteCoefficient(usize),
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct PolynomialMonomial {
    pub z_power: usize,
    pub factors: Vec<String>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratingFunctionSystem {
    start: String,
    equations: BTreeMap<String, BTreeMap<PolynomialMonomial, BigUint>>,
}

impl GeneratingFunctionSystem {
    pub fn equations(&self) -> &BTreeMap<String, BTreeMap<PolynomialMonomial, BigUint>> {
        &self.equations
    }
    /// Computes `[z^0]` through `[z^degree]` by degreewise least fixed points.
    pub fn coefficients(&self, degree: usize) -> Result<Vec<BigUint>, CfgError> {
        let mut table: BTreeMap<_, _> = self
            .equations
            .keys()
            .map(|name| (name.as_str(), vec![BigUint::zero(); degree + 1]))
            .collect();
        for k in 0..=degree {
            for round in 0..=self.equations.len() {
                symrs_core::check_cancelled()?;
                let next: BTreeMap<_, _> = self
                    .equations
                    .iter()
                    .map(|(lhs, poly)| {
                        let sum: BigUint = poly
                            .iter()
                            .map(|(monomial, count)| count * coefficient(monomial, k, &table))
                            .sum();
                        (lhs.as_str(), sum)
                    })
                    .collect();
                if next.iter().all(|(name, c)| table[name][k] == *c) {
                    break;
                }
                // A finite derivation cannot repeat a nonterminal along a same-degree path:
                // such a repeat can be pumped without consuming any extra terminals.
                if round == self.equations.len() {
                    return Err(CfgError::InfiniteCoefficient(k));
                }
                for (name, value) in next {
                    table
                        .get_mut(name)
                        .expect("equation table contains each lhs")[k] = value;
                }
            }
        }
        Ok(table
            .remove(self.start.as_str())
            .expect("system has a start equation"))
    }
}

impl ContextFreeGrammar {
    pub fn new(
        start: impl Into<String>,
        productions: impl IntoIterator<Item = (String, Vec<Symbol>)>,
    ) -> Self {
        let mut rules = BTreeMap::<_, BTreeSet<_>>::new();
        for (lhs, rhs) in productions {
            rules.entry(lhs).or_default().insert(rhs);
        }
        Self {
            start: start.into(),
            rules,
        }
    }
    pub fn start(&self) -> &str {
        &self.start
    }
    pub fn productions(&self) -> impl Iterator<Item = (&str, &[Symbol])> {
        self.rules
            .iter()
            .flat_map(|(lhs, group)| group.iter().map(move |rhs| (lhs.as_str(), rhs.as_slice())))
    }
    pub fn is_cnf(&self) -> bool {
        let start_nullable = self
            .rules
            .get(&self.start)
            .is_some_and(|group| group.contains(&[][..]));
        self.productions().all(|(lhs, rhs)| match rhs {
            [] => lhs == self.start,
            [Symbol::Terminal(_)] => true,
            [Symbol::NonTerminal(a), Symbol::NonTerminal(b)] => {
                !start_nullable || (a != &self.start && b != &self.start)
            }
            _ => false,
        })
    }
    pub fn cyk_accepts(&self, tokens: &[impl AsRef<str>]) -> bool {
        if self.is_cnf() {
            !self.count_cnf(tokens).is_zero()
        } else {
            !self.to_cnf().count_cnf(tokens).is_zero()
        }
    }
    /// Counts parse trees of this grammar, not those of a language-equivalent normalization.
    pub fn cyk_parse_count(&self, tokens: &[impl AsRef<str>]) -> Result<BigUint, CfgError> {
        if !self.is_cnf() {
            return Err(CfgError::NotCnf);
        }
        Ok(self.count_cnf(tokens))
    }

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

    /// Coefficients count derivations; for an unambiguous grammar these count words.
    pub fn chomsky_schutzenberger_equations(&self) -> GeneratingFunctionSystem {
        let mut equations = BTreeMap::<_, BTreeMap<_, BigUint>>::new();
        equations.entry(self.start.clone()).or_default();
        for (lhs, rhs) in self.eliminate_useless().productions() {
            let mut factors: Vec<_> = rhs
                .iter()
                .filter_map(|s| match s {
                    Symbol::NonTerminal(name) => Some(name.clone()),
                    _ => None,
                })
                .collect();
            let z_power = rhs.len() - factors.len();
            factors.sort_unstable();
            *equations
                .entry(lhs.into())
                .or_default()
                .entry(PolynomialMonomial { z_power, factors })
                .or_default() += 1u8;
        }
        GeneratingFunctionSystem {
            start: self.start.clone(),
            equations,
        }
    }

    fn count_cnf(&self, tokens: &[impl AsRef<str>]) -> BigUint {
        let n = tokens.len();
        if n == 0 {
            return if self
                .rules
                .get(&self.start)
                .is_some_and(|g| g.contains(&[][..]))
            {
                BigUint::one()
            } else {
                BigUint::zero()
            };
        }
        let mut chart = vec![vec![BTreeMap::<&str, BigUint>::new(); n + 1]; n];
        let mut binary = Vec::new();
        for (lhs, rhs) in self.productions() {
            match rhs {
                [Symbol::Terminal(t)] => {
                    for (i, w) in tokens.iter().enumerate() {
                        if t == w.as_ref() {
                            chart[i][1].insert(lhs, BigUint::one());
                        }
                    }
                }
                [Symbol::NonTerminal(a), Symbol::NonTerminal(b)] => {
                    binary.push((lhs, a.as_str(), b.as_str()))
                }
                [] => {}
                _ => unreachable!("grammar has already been validated as CNF"),
            }
        }
        for len in 2..=n {
            for start in 0..=n - len {
                let mut cell = BTreeMap::<_, BigUint>::new();
                for split in 1..len {
                    for &(lhs, a, b) in &binary {
                        if let (Some(left), Some(right)) = (
                            chart[start][split].get(a),
                            chart[start + split][len - split].get(b),
                        ) {
                            *cell.entry(lhs).or_default() += left * right;
                        }
                    }
                }
                chart[start][len] = cell;
            }
        }
        chart[0][n].remove(self.start.as_str()).unwrap_or_default()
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

fn coefficient(
    monomial: &PolynomialMonomial,
    degree: usize,
    table: &BTreeMap<&str, Vec<BigUint>>,
) -> BigUint {
    let Some(target) = degree.checked_sub(monomial.z_power) else {
        return BigUint::zero();
    };
    let mut product = vec![BigUint::zero(); target + 1];
    product[0] = BigUint::one();
    for factor in &monomial.factors {
        let values = &table[factor.as_str()];
        let mut next = vec![BigUint::zero(); target + 1];
        for (i, p) in product.iter().enumerate().filter(|(_, p)| !p.is_zero()) {
            for j in 0..=target - i {
                next[i + j] += p * &values[j];
            }
        }
        product = next;
    }
    product.pop().expect("product contains target coefficient")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ambiguous_cnf_counts_catalan_trees() {
        let s = Symbol::NonTerminal("S".into());
        let g = ContextFreeGrammar::new(
            "S",
            [
                ("S".into(), vec![s.clone(), s]),
                ("S".into(), vec![Symbol::Terminal("a".into())]),
            ],
        );
        for (n, expected) in [1u32, 1, 2, 5, 14, 42, 132].into_iter().enumerate() {
            assert_eq!(
                g.cyk_parse_count(&vec!["a"; n + 1]).unwrap(),
                BigUint::from(expected)
            );
        }
        let empty: [&str; 0] = [];
        assert!(!g.cyk_accepts(&empty));
        assert!(!g.cyk_accepts(&["a", "b"]));
    }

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

    fn paths(motzkin: bool) -> ContextFreeGrammar {
        let t = |s: &str| Symbol::Terminal(s.into());
        let s = Symbol::NonTerminal("S".into());
        let mut rules = vec![
            ("S".into(), vec![]),
            ("S".into(), vec![t("("), s.clone(), t(")"), s.clone()]),
        ];
        if motzkin {
            rules.push(("S".into(), vec![t("-"), s]));
        }
        ContextFreeGrammar::new("S", rules)
    }
    #[test]
    fn dyck_coefficients_are_catalan_and_match_word_enumeration() {
        let g = paths(false);
        let actual = g
            .chomsky_schutzenberger_equations()
            .coefficients(14)
            .unwrap();
        let expected = [1u32, 0, 1, 0, 2, 0, 5, 0, 14, 0, 42, 0, 132, 0, 429];
        assert_eq!(actual, expected.map(BigUint::from));
        let cnf = g.to_cnf();
        for (n, &count) in expected.iter().enumerate().take(9) {
            let accepted = (0..1 << n)
                .filter(|mask| {
                    let word: Vec<_> = (0..n)
                        .map(|k| if mask & (1 << k) == 0 { "(" } else { ")" })
                        .collect();
                    cnf.cyk_accepts(&word)
                })
                .count();
            assert_eq!(accepted, count as usize);
        }
    }
    #[test]
    fn motzkin_coefficients_and_nonproper_recursion() {
        let series = paths(true)
            .chomsky_schutzenberger_equations()
            .coefficients(7)
            .unwrap();
        assert_eq!(series, [1u32, 1, 2, 4, 9, 21, 51, 127].map(BigUint::from));
        let g = ContextFreeGrammar::new(
            "S",
            [
                ("S".into(), vec![]),
                ("S".into(), vec![Symbol::NonTerminal("S".into())]),
            ],
        );
        assert_eq!(
            g.chomsky_schutzenberger_equations().coefficients(3),
            Err(CfgError::InfiniteCoefficient(0))
        );
    }
}
