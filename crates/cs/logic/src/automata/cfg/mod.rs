//! Context-free grammars, pushdown machines and exact algebraic counting.
mod normal;
mod pda;
mod series;
use num_bigint::BigUint;
use num_traits::{One, Zero};
pub use pda::{PdaAcceptance, PdaLimits, PdaTransition, PushdownAutomaton};
pub use series::{GeneratingFunctionSystem, PolynomialMonomial};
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
}
