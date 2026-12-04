//! Chomsky–Schützenberger polynomial systems and their least series solution.
use super::{CfgError, ContextFreeGrammar, Symbol};
use num_bigint::BigUint;
use num_traits::{One, Zero};
use std::collections::BTreeMap;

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
impl ContextFreeGrammar {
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
