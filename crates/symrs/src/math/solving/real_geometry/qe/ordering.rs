//! Brown variable ranking for cylindrical algebraic decomposition.

use std::{cmp::Reverse, collections::HashMap, mem::discriminant};

use crate::{Polynomial, Symbol};

use super::super::formula::Quantifier;

/// Orders a freely permutable block of variables for cylindrical algebraic decomposition.
///
/// The result has the same variables, ordered from base to fiber: CAD eliminates
/// the last variable first. Brown’s rule eliminates variables in increasing
/// lexicographic order of (maximum degree in the variable, maximum total degree
/// of a monomial containing it, number of monomials containing it). All three
/// measures are taken across the input polynomials. Equal scores retain their
/// relative order in `variables` in the returned CAD order.
///
/// Call this separately on any blocks that must not be interleaved or moved,
/// and leave fixed variables in place.
pub fn choose_variable_order(polynomials: &[Polynomial], variables: &[Symbol]) -> Vec<Symbol> {
    let mut order = variables.to_vec();
    if order.len() > 1 {
        BrownScores::new(polynomials).sort_block_by(&mut order, |variable| variable);
    }
    order
}

pub(super) fn order_quantifier_blocks(polynomials: &[Polynomial], prefix: &mut [Quantifier]) {
    let mut scores = None;
    for block in prefix.chunk_by_mut(|left, right| discriminant(left) == discriminant(right)) {
        if block.len() > 1 {
            scores
                .get_or_insert_with(|| BrownScores::new(polynomials))
                .sort_block_by(block, Quantifier::variable);
        }
    }
}

struct BrownScores<'a>(HashMap<&'a Symbol, Score>);

impl<'a> BrownScores<'a> {
    fn new(polynomials: &'a [Polynomial]) -> Self {
        let mut scores: HashMap<_, Score> = HashMap::new();
        for polynomial in polynomials {
            for (powers, _) in polynomial.terms() {
                let total_degree = powers.iter().map(|&power| u128::from(power)).sum();
                for (variable, &power) in polynomial.variables().iter().zip(powers) {
                    if power != 0 {
                        let score = scores.entry(variable).or_default();
                        score.degree = score.degree.max(power);
                        score.total_degree = score.total_degree.max(total_degree);
                        score.terms += 1;
                    }
                }
            }
        }
        Self(scores)
    }

    fn sort_block_by<T>(&self, block: &mut [T], variable: impl Fn(&T) -> &Symbol) {
        block.sort_by_cached_key(|item| {
            Reverse(self.0.get(variable(item)).copied().unwrap_or_default())
        });
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Score {
    degree: u32,
    total_degree: u128,
    terms: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    #[test]
    fn brown_criteria_are_lexicographic_in_elimination_order() {
        let [a, b, c, d, e, f, g] = ["a", "b", "c", "d", "e", "f", "g"].map(Symbol::new);
        let input = [
            Polynomial::from_expr(&Expr::add([
                power(&a, 4),
                Expr::mul([power(&b, 3), power(&c, 2)]),
                power(&d, 2),
                power(&e, 2),
                power(&f, 2),
            ]))
            .unwrap(),
            Polynomial::from_expr(&Expr::symbol(d.name())).unwrap(),
        ];
        let proposed = [
            g.clone(),
            f.clone(),
            e.clone(),
            d.clone(),
            c.clone(),
            b.clone(),
            a.clone(),
        ];
        assert_eq!(
            choose_variable_order(&input, &proposed),
            [a, b, c, d, f, e, g]
        );
    }

    #[test]
    fn brown_order_is_local_to_maximal_quantifier_blocks() {
        use Quantifier::{Exists, ForAll};

        let [a, b, c, d] = ["a", "b", "c", "d"].map(Symbol::new);
        let input = [Polynomial::from_expr(&Expr::add([
            Expr::symbol(a.name()),
            power(&b, 2),
            power(&c, 3),
            power(&d, 4),
        ]))
        .unwrap()];
        let mut prefix = [
            Exists(a.clone()),
            Exists(b.clone()),
            ForAll(c.clone()),
            ForAll(d.clone()),
        ];
        order_quantifier_blocks(&input, &mut prefix);
        assert_eq!(prefix, [Exists(b), Exists(a), ForAll(d), ForAll(c)]);
    }

    fn power(variable: &Symbol, degree: i32) -> Expr {
        Expr::pow(Expr::symbol(variable.name()), degree).unwrap()
    }
}
