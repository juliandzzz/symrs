use num_traits::ToPrimitive;
use symrs_algebra::RationalFunction;
use symrs_core::Expr;

use super::{QuantumGroupError, coefficients::Coefficient};
use crate::math::lie::{SimpleLieAlgebra, SimpleLieType};

/// One term c X_i^(degree-r) X_j X_i^r, with all exponents explicit.
#[derive(Clone, Debug)]
pub struct SerreTerm {
    pub coefficient: Expr,
    pub left_power: u32,
    pub right_power: u32,
}

/// The same polynomial relation holds for the E_i and F_i generators.
#[derive(Clone, Debug)]
pub struct SerreRelation {
    pub repeated_generator: usize,
    pub middle_generator: usize,
    pub terms: Vec<SerreTerm>,
}

/// The symmetric quantum integer [n]_q, regular at q=1.
pub fn q_number(n: i64, q: &Expr) -> Result<Expr, QuantumGroupError> {
    Ok(number(n, &RationalFunction::from_expr_algebraic(q)?)?.to_expr()?)
}

pub fn q_factorial(n: u32, q: &Expr) -> Result<Expr, QuantumGroupError> {
    Ok(factorial(n, &RationalFunction::from_expr_algebraic(q)?)?.to_expr()?)
}

pub fn q_binomial(n: u32, k: u32, q: &Expr) -> Result<Expr, QuantumGroupError> {
    Ok(binomial(n, k, &RationalFunction::from_expr_algebraic(q)?)?.to_expr()?)
}

pub fn q_serre_relations(
    kind: SimpleLieType,
    q: &Expr,
) -> Result<Vec<SerreRelation>, QuantumGroupError> {
    let algebra = SimpleLieAlgebra::new(kind)?;
    let cartan = algebra.cartan_matrix();
    let symmetrizer = algebra.symmetrizer();

    let denominator = symmetrizer
        .iter()
        .map(|d| d.denom().to_i64().expect("finite Cartan denominator"))
        .fold(1, |a, b| a * b / gcd(a, b));
    let q = RationalFunction::from_expr_algebraic(q)?;
    let mut relations = Vec::new();
    for (i, d) in symmetrizer.iter().enumerate() {
        let weight = (d * num_bigint::BigInt::from(denominator))
            .to_i64()
            .expect("finite Cartan symmetrizer");
        let parameter = q.signed_power(weight)?;
        for j in (0..cartan.len()).filter(|&j| j != i) {
            let degree =
                u32::try_from(1 - cartan[i][j]).expect("nonpositive off-diagonal Cartan entry");
            let mut terms = Vec::new();
            for r in 0..=degree {
                let value = binomial(degree, r, &parameter)?;
                terms.push(SerreTerm {
                    coefficient: (if r % 2 == 0 { value } else { value.neg() }).to_expr()?,
                    left_power: degree - r,
                    right_power: r,
                });
            }
            relations.push(SerreRelation {
                repeated_generator: i,
                middle_generator: j,
                terms,
            });
        }
    }
    Ok(relations)
}

pub(super) fn number<C: Coefficient>(n: i64, q: &C) -> Result<C, QuantumGroupError> {
    let magnitude = i64::try_from(n.unsigned_abs())
        .map_err(|_| QuantumGroupError::Invalid("q integer out of range"))?;
    let mut result = q.zero();
    for i in 0..magnitude {
        result = result.add(&q.signed_power(magnitude - 1 - i - i)?)?;
    }
    Ok(if n < 0 { result.neg() } else { result })
}

pub(super) fn factorial<C: Coefficient>(n: u32, q: &C) -> Result<C, QuantumGroupError> {
    (1..=n).try_fold(q.one(), |acc, i| acc.mul(&number(i64::from(i), q)?))
}

fn binomial(n: u32, k: u32, q: &RationalFunction) -> Result<RationalFunction, QuantumGroupError> {
    if k > n {
        return Ok(RationalFunction::zero());
    }
    let k = k.min(n - k);
    let mut row = vec![RationalFunction::zero(); k as usize + 1];
    row[0] = RationalFunction::one();
    for i in 1..=n {
        for j in (1..=k.min(i)).rev() {
            let left = q.signed_power(-i64::from(j))?.mul(&row[j as usize])?;
            let right = q
                .signed_power(i64::from(i - j))?
                .mul(&row[j as usize - 1])?;
            row[j as usize] = left.add(&right)?;
        }
    }
    Ok(row.pop().expect("nonempty q-Pascal row"))
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_quantum_integers_and_serre_classical_specialization() {
        let one = Expr::integer(1);
        assert_eq!(q_number(-4, &one).unwrap(), Expr::integer(-4));
        assert_eq!(q_factorial(5, &one).unwrap(), Expr::integer(120));
        assert_eq!(q_binomial(5, 2, &one).unwrap(), Expr::integer(10));
        let relations = q_serre_relations(SimpleLieType::G2, &one).unwrap();
        let quartic = relations.iter().find(|r| r.terms.len() == 5).unwrap();
        assert_eq!(
            quartic
                .terms
                .iter()
                .map(|t| t.coefficient.clone())
                .collect::<Vec<_>>(),
            [1, -4, 6, -4, 1].map(Expr::integer)
        );
    }
}
