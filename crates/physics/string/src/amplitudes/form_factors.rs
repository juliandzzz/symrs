//! The analytic four-point form factors, with the Yang–Mills or gravity poles stripped.
//! At order `n` every term is homogeneous of degree `n` in `s,t` and zeta weight `n`.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Expr;

/// Coefficients in Q[s,t,ζ(2),ζ(3),…] from order zero through the truncation order.
/// Zeta products are formal and commutative; no multiple-zeta reduction is implicit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FormFactorSeries {
    by_order: Vec<WeightPolynomial>,
}

type WeightPolynomial = BTreeMap<(u32, Vec<u32>), BigRational>;

impl FormFactorSeries {
    /// Exact terms `(s_power, t_power, sorted_zeta_indices, coefficient)`; `None` outside the truncation.
    pub fn terms(
        &self,
        order: u32,
    ) -> Option<impl Iterator<Item = (u32, u32, &[u32], &BigRational)>> {
        Some(
            self.by_order
                .get(order as usize)?
                .iter()
                .map(move |((s, zetas), coefficient)| {
                    (*s, order - s, zetas.as_slice(), coefficient)
                }),
        )
    }

    /// Apply the single-valued map on products of depth-one zetas and fix `s,t`.
    /// This subalgebra needs no weight cutoff: even zetas vanish and odd zetas double.
    pub fn single_valued(&self) -> Self {
        let by_order = self
            .by_order
            .iter()
            .map(|p| {
                p.iter()
                    .filter(|((_, z), _)| z.iter().all(|k| !k.is_multiple_of(2)))
                    .map(|(monomial, c)| {
                        (monomial.clone(), c * (BigInt::one() << monomial.1.len()))
                    })
                    .collect()
            })
            .collect();
        Self { by_order }
    }

    /// The α′-coefficient as a canonical SymRS expression with symbols `s`, `t` and function `zeta`.
    pub fn coefficient(&self, order: u32) -> Option<Expr> {
        Some(Expr::add(self.terms(order)?.map(|(s, t, zetas, c)| {
            let mut factors = vec![Expr::from_normalized_rational(c.clone())];
            for (name, power) in [("s", s), ("t", t)] {
                if power > 0 {
                    factors.push(
                        Expr::pow(Expr::symbol(name), power)
                            .expect("a positive integer power is defined"),
                    );
                }
            }
            factors.extend(
                zetas
                    .iter()
                    .map(|&k| Expr::apply("zeta", [Expr::integer(k)])),
            );
            Expr::mul(factors)
        })))
    }
}

/// Taylor expansion of Γ(1−α′s)Γ(1−α′t)/Γ(1−α′(s+t)) through inclusive `order`.
pub fn veneziano(order: u32) -> FormFactorSeries {
    gamma_ratio(order, &[(1, 0, 1), (0, 1, 1), (1, 1, -1)])
}

/// Taylor expansion of ∏ Γ(1−α′x)/Γ(1+α′x) for x = s,t,u with u = −s−t.
pub fn virasoro_shapiro(order: u32) -> FormFactorSeries {
    gamma_ratio(
        order,
        &[
            (1, 0, 1),
            (0, 1, 1),
            (-1, -1, 1),
            (-1, 0, -1),
            (0, -1, -1),
            (1, 1, -1),
        ],
    )
}

// A triple (a,b,m) denotes Γ(1−α′(a s + b t))^m. The Euler-constant
// contribution cancels in each balanced ratio. Use F′ = F (log F)′.
fn gamma_ratio(order: u32, factors: &[(i8, i8, i8)]) -> FormFactorSeries {
    let logarithm: Vec<_> = (0..=order)
        .map(|k| weighted_logarithm(k, factors))
        .collect();
    let mut by_order = vec![BTreeMap::from([((0, Vec::new()), BigRational::one())])];
    for n in 1..=order {
        let mut polynomial = WeightPolynomial::new();
        for k in 2..=n {
            let shifts = &logarithm[k as usize];
            if shifts.is_empty() {
                continue;
            }
            for ((s, zetas), base) in &by_order[(n - k) as usize] {
                let mut indices = zetas.clone();
                let index = indices.partition_point(|&z| z <= k);
                indices.insert(index, k);
                for (j, shift) in shifts {
                    *polynomial.entry((s + j, indices.clone())).or_default() += base * shift;
                }
            }
        }
        polynomial.retain(|_, c| !c.is_zero());
        let n = BigInt::from(n);
        for c in polynomial.values_mut() {
            *c /= &n;
        }
        by_order.push(polynomial);
    }
    FormFactorSeries { by_order }
}

// Coefficients of k [α′^k]log(F)/ζ(k) via the binomial theorem.
fn weighted_logarithm(k: u32, factors: &[(i8, i8, i8)]) -> Vec<(u32, BigInt)> {
    let mut terms = Vec::new();
    let mut choose = BigInt::one();
    for j in 0..=k {
        let multiplicity: i32 = factors
            .iter()
            .map(|&(a, b, m)| i32::from(m) * i32::from(a).pow(j) * i32::from(b).pow(k - j))
            .sum();
        if multiplicity != 0 {
            terms.push((j, &choose * multiplicity));
        }
        if j < k {
            choose = choose * (k - j) / (j + 1);
        }
    }
    terms
}
