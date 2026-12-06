//! Exact entropy (nats), directed KL divergence, and Fisher information.

use symrs::math::{PredicateDecision, exact_less_or_equal, log_gamma};
use symrs::{SymbolicExprMatrix, digamma, polygamma};
use symrs_core::{DomainCondition, Expr, Symbol, free_symbols};

use super::expressions::{
    add, beta, binomial_mass, bounded_count, complement, div, exp, int, is_one, is_zero, log, mul,
    neg, one, pi, positive, pow, probability, rat, sub, zero,
};
use super::{Distribution, Law, ProbabilityError};

/// Shannon entropy for an explicit finite probability vector (using natural logs).
/// Symbolic vectors retain the constraint that their entries sum to one.
pub fn shannon_entropy(probabilities: &[Expr]) -> Result<Expr, ProbabilityError> {
    bounded_count(probabilities.len() as u64)?;
    let probabilities: Vec<_> = probabilities
        .iter()
        .cloned()
        .map(probability)
        .collect::<Result<_, _>>()?;
    let sum = add(probabilities.iter().cloned());
    if sum.as_rational().is_some() && !is_one(&sum) {
        return Err(ProbabilityError::InvalidParameter(
            "probabilities must sum to one",
        ));
    }
    let normalization =
        (!is_one(&sum)).then(|| DomainCondition::predicate("symrs::systems::unit_sum", [sum]));
    Ok(neg(add(probabilities.into_iter().map(xlogx))).with_conditions(normalization))
}

impl Distribution {
    /// Shannon entropy for counting laws and differential entropy for continuous laws.
    /// Poisson entropy uses a convergent exact series. `XLogX(x)` denotes the
    /// continuous extension of `x*log(x)` to zero.
    pub fn entropy(&self) -> Result<Expr, ProbabilityError> {
        if self.0.point_mass().is_some() {
            return Ok(self.0.guard(zero()));
        }
        Ok(self.0.guard(match &self.0 {
            Law::Normal(_, v) => normal_entropy(v),
            Law::LogNormal(m, v) => add([m.clone(), normal_entropy(v)]),
            Law::Exponential(r) => sub(one(), log(r.clone())),
            Law::Gamma(a, r) => gamma_entropy(a, r)?,
            Law::Beta(a, b) => {
                let s = add([a.clone(), b.clone()]);
                add([
                    log(beta(a, b)?),
                    mul([sub(one(), a.clone()), digamma(a)?]),
                    mul([sub(one(), b.clone()), digamma(b)?]),
                    mul([sub(s.clone(), int(2)), digamma(&s)?]),
                ])
            }
            Law::Uniform(_, _, width) => log(width.clone()),
            Law::ChiSquared(nu) => gamma_entropy(&mul([nu.clone(), rat(1, 2)]), &rat(1, 2))?,
            Law::Cauchy(_, s) => log(mul([int(4), pi(), s.clone()])),
            Law::Poisson(r) => poisson_entropy(r),
            Law::Geometric(p) => neg(add([
                log(p.clone()),
                div(xlogx(complement(p.clone())), p.clone()),
            ])),
            Law::Binomial(n, p) => {
                bounded_count(*n)?;
                neg(add((0..=*n).map(|k| xlogx(binomial_mass(*n, p, k)))))
            }
            Law::Bernoulli(p) => neg(add([xlogx(p.clone()), xlogx(complement(p.clone()))])),
        }))
    }

    /// `D(self || reference)`, using natural logs. A support mismatch can return
    /// positive `Infinity`. For symbolic boundary cases, `RelativeEntropy(x,y)`
    /// is the exact extension of `x*log(x/y)` with `0*log(0/y)=0` and `x/0=∞` for `x>0`.
    /// For uniform laws both endpoint comparisons must be decidable, unless a support
    /// mismatch can be proved from one endpoint alone.
    pub fn kl_divergence(&self, reference: &Self) -> Result<Expr, ProbabilityError> {
        use Law::*;
        let value = if self == reference {
            zero()
        } else {
            match (&self.0, &reference.0) {
                (Normal(m, v), Normal(n, w)) => {
                    let quadratic = div(
                        add([v.clone(), pow(sub(m.clone(), n.clone()), 2)]),
                        w.clone(),
                    );
                    mul([
                        rat(1, 2),
                        add([quadratic, int(-1), log(div(w.clone(), v.clone()))]),
                    ])
                }
                (Exponential(r), Exponential(s)) => add([
                    log(div(r.clone(), s.clone())),
                    div(s.clone(), r.clone()),
                    int(-1),
                ]),
                (Gamma(a, r), Gamma(b, s)) => gamma_kl(a, r, b, s)?,
                (Uniform(a, b, w), Uniform(c, d, z)) => {
                    match exact_less_or_equal(c, a).and(exact_less_or_equal(b, d)) {
                        PredicateDecision::True => log(div(z.clone(), w.clone())),
                        PredicateDecision::False => infinity(),
                        PredicateDecision::Unknown => {
                            return Err(ProbabilityError::Unsupported(
                                "KL divergence with undecidable uniform support containment",
                            ));
                        }
                    }
                }
                (Bernoulli(p), Bernoulli(q)) => {
                    let yes = relative_entropy(p.clone(), q.clone());
                    let no = relative_entropy(complement(p.clone()), complement(q.clone()));
                    if yes == infinity() || no == infinity() {
                        infinity()
                    } else {
                        add([yes, no])
                    }
                }
                (Poisson(r), Poisson(s)) => {
                    let term = relative_entropy(r.clone(), s.clone());
                    if term == infinity() {
                        term
                    } else {
                        add([sub(s.clone(), r.clone()), term])
                    }
                }
                _ => return Err(ProbabilityError::Unsupported("KL divergence")),
            }
        };
        Ok(self.0.guard(reference.0.guard(value)))
    }

    /// Per-observation Fisher information. Parameter order: Normal `(mean, variance)`,
    /// Gamma `(shape, rate)`, Exponential and Poisson `(rate)`.
    pub fn fisher_information(&self) -> Result<SymbolicExprMatrix, ProbabilityError> {
        let rows = match &self.0 {
            Law::Normal(_, v) => vec![
                vec![div(one(), v.clone()), zero()],
                vec![zero(), div(one(), mul([int(2), pow(v.clone(), 2)]))],
            ],
            Law::Exponential(r) => vec![vec![div(one(), pow(r.clone(), 2))]],
            Law::Gamma(a, r) => {
                let cross = neg(div(one(), r.clone()));
                vec![
                    vec![polygamma(1, a.clone())?, cross.clone()],
                    vec![cross, div(a.clone(), pow(r.clone(), 2))],
                ]
            }
            Law::Poisson(r) => {
                let rate = positive(r.clone(), "positive Poisson rate").map_err(|_| {
                    ProbabilityError::Undefined("Fisher information at zero Poisson rate")
                })?;
                vec![vec![div(one(), rate)]]
            }
            _ => return Err(ProbabilityError::Unsupported("Fisher information")),
        };
        let rows = rows
            .into_iter()
            .map(|row| row.into_iter().map(|entry| self.0.guard(entry)).collect())
            .collect();
        Ok(SymbolicExprMatrix::from_rows(rows)?)
    }
}

fn normal_entropy(variance: &Expr) -> Expr {
    mul([
        rat(1, 2),
        add([one(), log(mul([int(2), pi(), variance.clone()]))]),
    ])
}

fn gamma_entropy(shape: &Expr, rate: &Expr) -> Result<Expr, ProbabilityError> {
    Ok(add([
        shape.clone(),
        neg(log(rate.clone())),
        log_gamma(shape.clone()),
        mul([complement(shape.clone()), digamma(shape)?]),
    ]))
}

fn gamma_kl(a: &Expr, r: &Expr, b: &Expr, s: &Expr) -> Result<Expr, ProbabilityError> {
    Ok(add([
        mul([sub(a.clone(), b.clone()), digamma(a)?]),
        sub(log_gamma(b.clone()), log_gamma(a.clone())),
        mul([b.clone(), log(div(r.clone(), s.clone()))]),
        mul([a.clone(), sub(div(s.clone(), r.clone()), one())]),
    ]))
}

fn poisson_entropy(rate: &Expr) -> Expr {
    let used = free_symbols(rate);
    let index = (0usize..)
        .map(|k| Symbol::new(format!("__probability_k{k}")))
        .find(|name| !used.contains(name))
        .expect("the expression uses finitely many symbols");
    let k = Expr::symbol(index.name());
    let fact = Expr::apply("Factorial", [k.clone()]);
    let power = Expr::apply("Power", [rate.clone(), k.clone()]);
    // The summation binder restricts k >= 2, so the factorial needs no free domain guard.
    let term = mul([
        Expr::apply("Divide", [power, fact.clone()]),
        Expr::apply("log", [fact]),
    ]);
    let series = Expr::apply("Sum", [term, Expr::apply("List", [k, int(2), infinity()])]);
    add([
        rate.clone(),
        neg(xlogx(rate.clone())),
        mul([exp(neg(rate.clone())), series]),
    ])
}

fn xlogx(value: Expr) -> Expr {
    if is_zero(&value) {
        return value;
    }
    if value.as_rational().is_some() {
        mul([value.clone(), log(value)])
    } else {
        Expr::apply("XLogX", [value])
    }
}

pub(crate) fn relative_entropy(from: Expr, to: Expr) -> Expr {
    if is_zero(&from) || from == to {
        return zero();
    }
    if from.as_rational().is_some() && to.as_rational().is_some() {
        if is_zero(&to) {
            return infinity();
        }
        return mul([from.clone(), log(div(from, to))]);
    }
    Expr::apply("RelativeEntropy", [from, to])
}

fn infinity() -> Expr {
    Expr::symbol("Infinity")
}
